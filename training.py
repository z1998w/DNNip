"""One archive per initialization, noise and method. A full width trajectory is atomic."""
import importlib
import numpy as np
from settings import (BUDGET, C0, LR, METHODS, NAMES, ROOT, SEEDS, TAU, alpha,
                      load_data, publish, run_id, run_path, stopping, widths)

def setup(ex):
    data = load_data(ex)
    engine = importlib.import_module(f"engine{ex}")
    from observations import check_preview
    problem=engine.prepare_problem()
    check_preview(ex,problem)
    return engine, problem, data

def identity(run, seed, j, method):
    return f"{run}/{seed}/{j}/{method}"

def load_run(ex, seed, j, method, data, run=None, keys=None):
    path = run_path(ex, seed, j, method)
    with np.load(path, allow_pickle=False) as z:
        mi=METHODS.index(method)
        ns=z["n_values"]
        if (str(z["config_id"]) != str(data["config_id"]) or int(z["init_seed"])!=seed
                or tuple(z["methods"])!=METHODS or not np.array_equal(z["deltas"],data["deltas"])
                or not z["run_completed"].all() or not np.array_equal(ns,widths(ex))):
            raise ValueError(f"种子、配置或噪声不匹配: {path}")
        result={}
        for key in keys or ():
            if key in ("a","b","c"):
                packed=z["params_"+key][mi,j]
                result[key]=np.concatenate([packed[i,:n] for i,n in enumerate(ns)],axis=0)
            elif key in ("x","truth"):
                result[key]=z["x_test" if key=="x" else "f_true_test"]
            elif key=="offsets": result[key]=np.r_[0,np.cumsum(ns)]
            elif key=="widths": result[key]=ns
            elif key=="identity": result[key]=identity(run or run_id(ex,data),seed,j,method)
            elif key=="budget": result[key]=z["cumulative_adam_updates"][mi,j,0]
            else: result[key]=z[key][mi,j]
        return result

def trajectory(engine, problem, seed, method, delta, y, ns, budget):
    engine.set_seed(seed)
    previous = None
    records, params, traces = [], [], []
    for n in map(int, ns):
        with engine.torch.no_grad():
            old = previous(problem["x_train"]) if previous is not None else None
        net = (engine.TwoLayerNet(n,method) if previous is None
               else engine.TwoLayerNet.from_smaller(previous,n))
        fraction = engine.restore_feasible_initialization(net,problem)
        with engine.torch.no_grad():
            jump = float((net(problem["x_train"])-old).square().mean().sqrt()) if old is not None else 0.
        trace, seconds = engine.train_one_width(net,problem,y,delta,method,epochs=budget)
        metrics, _ = engine.evaluate_model(net,problem,y,delta,method)
        metrics.update(seconds=seconds,warm_jump_RMS=jump,initial_feasible_fraction=fraction,
                       rejected_steps=net.last_rejected_steps, backtracks=net.last_backtracks,
                       alpha=alpha(delta,n) if method==METHODS[2] else 0.,
                       beta=C0*n**(-engine.BETA_POWER) if method=='ENN2' else 0.)
        records.append(metrics)
        params.append([engine.np_array(getattr(net,k)) for k in ("a","b","c")])
        traces.append(trace)
        print(f"{method} δ={delta:.6g} n={n:4}  RMS={metrics['residual']:.6g}  e_f={metrics['error_test']:.6g}", flush=True)
        previous=net
    result={k:np.array([r[k] for r in records]) for k in records[0]}
    for k,col in zip(("a","b","c"),zip(*params)):
        result[k]=np.concatenate(col,axis=0)
    result.update(widths=np.array(ns),offsets=np.r_[0,np.cumsum(ns)],budget=budget,
                  steps=budget*np.arange(1,len(ns)+1),epoch_loss=np.stack(traces),
                  x=engine.np_array(problem["x_test"]),truth=engine.np_array(problem["f_true_test"]))
    return result

def run(ex,seeds):
    engine,problem,_=setup(ex)
    for seed in seeds:
        engine.run_one_seed(problem,seed)

def prediction(record, wi):
    """Replay in the saved floating-point precision, in small blocks for EIT."""
    start,end=record["offsets"][wi:wi+2]
    a,b,c=(record[k][start:end] for k in ("a","b","c"))
    x=record["x"]
    out=[]
    for i in range(0,len(x),512):
        pts=x[i:i+512]
        h=pts[:,None]*b if pts.ndim==1 else pts@b.T
        out.append(np.maximum(h+c,0)@a/len(a))
    f=np.concatenate(out)
    ef=np.linalg.norm(f-record["truth"])/np.linalg.norm(record["truth"])
    np.testing.assert_allclose(ef,record["error_test"][wi],rtol=5e-4,atol=2e-6)
    return f

def fixed(ex, seed, pct, tau=TAU):
    eng,p,data=setup(ex)
    j=int(list(data["pct"]).index(pct))
    delta=float(data["deltas"][j])
    pairs={}
    for method in METHODS[:2]:
        z=load_run(ex,seed,j,method,data,keys=("residual","error_test","identity","widths","budget"))
        wi=stopping(z["residual"],delta,tau)
        if wi is None:
            print(method,"未停止",pct)
            pairs[method]=None
            continue
        n=int(z["widths"][wi])
        path=ROOT/NAMES[ex]/"fixed"/f"s{seed}_d{j+1}_{method}_tau{tau:g}.npz"
        key=f"{z['identity']}/fixed/{tau!r}/{n}"
        if not path.exists():
            eng.set_seed(seed)
            net=eng.TwoLayerNet(n,method)
            eng.restore_feasible_initialization(net,p)
            opt=eng.torch.optim.Adam(net.parameters(),lr=LR)
            errors=[]
            for k in range(wi+1):
                eng.train_one_width(net,p,p["g_noisy"][j],delta,method,opt=opt,epochs=int(z["budget"]))
                metrics,_=eng.evaluate_model(net,p,p["g_noisy"][j],delta,method)
                errors.append(metrics["error_test"])
            publish(path,dict(identity=key,steps=np.arange(1,wi+2)*int(z["budget"]),width=n,
                              expanding=z["error_test"][:wi+1],fixed=errors,seed=seed,delta=delta))
        with np.load(path) as f:
            if str(f["identity"])!=key: raise ValueError(path)
            pairs[method]=dict(f)
    return pairs

def budget_check(ex, seed=1001, pct=.2, method="ENN1"):
    import pandas as pd
    eng,p,data=setup(ex)
    j=int(list(data["pct"]).index(pct))
    delta=float(data["deltas"][j])
    results=[]
    # Both runs follow the full expansion schedule; stop indices use residuals only.
    for factor in (1,2):
        path=ROOT/NAMES[ex]/"pilot"/f"s{seed}_d{j+1}_{method}_x{factor}.npz"
        key=f"{identity(run_id(ex,data),seed,j,method)}/pilot/{factor}"
        if not path.exists():
            base=run_path(ex,seed,j,method)
            if factor==1 and base.exists():
                z=load_run(ex,seed,j,method,data,keys=("widths","residual","error_test","objective"))
            else:
                z=trajectory(eng,p,seed,method,delta,p["g_noisy"][j],widths(ex),BUDGET[ex]*factor)
            publish(path,{k:z[k] for k in ("widths","residual","error_test","objective")}|dict(identity=key))
        with np.load(path) as z:
            if str(z["identity"])!=key: raise ValueError(path)
            hit=stopping(z["residual"],delta)
            print("budget",factor*BUDGET[ex],"first width",None if hit is None else z["widths"][hit])
            results.append(pd.DataFrame({k:z[k] for k in ("widths","residual","error_test","objective")}).assign(budget=BUDGET[ex]*factor))
    return pd.concat(results,ignore_index=True)
