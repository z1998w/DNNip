import numpy as np
import pandas as pd
from settings import BUDGET, METHODS, LR, ROOT, TAU, widths
from training import setup

def initial_width_check(ex,seed=1001,pct=.2):
    """Same trajectory at n=2; the second block continues Adam's first two moments."""
    eng,p,data=setup(ex)
    j=list(data["pct"]).index(pct)
    y=p["g_noisy"][j]
    delta=float(data["deltas"][j])
    rows=[]
    for method in METHODS:
        eng.set_seed(seed)
        net=eng.TwoLayerNet(int(widths(ex)[0]),method)
        eng.restore_feasible_initialization(net,p)
        opt=eng.torch.optim.Adam(net.parameters(),lr=LR)
        for block in range(1,3):
            eng.train_one_width(net,p,y,delta,method,opt=opt,epochs=BUDGET[ex])
            metrics,_=eng.evaluate_model(net,p,y,delta,method)
            rows.append(dict(example=ex,seed=seed,pct=pct,delta=delta,method=method,
                             width=net.n,iterations=block*BUDGET[ex],threshold=TAU*delta,
                             **{k:metrics[k] for k in ("objective","residual","error_test")}))
            print(rows[-1],flush=True)
    table=pd.DataFrame(rows)
    out=ROOT/"pilot";out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/f"ex{ex}_n2_s{seed}_d{j+1}.csv",index=False)
    return table
