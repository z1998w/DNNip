import importlib
import numpy as np
import pandas as pd
from settings import GRID,PERCENT,ROOT,NAMES,TAU,digest,publish,load_data,observation_path

def fields(ex,p):
    take=lambda k:p[k].detach().cpu().numpy()
    g=take("g_exact").ravel()
    noisy=take("g_noisy").reshape(len(p["deltas"]),-1)
    xi=take("xi").reshape(noisy.shape)
    actual_rms=np.sqrt(np.mean((noisy-g).astype(float)**2,axis=1))
    clean_rms=np.sqrt(np.mean(g.astype(float)**2))
    return dict(clean=g,noisy=noisy,xi=xi,deltas=p["deltas"],pct=PERCENT,actual_pct=100*actual_rms/clean_rms,
                noise_rms=actual_rms,example=ex,grid=GRID[ex],config_id=p["config_id"])

def preview(ex):
    eng=importlib.import_module(f"engine{ex}")
    p=eng.prepare_problem()
    values=fields(ex,p)
    coarse=eng.np_array(eng.forward_operator(p["f_true_train"],p)).ravel()
    diff=coarse-values["noisy"]
    ratio=np.sqrt(np.mean(diff.astype(float)**2,axis=1))/(TAU*values["deltas"])
    table=pd.DataFrame(dict(example=NAMES[ex],delta=values["deltas"],target_pct=PERCENT,
        actual_pct=values["actual_pct"],noise_RMS=values["noise_rms"],threshold=TAU*values["deltas"],
        truth_residual_over_threshold=ratio))
    return values,table

def save_preview(ex,values):
    publish(observation_path(ex),dict(**values,identity=digest(values)))

def check_preview(ex,p):
    data=load_data(ex)
    now=fields(ex,p)
    for k in ("deltas","xi","config_id"): np.testing.assert_array_equal(now[k],data[k])
    for k in ("clean","noisy"): np.testing.assert_allclose(now[k],data[k],rtol=1e-6,atol=1e-8)
    return data
