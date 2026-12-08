"""Shared numerical settings. Set IP10_ROOT before starting a kernel to use another directory."""
from pathlib import Path
import os
import hashlib
import json
import tempfile
import numpy as np

ROOT = Path(os.environ.get("IP10_ROOT", "/workspace/IP/10"))
NAMES = {1: "Ex1", 2: "Ex2", 3: "EIT"}
SEEDS = tuple(range(1001, 1452, 50))
PERCENT = (0.2, 1., 10., 25., 50.)
ABS_DELTA = {1:(.0008,.0045,.045,.11,.2), 2:(.0008,.004,.042,.104,.185), 3:(.0055,.028,.28,.7,1.4)}
METHODS = ("ENN1", "ENN2", "Tikhonov-NN")
TAU = 1.001
C0 = 0.1
A_REG = 0.01
ALPHA_SCALE = 1e-5
ETA = 0.8
LR = 0.001
GRID = {1:101, 2:201, 3:51}
TEST = {1:201, 2:201, 3:101}
BUDGET = {1:2400, 2:2400, 3:5000}
RADIUS = {1:21., 2:16., 3:30.}
U1, V1 = -0.8219864838477662, -2.25885272026062

def widths(ex):
    end = 500 if ex == 3 else 1000
    return np.array(sorted({2,5,10,20,30,40,end,*range(50,end+1,20)}), dtype=int)

def alpha(delta, n):
    return ALPHA_SCALE * (delta + 1.0/n)**ETA

def digest(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(str((k, a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def publish(path, arrays):
    """Publish a complete archive atomically, without replacing a different run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        np.savez_compressed(temp, **arrays)
        try:
            os.link(temp, path)
        except FileExistsError:
            with np.load(path, allow_pickle=False) as z:
                if str(z["identity"]) != str(arrays["identity"]):
                    raise ValueError(f"已有不同配置，请设置新的 IP10_ROOT: {path}")
    finally:
        temp.unlink(missing_ok=True)

def observation_path(ex):
    return ROOT / NAMES[ex] / "observations.npz"

def load_data(ex):
    path = observation_path(ex)
    if not path.exists():
        raise FileNotFoundError(f"请先运行 00_noise_preview.ipynb 并保存观测: {path}")
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    fields = {k:v for k,v in data.items() if k != "identity"}
    if str(data["identity"]) != digest(fields):
        raise ValueError(f"观测文件校验失败: {path}")
    np.testing.assert_array_equal(data["pct"], PERCENT)
    if int(data["grid"]) != GRID[ex] or int(data["example"]) != ex:
        raise ValueError("观测与当前网格或例号不一致")
    return data

def run_id(ex, data):
    base = Path(__file__).resolve().parent
    sources = ("settings.py", f"engine{ex}.py", "training.py")
    config = dict(data=str(data["identity"]), ex=ex, n=widths(ex).tolist(),
                  steps=BUDGET[ex], seeds=SEEDS, lr=LR, c0=C0, tau=TAU,
                  scale=ALPHA_SCALE, eta=ETA, radius=RADIUS[ex],
                  source=[hashlib.sha256((base/s).read_bytes()).hexdigest() for s in sources])
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]

def run_path(ex, seed, j, method):
    return ROOT / NAMES[ex] / f"s{seed}.npz"

def stopping(residual, delta, tau=TAU):
    hits = np.flatnonzero(np.asarray(residual) <= tau*delta)
    return int(hits[0]) if hits.size else None
