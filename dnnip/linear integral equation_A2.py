

import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

# -----------------------------------------------------------------------------
# Global configuration & helpers
# -----------------------------------------------------------------------------
SEED = 666
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

d = 1
T = 10
M = 1000
N = 2000

EPOCHS_FIRST = 5000
EPOCHS_INCREMENT = 4000
lr = 0.001

tau = 1.5
max_n_global = 500

c0 = 0.01
a_reg = 0.01

_COLOURS = ["royalblue", "seagreen", "crimson", "darkorange", "purple", "teal"]

# -----------------------------------------------------------------------------
# Kernel and deterministic data generation (d = 1)
# -----------------------------------------------------------------------------

def kernel_matrix(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    s = s.unsqueeze(1)
    t = t.unsqueeze(0)
    return torch.where(s <= t, s * (1.0 - t), t * (1.0 - s))


def generate_ground_truth():
    s_grid = torch.linspace(0.0, 1.0, M, device=device)
    t_grid = torch.linspace(0.0, 1.0, N, device=device)
    dt = 1.0 / (N - 1)

    l_j = torch.rand(T, d, device=device) * 2.0 - 1.0
    phi_j = torch.rand(T, device=device) * 2.0 - 1.0

    t_col = t_grid.unsqueeze(1)
    Kd = t_col * l_j[:, 0] + 1.0
    f_true = Kd @ phi_j

    K_mat = kernel_matrix(s_grid, t_grid)
    g_exact = K_mat @ f_true * dt

    return {"s_grid": s_grid, "t_grid": t_grid, "K_mat": K_mat, "f_true": f_true, "g_exact": g_exact, "dt": dt}


def add_noise(g_exact: torch.Tensor, delta: float) -> torch.Tensor:
    return g_exact + (2.0 * torch.rand_like(g_exact) - 1.0) * delta

# -----------------------------------------------------------------------------
# Two‑layer network without a_j constraints
# -----------------------------------------------------------------------------

class TwoLayerNet(nn.Module):
    
    def __init__(self, n_neurons: int, t_dtype=torch.float32):
        super().__init__()
        self.n = n_neurons

        a = torch.randn(n_neurons, dtype=t_dtype, device=device)
        b = torch.randn(n_neurons, dtype=t_dtype, device=device)
        c = torch.randn(n_neurons, dtype=t_dtype, device=device)

        self.a = nn.Parameter(a)
        self.b, self.c = self._project_bc(b, c)

    @staticmethod
    def _project_bc(b: torch.Tensor, c: torch.Tensor):
        norm_b = torch.abs(b)
        scale = norm_b + torch.abs(c)
        scale[scale == 0] = 1.0
        return nn.Parameter(b / scale), nn.Parameter(c / scale)

    def _project_parameters(self):
        with torch.no_grad():
            b_proj, c_proj = self._project_bc(self.b.data, self.c.data)
            self.b.data.copy_(b_proj)
            self.c.data.copy_(c_proj)

    def forward(self, x: torch.Tensor):
        linear = x.unsqueeze(1) * self.b + self.c
        return torch.relu(linear) @ self.a / self.n

    @classmethod
    def from_smaller(cls, prev: "TwoLayerNet", extra_neurons: int):
        n_new = prev.n + extra_neurons
        model = cls(n_new, t_dtype=prev.a.dtype)
        with torch.no_grad():
            model.a[: prev.n] = prev.a * (prev.n / model.n)
            model.b[: prev.n] = prev.b
            model.c[: prev.n] = prev.c
        return model

# -----------------------------------------------------------------------------
# Regularisation term
# -----------------------------------------------------------------------------

def R_of_f(model: TwoLayerNet, a_reg: float = 1.0):
    return (a_reg / model.n) * torch.sum(torch.abs(model.a) * (torch.abs(model.b) + torch.abs(model.c)))

# -----------------------------------------------------------------------------
# Training routine
# -----------------------------------------------------------------------------

def expanding_nn(delta: float, g_delta: torch.Tensor, t_grid: torch.Tensor, K_mat: torch.Tensor, f_true: torch.Tensor, dt: float, max_n: int = max_n_global):
    relative_errors, n_values = [], []
    stop_n = None
    n = 1
    model: TwoLayerNet = TwoLayerNet(n).to(device)

    while n <= max_n:
        epochs = EPOCHS_FIRST if n == 1 else EPOCHS_INCREMENT
        optimiser = torch.optim.Adam(model.parameters(), lr=lr)

        for _ in range(epochs):
            optimiser.zero_grad()
            f_t = model(t_grid)
            Af_pred = (K_mat @ f_t) * dt
            data_term = torch.sqrt(torch.mean((Af_pred - g_delta) ** 2))
            reg_term = (c0 / math.sqrt(model.n)) * R_of_f(model, a_reg)
            loss = data_term + reg_term
            loss.backward()
            optimiser.step()
            model._project_parameters()

        with torch.no_grad():
            model._project_parameters()
            f_pred = model(t_grid)
            Af_pred = (K_mat @ f_pred) * dt
            l2_residual = torch.sqrt(torch.mean((Af_pred - g_delta) ** 2))
            
            J_n = (l2_residual).item()
            rel_err = (torch.sqrt(torch.sum((f_pred - f_true) ** 2) * dt) / torch.sqrt(torch.sum(f_true ** 2) * dt)).item()

        n_values.append(n)
        relative_errors.append(rel_err)
        print(f"n={n:3d} | J_n={J_n:.3e} | rel_err={rel_err:.3e}")

        if stop_n is None and J_n <= tau * delta:
            stop_n = n
            print(f"Discrepancy principle met at n = {n} (will still run to max_n)")

        n += 1
        if n > max_n:
            break
        model = TwoLayerNet.from_smaller(model, extra_neurons=1).to(device)

    if stop_n is None:
        stop_n = max_n
    return n_values, relative_errors, stop_n

# -----------------------------------------------------------------------------
# Main experiment loop
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    gt = generate_ground_truth()
    delta_list = [0.0005,0.005,0.05,0.1,0.2]
    results = {}

    for delta in delta_list:
        print("\n" + "=" * 60)
        print(f"Running δ = {delta}")
        g_delta = add_noise(gt["g_exact"], delta)
        results[delta] = expanding_nn(delta, g_delta, gt["t_grid"], gt["K_mat"], gt["f_true"], gt["dt"])

    plt.figure(figsize=(10, 8))
    for idx, delta in enumerate(delta_list):
        n_vals, rel_errs, stop_n = results[delta]
        colour = _COLOURS[idx % len(_COLOURS)]
        plt.plot(n_vals, rel_errs, color=colour, label=fr"$\delta={delta}$", linewidth=2)
        plt.axvline(stop_n, color=colour, linestyle="--", alpha=0.8, linewidth=1.5)
        plt.scatter(stop_n, rel_errs[stop_n - 1], color=colour, edgecolors="black", s=90, zorder=5)

    plt.xlabel(r"Number of neurons $n$", fontsize=20, fontweight="bold")
    plt.ylabel(r"Relative $L^2$ error", fontsize=20, fontweight="bold")
    plt.title("Error with Increasing $n$ (seed = 666)", fontsize=24, fontweight="bold")
    plt.legend(fontsize=15)
    plt.tight_layout()
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)

    out = Path("A2_noa_relative_L2_error_vs_n_666.png")
    plt.savefig(out, dpi=300)
    print(f"Plot saved to {out.resolve()}")
    plt.show()
