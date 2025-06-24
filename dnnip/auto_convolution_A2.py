
from __future__ import annotations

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
SEED = 100
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Problem dimensions -----------------------------------------------------------
d = 1
T = 5
N = 20

# Training configuration -------------------------------------------------------
EPOCHS_FIRST = 2500
EPOCHS_INCREMENT = 2000
lr = 0.001

tau = 1.5
max_n_global = 300

c0 = 0.01
a_reg = 0.01

_COLOURS = [
    "royalblue",
    "seagreen",
    "crimson",
    "darkorange",
    "purple",
    "teal",
]

    
#     return g
def auto_convolution(f: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    """
    Compute g(t) = ∫₀ᵗ f(t-s)f(s) ds using trapezoidal rule.
    
    Args:
        f: Function values at t_grid points, shape (N,)
        t_grid: Equally spaced grid points from 0 to 1, shape (N,)
    
    Returns:
        g: Convolution result at each point in t_grid, shape (N,)
    """
    N = len(t_grid)
    g = torch.zeros_like(t_grid)
    dt = t_grid[1] - t_grid[0]  # Assume uniform spacing
    
    # Special handling for t=0
    g[0] = 0.0
    
    # Compute convolution for t > 0
    for i in range(1, N):
        # Indices from 0 to i (inclusive)
        j_indices = torch.arange(0, i + 1)
        # f(t_i - s_j) = f[i - j]
        f_shifted = f[i - j_indices]
        # f(s_j) = f[j]
        f_original = f[j_indices]
        # Integrand values
        integrand = f_original * f_shifted
        
        # Apply trapezoidal rule (corrected)
        if i == 1:
            # Only two points
            g[i] = 0.5 * dt * (integrand[0] + integrand[1])
        else:
            # Trapezoidal rule: endpoints * 0.5, interior * 1
            g[i] = dt * (0.5 * integrand[0] + 0.5 * integrand[-1] + torch.sum(integrand[1:-1]))
    
    return g


def generate_ground_truth():
    """Generate true solution f_true and exact g_exact for auto-convolution equation."""
    t_grid = torch.linspace(0.0, 1.0, N, device=device)
    dt = 1.0 / (N - 1)

    # Generate f_true as a random linear combination of basis functions
    l_j = torch.rand(T, d, device=device) * 2.0 - 1.0
    phi_j = torch.rand(T, device=device) * 2.0 - 1.0
    
    # Basis functions: linear terms + constant
    Kd = t_grid.unsqueeze(1) * l_j[:, 0] + 1.0
    f_true = Kd @ phi_j  # Shape (N,)
    
    # 解析计算 g_exact (精确满足方程)
    a = torch.sum(l_j[:, 0] * phi_j)  # 线性项系数
    b = torch.sum(phi_j)              # 常数项系数
    g_exact = (a**2 / 6) * t_grid**3 + (a * b) * t_grid**2 + (b**2) * t_grid
    
    return {
        "t_grid": t_grid,
        "f_true": f_true,
        "g_exact": g_exact,
        "dt": dt,
    }


def add_noise(g_exact: torch.Tensor, delta: float) -> torch.Tensor:
    """Add uniform noise to exact data."""
    return g_exact + (2.0 * torch.rand_like(g_exact) - 1.0) * delta

# -----------------------------------------------------------------------------
# Two‑layer network (no r_n anywhere) -----------------------------------------

class TwoLayerNet(nn.Module):
    def __init__(self, n_neurons: int, input_dim=1, t_dtype=torch.float32):
        super().__init__()
        self.n = n_neurons
        self.input_dim = input_dim  # 保存输入维度

        # 初始化 a_j ≥ 0
        self.a = nn.Parameter(torch.rand(n_neurons, dtype=t_dtype))  # [0, 1]

        # 初始化 b 随机，c 偏正，增大 ReLU 激活概率
        b = torch.randn(n_neurons, input_dim, dtype=t_dtype)
        c = torch.abs(torch.randn(n_neurons, dtype=t_dtype)) + 0.5

        # 投影满足 ||b_j||_1 + |c_j| = 1
        b_proj, c_proj = self._l1_project_bc(b, c)
        self.b = nn.Parameter(b_proj)
        self.c = nn.Parameter(c_proj)

    @staticmethod
    def _l1_project_bc(b: torch.Tensor, c: torch.Tensor):
        """ L1 范数投影: ||b_j||_1 + |c_j| = 1 """
        b_l1 = torch.sum(torch.abs(b), dim=1)
        c_abs = torch.abs(c)
        scale = torch.clamp(b_l1 + c_abs, min=1e-6)
        b_proj = b / scale.unsqueeze(1)
        c_proj = c / scale
        return b_proj, c_proj

    def _project_bc_parameters(self):
        """ 投影 b, c 并裁剪 a_j ≥ 0（训练后每步调用） """
        with torch.no_grad():
            # 投影 b 和 c
            b_proj, c_proj = self._l1_project_bc(self.b.data, self.c.data)
            self.b.data.copy_(b_proj)
            self.c.data.copy_(c_proj)

            # 裁剪 a ≥ 0
            self.a.data.clamp_(min=0.0)

    def forward(self, x: torch.Tensor):
        if x.dim() == 1:
            x = x.unsqueeze(1)
        if x.size(1) != self.input_dim:
            raise ValueError(f"输入维度错误: 期望 {self.input_dim}, 实际 {x.size(1)}")

        linear = torch.mm(x, self.b.t()) + self.c.unsqueeze(0)
        relu_out = torch.relu(linear)
        output = torch.mm(relu_out, self.a.unsqueeze(1))
        return torch.relu(output.squeeze(1)) / self.n

    @classmethod
    def from_smaller(cls, prev: "TwoLayerNet", extra_neurons: int):
        n_new = prev.n + extra_neurons
        model = cls(n_new, t_dtype=prev.a.dtype)
        with torch.no_grad():
            model.a[: prev.n] = prev.a * (prev.n / model.n)
            model.b[: prev.n] = prev.b
            model.c[: prev.n] = prev.c
        return model
    
def R_of_f(model: TwoLayerNet, a_reg: float = 1.0):
    # 计算每个神经元j的 (||b_j||_1 + |c_j|)
    b_l1_norm = torch.sum(torch.abs(model.b), dim=1)  # 形状 [n_neurons]
    bc_term = b_l1_norm + torch.abs(model.c)          # 形状 [n_neurons]
    
    # 按公式计算正则化项
    regularization = (a_reg / model.n) * torch.sum(torch.abs(model.a) * bc_term)
    return regularization
# -----------------------------------------------------------------------------
# Training routine -------------------------------------------------------------

def expanding_nn(delta: float, g_delta: torch.Tensor, t_grid: torch.Tensor, f_true: torch.Tensor, dt: float, *, max_n: int = max_n_global):
    """
    Train expanding neural network for auto-convolution equation.
    
    Args:
        delta: Noise level
        g_delta: Noisy data g_δ
        t_grid: Grid points in [0,1]
        f_true: True solution f_true
        dt: Step size (unused in auto-convolution, kept for compatibility)
        max_n: Maximum number of neurons
    """
    rel_errs, n_vals, stop_n = [], [], None
    n = 5  # 从5个神经元开始
    model = TwoLayerNet(n).to(device)

    while n <= max_n:
        epochs = EPOCHS_FIRST if n == 5 else EPOCHS_INCREMENT  # 初始为5个神经元
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        for _ in range(epochs):
            opt.zero_grad()
            f_t = model(t_grid)
            # Compute forward operator: g_pred = ∫₀ᵗ f(t-s)f(s) ds
            g_pred = auto_convolution(f_t, t_grid)
            data_term = torch.sqrt(torch.mean((g_pred - g_delta) ** 2))
            reg_term = (c0 / math.sqrt(model.n)) * R_of_f(model, a_reg)
                
            loss = data_term + reg_term
            loss.backward()
            opt.step()
            model._project_bc_parameters()

        with torch.no_grad():
            f_pred = model(t_grid)
            g_pred = auto_convolution(f_pred, t_grid)
            J_n = torch.sqrt(torch.mean((g_pred - g_delta) ** 2)).item()
            rel_err = (torch.sqrt(torch.sum((f_pred - f_true) ** 2)) / torch.sqrt(torch.sum(f_true ** 2))).item()
        n_vals.append(n)
        rel_errs.append(rel_err)
        print(f"n={n:3d} | J_n={J_n:.3e} | rel_err={rel_err:.3e}")

        if stop_n is None and J_n <= tau * delta:
            stop_n = n
            print(f"Discrepancy principle met at n = {n}; continue to max_n")

        n += 5  # 每次增加5个神经元
        if n > max_n:
            break
        model = TwoLayerNet.from_smaller(model, 5).to(device)  # 添加5个新神经元

    if stop_n is None:
        stop_n = max_n
    return n_vals, rel_errs, stop_n

# -----------------------------------------------------------------------------
# Main experiment --------------------------------------------------------------

if __name__ == "__main__":
    gt = generate_ground_truth()
    delta_list = [0.0005, 0.005, 0.05, 0.1, 0.2]
    results = {}

    for delta in delta_list:
        print("\n" + "=" * 60)
        print(f"Running δ = {delta}")
        g_delta = add_noise(gt["g_exact"], delta)
        results[delta] = expanding_nn(
            delta,
            g_delta,
            gt["t_grid"],
            gt["f_true"],
            gt["dt"],  # dt is passed but not used in auto-convolution
            max_n=max_n_global
        )

    # ---------------- plotting ----------------
    plt.figure(figsize=(10, 8))
    for idx, delta in enumerate(delta_list):
        n_vals, rel_errs, stop_n = results[delta]
        colour = _COLOURS[idx % len(_COLOURS)]
        stop_idx = n_vals.index(stop_n)
        plt.plot(n_vals, rel_errs, color=colour, label=fr"$\delta={delta}$", linewidth=2)
        plt.axvline(stop_n, color=colour, linestyle="--", alpha=0.8, linewidth=1.5)
        plt.scatter(stop_n, rel_errs[stop_idx], color=colour, edgecolors="black", s=80, zorder=5)

    plt.xlabel(r"Number of neurons $n$", fontsize=20, fontweight="bold")
    plt.ylabel(r"Relative $L^2$ error", fontsize=20, fontweight="bold")
    plt.title("Error with Increasing $n$ (seed = 100)", fontsize=24, fontweight="bold")
    plt.legend(fontsize=15)
    plt.tight_layout()
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    out = Path("autoconv_A2_relative_L2_error_vs_n_100.png")
    plt.savefig(out, dpi=300)
    print(f"Plot saved to {out.resolve()}")
    plt.show()