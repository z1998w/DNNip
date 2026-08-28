# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 10:08:31 2025

@author: zhuqi
"""

# -*- coding: utf-8 -*-
"""
Created on Thu May 29 15:59:23 2025

@author: zhuqi

MODIFIED: Correctly generates g_exact via numerical convolution for consistency,
implements warm-start with n+1/n+5 stepping, and handles dual solutions
in error calculation.
VERSION 3: Integrated regularization term and updated to use N=101 with
           the fast FFT-based convolution.
MODIFIED AGAIN: Replaced Barron norm regularization with H^1 norm.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.fft # <-- 1. 导入FFT模块

# -----------------------------------------------------------------------------
# Global configuration & helpers
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Problem dimensions
d = 1  # Dimensionality is 1
T = 5  # Number of terms in the true function
N = 101 # <-- 2. 【修改点】将N设为101以保证数值精度

# Training configuration
EPOCHS = 600
lr = 0.001
tau = 1.0001
max_n_global = 1000
c0 = 0.01
a_reg = 0.01
# New seed list for batch experiments
SEED_LIST = [678,987,765]
delta_list = [1e-4, 1e-3, 1e-2, 0.1, 0.2]

def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# -----------------------------------------------------------------------------
# Kernel and data generation
# -----------------------------------------------------------------------------

# <-- 3. 【修改点】替换为快速、精确的FFT版本
def auto_convolution(f: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    """
    使用FFT精确并高效地计算累积的自卷积梯形积分。
    """
    N = len(f)
    dt = t_grid[1] - t_grid[0]

    # 步骤 1: 使用FFT计算基础的线性卷积 c[k] = sum(f[i]*f[k-i])
    f_padded = torch.nn.functional.pad(f, (0, N))
    conv_full = torch.fft.ifft(torch.fft.fft(f_padded) ** 2).real
    c = conv_full[:N]

    # 步骤 2: 对卷积结果进行向量化修正，以精确匹配梯形法则
    correction = f * f[0]
    g = dt * (c - correction)

    # 步骤 3: 严格执行边界条件 g(0) = 0
    g[0] = 0.0
    
    return g

def generate_ground_truth():
    """
    Generates the ground truth f_true and computes g_exact by numerically
    convolving f_true, ensuring consistency with the training loss calculation.
    """
    t_grid = torch.linspace(0.0, 1.0, N, device=device)
    l_j = torch.rand(T, d, device=device) * 2.0 - 1.0  # l_j in [-1, 1]
    phi_j = torch.rand(T, device=device) * 2.0 - 1.0   # phi_j in [-1, 1]

    # f_true(t) = sum_{j=1 to T} phi_j * (t*l_j + 1)
    f_true = (t_grid.unsqueeze(1) * l_j[:, 0] + 1.0) @ phi_j
    
    # g_exact is now generated using the same numerical method
    # as the forward pass during training to ensure consistency.
    g_exact = auto_convolution(f_true, t_grid)
    
    return {
        "t_grid": t_grid,
        "f_true": f_true,
        "g_exact": g_exact,
        "dt": t_grid[1] - t_grid[0],
    }

def add_noise(g_exact: torch.Tensor, delta: float) -> torch.Tensor:
    """Adds uniform noise of magnitude delta to the exact data g."""
    return g_exact + (2.0 * torch.rand_like(g_exact) - 1.0) * delta

# -----------------------------------------------------------------------------
# Two-layer network
# -----------------------------------------------------------------------------
class TwoLayerNet(nn.Module):
    def __init__(self, n_neurons: int, t_dtype=torch.float32):
        super().__init__()
        self.n = n_neurons
        a = torch.rand(n_neurons, dtype=t_dtype, device=device)
        b = torch.randn(n_neurons, dtype=t_dtype, device=device)
        c = torch.randn(n_neurons, dtype=t_dtype, device=device)
        self.a = nn.Parameter(a)
        
        b_proj, c_proj = self._project_bc_tensors(b, c)
        self.b = nn.Parameter(b_proj)
        self.c = nn.Parameter(c_proj)

    @staticmethod
    def _project_bc_tensors(b: torch.Tensor, c: torch.Tensor):
        
        b_norm = torch.abs(b)
        
        norm_factor = b_norm + torch.abs(c)
        norm_factor = torch.where(norm_factor == 0, torch.ones_like(norm_factor), norm_factor)
        
        b_normalized = b / norm_factor.unsqueeze(1) if b.dim() > 1 else b / norm_factor
        c_normalized = c / norm_factor
        return b_normalized, c_normalized

    def _project_parameters(self):
        with torch.no_grad():
            b_proj, c_proj = self._project_bc_tensors(self.b.data, self.c.data)
            self.b.data.copy_(b_proj)
            self.c.data.copy_(c_proj)

    def forward(self, x: torch.Tensor):
        linear = x.unsqueeze(1) * self.b + self.c
        return torch.relu(linear) @ self.a / self.n

    @classmethod
    def from_smaller(cls, smaller_model: "TwoLayerNet", num_new_neurons: int, t_dtype=torch.float32) -> "TwoLayerNet":
        n_old = smaller_model.n
        n_new = n_old + num_new_neurons
        new_model = cls(n_new, t_dtype=t_dtype)

        with torch.no_grad():
            # 1. 完美复制旧网络的所有权重，保持原有性能
            new_model.a.data[:n_old] = smaller_model.a.data
            new_model.b.data[:n_old] = smaller_model.b.data
            new_model.c.data[:n_old] = smaller_model.c.data
            
            # 2. 对新增的神经元进行“温和”初始化
            new_model.a.data[n_old:] = torch.randn(num_new_neurons, device=device)
        
        return new_model

# --- 【修改点】将 R_of_f 替换为 H1 范数计算 ---
def compute_h1_regularization_1d(f_flat: torch.Tensor, t_grid: torch.Tensor, a_reg_param: float):
    """
    Calculates the 1D H^1 norm regularization term: a_reg * ||f||_H^1.
    """
    # 计算网格步长
    h_scalar = (t_grid[1] - t_grid[0]).item()

    # 使用二阶精度计算梯度
    df_dt = torch.gradient(f_flat, spacing=h_scalar, edge_order=2)[0]

    # L2 范数的平方 (积分 f^2)
    l2_norm_sq = torch.sum(f_flat**2) * h_scalar
    
    # H^1 半范数的平方 (积分 (f')^2)
    grad_l2_sq = torch.sum(df_dt**2) * h_scalar

    # H^1 范数
    h1_norm = torch.sqrt(l2_norm_sq + grad_l2_sq + 1e-30)

    return a_reg_param * h1_norm
# --- 修改结束 ---

# -----------------------------------------------------------------------------
# Training routine
# -----------------------------------------------------------------------------
def expanding_nn(delta: float, g_delta: torch.Tensor, t_grid: torch.Tensor, f_true: torch.Tensor, dt: float, *, max_n: int = max_n_global):
    rel_errs, n_vals, stop_n = [], [], None
    n = 50
    model = TwoLayerNet(n).to(device)
    
    f_true_norm = torch.norm(f_true)

    while n <= max_n:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(EPOCHS):
            opt.zero_grad()
            f_t = model(t_grid)
            g_pred = auto_convolution(f_t, t_grid)
            data_term = torch.sqrt(torch.mean((g_pred - g_delta) ** 2))
            
            # --- 【修改点】使用 H1 范数进行正则化 ---
            reg_h1 = compute_h1_regularization_1d(f_t, t_grid, a_reg)
            reg_term = (c0 / math.sqrt(model.n)) * reg_h1
            # --- 修改结束 ---

            loss = data_term + reg_term
            loss.backward()
            opt.step()
            model._project_parameters()

        with torch.no_grad():
            f_pred = model(t_grid)
            g_pred = auto_convolution(f_pred, t_grid)
            J_n = torch.sqrt(torch.mean((g_pred - g_delta) ** 2)).item()
            
            # Account for the dual solution f or -f for correct error calculation
            err_pos = torch.norm(f_pred - f_true)
            err_neg = torch.norm(f_pred + f_true) # Error against -f_true
            rel_err = (torch.min(err_pos, err_neg) / f_true_norm).item()
        
        n_vals.append(n)
        rel_errs.append(rel_err)
        print(f"n={n:3d} | J_n={J_n:.3e} | rel_err={rel_err:.3e}")

        if stop_n is None and J_n <= tau * delta:
            stop_n = n
            print(f"Discrepancy principle met at n = {n}; training continues to max_n")

        previous_n = n

        # Increment the network size by 20 for the next iteration
        n += 20
        
        # If we have overshot the max size, cap it at max_n for the final run
        if n > max_n and previous_n < max_n:
            n = max_n
        
        # Only expand the model if the loop is going to continue
        if n <= max_n:
            # Calculate the exact number of neurons to add
            neurons_to_add = n - previous_n
            
            # Create the new, larger model for the next iteration
            model = TwoLayerNet.from_smaller(model, neurons_to_add).to(device)

    if stop_n is None:
        stop_n = n_vals[-1] if n_vals else max_n
        
    return n_vals, rel_errs, stop_n

# -----------------------------------------------------------------------------
# Main experiment
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    for seed in SEED_LIST:
        print(f"\n{'='*30} SEED = {seed} {'='*30}")
        set_seed(seed)
        gt = generate_ground_truth()
        results = {}

        for delta in delta_list:
            print("\n" + "=" * 60)
            print(f"Running δ = {delta}")
            g_delta = add_noise(gt["g_exact"], delta)
            
            n_vals, rel_errs, stop_n = expanding_nn(
                delta, g_delta, gt["t_grid"], gt["f_true"], gt["dt"],
                max_n=max_n_global
            )
            
            results[str(delta)] = {
                "n_vals": np.array(n_vals),
                "rel_errs": np.array(rel_errs),
                "stop_n": stop_n
            }

        out_path = Path(f"Ex2_A2_927_{seed}.npz") # <-- Added H1 to filename
        np.savez_compressed(out_path, **results)
        print(f"\n✅ Results for seed {seed} saved to: {out_path.resolve()}")