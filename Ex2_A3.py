# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 10:04:15 2025

@author: zhuqi
"""

# -*- coding: utf-8 -*-
"""
Created on Thu May 29 15:59:23 2025

@author: zhuqi

MODIFIED: Correctly generates g_exact via numerical convolution for consistency,
implements warm-start with n+1/n+5 stepping, and handles dual solutions
in error calculation.
VERSION 5: Removed the discrepancy principle stopping criterion (J_n).
           The network width 'n' now always expands to the maximum value.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.fft
import gc

# -----------------------------------------------------------------------------
# Global configuration & helpers
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Problem dimensions
d = 1
T = 5
N = 101 # 使用推荐的101个点以保证精度

# Training configuration
EPOCHS = 1200
lr = 0.001
# tau = 1.0001 # 不再需要
max_n_global = 1000

eta = 0.8
# New seed list for batch experiments
SEED_LIST = [765,987,789,678]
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
def auto_convolution(f: torch.Tensor, t_grid: torch.Tensor) -> torch.Tensor:
    """
    使用FFT精确并高效地计算累积的自卷积梯形积分。
    """
    N = len(f)
    dt = t_grid[1] - t_grid[0]
    f_padded = torch.nn.functional.pad(f, (0, N))
    conv_full = torch.fft.ifft(torch.fft.fft(f_padded) ** 2).real
    c = conv_full[:N]
    correction = f * f[0]
    g = dt * (c - correction)
    g[0] = 0.0
    return g

def generate_ground_truth():
    """
    Generates the ground truth f_true and computes g_exact by numerically
    convolving f_true, ensuring consistency with the training loss calculation.
    """
    t_grid = torch.linspace(0.0, 1.0, N, device=device)
    l_j = torch.rand(T, d, device=device) * 2.0 - 1.0
    phi_j = torch.rand(T, device=device) * 2.0 - 1.0

    f_true = (t_grid.unsqueeze(1) * l_j[:, 0] + 1.0) @ phi_j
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
            # Copy old parameters
            new_model.a.data[:n_old] = smaller_model.a.data
            new_model.b.data[:n_old] = smaller_model.b.data
            new_model.c.data[:n_old] = smaller_model.c.data
            
            # --- FIX IS HERE ---
            # Initialize new neuron weights similarly to the original __init__ method
            # INSTEAD OF: torch.randn(...) * 1e-6
            new_model.a.data[n_old:] = torch.rand(num_new_neurons, device=device)
            
        return new_model

def S_of_f(model: TwoLayerNet):
    b = model.b
    c = model.c
    a = model.a
    b_l1_norm = torch.abs(b)
    bc_term = b_l1_norm + torch.abs(c)
    s_value = (1.0 / model.n) * torch.sum(torch.abs(a) * bc_term)
    return s_value

# -----------------------------------------------------------------------------
# Training routine
# -----------------------------------------------------------------------------
def expanding_nn(delta: float, g_delta: torch.Tensor, t_grid: torch.Tensor, f_true: torch.Tensor, dt: float, *, max_n: int = max_n_global):
    # 【修改点】移除了 stop_n
    rel_errs, n_vals = [], []
    n = 50
    model = TwoLayerNet(n).to(device)
    f_true_norm = torch.norm(f_true)

    while n <= max_n:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        alpha = (delta + 1.0 / n) ** eta
        
        for _ in range(EPOCHS):
            opt.zero_grad()
            f_t = model(t_grid)
            g_pred = auto_convolution(f_t, t_grid)
            data_term = torch.mean((g_pred - g_delta) ** 2)
            S_f = S_of_f(model)
            loss = data_term + alpha * (S_f ** 2)
            loss.backward()
            opt.step()
            model._project_parameters()

        with torch.no_grad():
            f_pred = model(t_grid)
            
            # 【修改点】不再需要计算 J_n
            # g_pred = auto_convolution(f_pred, t_grid)
            # J_n = torch.sqrt(torch.mean((g_pred - g_delta) ** 2)).item()
            
            err_pos = torch.norm(f_pred - f_true)
            err_neg = torch.norm(f_pred + f_true)
            rel_err = (torch.min(err_pos, err_neg) / f_true_norm).item()
        
        n_vals.append(n)
        rel_errs.append(rel_err)
        # 【修改点】更新了打印信息
        print(f"n={n:4d} | rel_err={rel_err:.3e}")

       

        previous_n = n
        n += 20
        
        if n > max_n and previous_n < max_n:
            n = max_n
        
        if n <= max_n:
            neurons_to_add = n - previous_n
            model = TwoLayerNet.from_smaller(model, neurons_to_add).to(device)

    # 【修改点】更新了返回值
    return n_vals, rel_errs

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
            
            # 【修改点】更新了函数调用以匹配新的返回值
            n_vals, rel_errs = expanding_nn(
                delta, g_delta, gt["t_grid"], gt["f_true"], gt["dt"],
                max_n=max_n_global
            )
            
            # 【修改点】更新了保存的结果字典
            results[str(delta)] = {
                "n_vals": np.array(n_vals),
                "rel_errs": np.array(rel_errs),
            }

        out_path = Path(f"Ex2_A3_results_seed_bign_95_401_{seed}.npz")
        np.savez_compressed(out_path, **results)
        print(f"\n✅ Results for seed {seed} saved to: {out_path.resolve()}")

        # 清理内存为下一次循环做准备
        del gt, results
        gc.collect()
        torch.cuda.empty_cache()