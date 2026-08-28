# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 09:43:51 2025

@author: zhuqi
"""

# -*- coding: utf-8 -*-
"""
Expanding-Neural-Network solver (Algorithm 2) for 1‑D integral equation with regularization.
MODIFIED to include a warm-start strategy for network expansion.
VERSION 2: Applied best practices - increased discretization points (N=101),
           implemented gentle initialization, increased epochs, and added
           memory management.
MODIFIED AGAIN to use H^1 regularization instead of Barron norm.
"""

import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import gc # 导入垃圾回收模块

# -----------------------------------------------------------------------------
# Global config
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

d = 1
T = 10
M = 51 # <-- 【修改点】提高离散点数
N = 101 # <-- 【修改点】提高离散点数

EPOCHS = 600 # <-- 【修改点】增加Epoch
lr = 1e-3
tau = 1.0001
max_n_global = 1000

c0 = 0.01
a_reg = 0.01

delta_list = [1e-4, 1e-3, 1e-2, 0.1, 0.2]
SEED_LIST = [111,666,3333]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# -----------------------------------------------------------------------------
# Kernel and ground truth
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
# Two-layer ReLU network
# -----------------------------------------------------------------------------
class TwoLayerNet(nn.Module):
    def __init__(self, n_neurons: int, t_dtype=torch.float32):
        super().__init__()
        self.n = n_neurons
        a = torch.rand(n_neurons, dtype=t_dtype, device=device)
        b = torch.randn(n_neurons, dtype=t_dtype, device=device)
        c = torch.randn(n_neurons, dtype=t_dtype, device=device)
        
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)
        self.c = nn.Parameter(c)
        self._project_parameters()

    @staticmethod
    def _project_bc_tensors(b: torch.Tensor, c: torch.Tensor):
        if b.dim() == 1:
            b_l1 = torch.abs(b)
        else:
            b_l1 = torch.sum(torch.abs(b), dim=1)
        
        norm_factor = b_l1 + torch.abs(c)
        norm_factor = torch.where(norm_factor == 0, torch.ones_like(norm_factor), norm_factor)
        
        if b.dim() > 1:
            b_normalized = b / norm_factor.unsqueeze(1)
        else:
            b_normalized = b / norm_factor
            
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
            # 1. 复制旧网络的权重
            new_model.a.data[:n_old] = smaller_model.a.data
            new_model.b.data[:n_old] = smaller_model.b.data
            new_model.c.data[:n_old] = smaller_model.c.data

            # 2. <-- 【修改点】对新增的神经元进行“温和”初始化
            new_model.a.data[n_old:] = torch.randn(num_new_neurons, device=device)
        
        # 3. 确保所有参数（包括新的）都满足约束
        new_model._project_parameters()
        return new_model

# -----------------------------------------------------------------------------
# Regularization term
# -----------------------------------------------------------------------------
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
# Training loop with adaptive n
# -----------------------------------------------------------------------------
def expanding_nn_warm_start(delta: float, g_delta: torch.Tensor, t_grid: torch.Tensor, K_mat: torch.Tensor, f_true: torch.Tensor, dt: float, max_n: int = max_n_global):
    rel_errs, n_vals = [], []
    stop_n = None
    
    model = None
    current_n = 50
    previous_n = 0

    while current_n <= max_n:
        if model is None:
            model = TwoLayerNet(current_n).to(device)
        else:
            num_new_neurons = current_n - previous_n
            model = TwoLayerNet.from_smaller(model, num_new_neurons=num_new_neurons).to(device)
        
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(EPOCHS):
            opt.zero_grad()
            f_t = model(t_grid)
            Af_pred = (K_mat @ f_t) * dt
            data_term = torch.sqrt(torch.mean((Af_pred - g_delta) ** 2))
            
            # --- 【修改点】使用 H1 范数进行正则化 ---
            reg_h1 = compute_h1_regularization_1d(f_t, t_grid, a_reg)
            reg_term = (c0 / math.sqrt(current_n)) * reg_h1
            # --- 修改结束 ---
            
            loss = data_term + reg_term
            loss.backward()
            opt.step()
            model._project_parameters()

        with torch.no_grad():
            f_pred = model(t_grid)
            Af_pred = (K_mat @ f_pred) * dt
            residual = torch.sqrt(torch.mean((Af_pred - g_delta) ** 2))
            rel_err = (torch.norm(f_pred - f_true) / torch.norm(f_true)).item()

        n_vals.append(current_n)
        rel_errs.append(rel_err)
        print(f"n={current_n:4d} | J_n={residual.item():.3e} | rel_err={rel_err:.3e}")

        if stop_n is None and residual <= tau * delta:
            stop_n = current_n
            print(f"Discrepancy principle met at n = {current_n}")

        previous_n = current_n
        current_n += 20
        
        if current_n > max_n and previous_n < max_n:
            current_n = max_n

    if stop_n is None:
        stop_n = n_vals[-1]

    return n_vals, rel_errs, stop_n

# -----------------------------------------------------------------------------
# Main experiment: no plotting, save as .npz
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
            
            n_vals, rel_errs, stop_n = expanding_nn_warm_start(
                delta, g_delta,
                gt["t_grid"], gt["K_mat"], gt["f_true"], gt["dt"]
            )
            
            results[str(delta)] = {
                "n_vals": np.array(n_vals),
                "rel_errs": np.array(rel_errs),
                "stop_n": stop_n
            }
        
        out_path = Path(f"Ex1_A2_927_{seed}_H1_Reg.npz") # <-- Added H1 to filename
        np.savez_compressed(out_path, **results)
        print(f"\n✅ Results for seed {seed} saved to: {out_path.resolve()}")

        # <-- 【修改点】在每个seed结束后清理GPU内存
        del gt, results
        gc.collect()
        torch.cuda.empty_cache()