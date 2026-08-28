# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 08:55:46 2025

@author: zhuqi
"""




from __future__ import annotations
import math
import random
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import gc # 导入垃圾回收模块
from tqdm import tqdm

# -----------------------------------------------------------------------------
# 1. 环境与实验设置
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
DTYPE = torch.float64

# EIT 问题设置
N_GRID = 31 # PDE求解器的网格大小

# 训练超参数
EPOCHS_INCREMENT = 1500  # 每个神经元数量 n 下的训练轮数
LR = 1e-3
TAU = 1.0001
# 实验循环设置
c0 = 0.01
a_reg = 0.01
# 神经元增加策略
N_NEURONS_START = 50
N_NEURONS_STEP = 20
N_NEURONS_MAX = 500

# 噪声水平和随机种子
DELTA_LIST = [1e-4, 1e-3, 1e-2,0.1,0.2]
SEED_LIST = [20,30,40]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
# -----------------------------------------------------------------------------
# 2. PDE 求解器 和 BarronNet2D 网络
# -----------------------------------------------------------------------------
class PDESolver:
    def __init__(self, N, device=torch.device("cpu"), dtype=torch.float64):
        self.N = N; self.device = device; self.dtype = dtype
        l = int(math.log2((N - 1) / 4)) if N > 1 else 0
        h_val = 1 / (2 * 2**l) if N > 1 else 1.0
        self.h = torch.tensor(h_val, device=self.device, dtype=self.dtype)
        self.h_sq = self.h**2; self.h_sq_4 = 4 * self.h_sq
        self._precompute_indices_and_grid()
    def _precompute_indices_and_grid(self):
        coords_lin = torch.linspace(0, 1, self.N, device=self.device, dtype=self.dtype)
        Y, X = torch.meshgrid(coords_lin, coords_lin, indexing='ij')
        self.grid = torch.stack([X.T.ravel(), Y.T.ravel()], dim=-1)
        k_all = torch.arange(self.N**2, device=self.device)
        i_all = k_all % self.N; j_all = k_all // self.N
        is_interior_mask = (i_all > 0) & (i_all < self.N - 1) & (j_all > 0) & (j_all < self.N - 1)
        self.interior_k = k_all[is_interior_mask]
        self.neighbors = {"center": self.interior_k, "row_up": self.interior_k - 1, "row_down": self.interior_k + 1, "col_left": self.interior_k - self.N, "col_right": self.interior_k + self.N}
    def solve(self, f_flat, h1_flat):
        num_interior = len(self.interior_k)
        a_interior = f_flat[self.neighbors["center"]]
        a_grid = f_flat.reshape(self.N, self.N).T
        i_int, j_int = self.interior_k % self.N, self.interior_k // self.N
        a_row_up = a_grid[i_int - 1, j_int]; a_row_down = a_grid[i_int + 1, j_int]
        a_col_left = a_grid[i_int, j_int - 1]; a_col_right = a_grid[i_int, j_int + 1]
        val_center = -4 * a_interior / self.h_sq
        val_row_up = a_interior / self.h_sq - (a_row_down - a_row_up) / self.h_sq_4
        val_row_down = a_interior / self.h_sq + (a_row_down - a_row_up) / self.h_sq_4
        val_col_left = a_interior / self.h_sq - (a_col_right - a_col_left) / self.h_sq_4
        val_col_right = a_interior / self.h_sq + (a_col_right - a_col_left) / self.h_sq_4
        rows = torch.arange(num_interior, device=self.device).repeat(5)
        cols_k_global = torch.cat(list(self.neighbors.values()))
        vals = torch.cat([val_center, val_row_up, val_row_down, val_col_left, val_col_right])
        is_boundary_neighbor = ~torch.isin(cols_k_global, self.interior_k)
        rows_k = rows[is_boundary_neighbor]; cols_k = cols_k_global[is_boundary_neighbor]; vals_k = vals[is_boundary_neighbor]
        boundary_contribution = torch.zeros(num_interior, device=self.device, dtype=self.dtype)
        boundary_contribution.index_add_(0, rows_k, vals_k * h1_flat[cols_k])
        is_interior_neighbor = ~is_boundary_neighbor
        idx_map = torch.full((self.N**2,), -1, dtype=torch.long, device=self.device)
        idx_map[self.interior_k] = torch.arange(num_interior, device=self.device)
        rows_f = rows[is_interior_neighbor]; cols_f_local = idx_map[cols_k_global[is_interior_neighbor]]; vals_f = vals[is_interior_neighbor]
        M_f = torch.sparse_coo_tensor(torch.stack([rows_f, cols_f_local]), vals_f, (num_interior, num_interior), device=self.device).coalesce()
        FF_modified = -boundary_contribution
        u_interior = torch.linalg.solve(M_f.to_dense(), FF_modified)
        u_final_flat = h1_flat.clone()
        u_final_flat[self.interior_k] = u_interior
        return u_final_flat
    def compute_neumann(self, u_flat, f_flat):
        u_grid = u_flat.reshape(self.N, self.N).T; f_grid = f_flat.reshape(self.N, self.N).T
        g = {'left': f_grid[:, 0] * (1.5 * u_grid[:, 0] - 2 * u_grid[:, 1] + 0.5 * u_grid[:, 2]) / self.h, 'right': f_grid[:, -1] * (1.5 * u_grid[:, -1] - 2 * u_grid[:, -2] + 0.5 * u_grid[:, -3]) / self.h, 'bottom': f_grid[0, :] * (1.5 * u_grid[0, :] - 2 * u_grid[1, :] + 0.5 * u_grid[2, :]) / self.h, 'top': f_grid[-1, :] * (1.5 * u_grid[-1, :] - 2 * u_grid[-2, :] + 0.5 * u_grid[-3, :]) / self.h}
        return torch.cat(list(g.values()))

class BarronNet2D(nn.Module):
    def __init__(self, n_neurons: int, input_dim: int = 2, t_dtype=torch.float64, device=torch.device("cpu")):
        super().__init__()
        self.n = n_neurons
        self.input_dim = input_dim
        self.device = device
        
        a = torch.rand(n_neurons, dtype=t_dtype, device=device)
        b = torch.randn(n_neurons, input_dim, dtype=t_dtype, device=device)
        c = torch.randn(n_neurons, dtype=t_dtype, device=device)
        
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)
        self.c = nn.Parameter(c)
        
        self._project_parameters()

    @staticmethod
    def _project_bc_tensors(b: torch.Tensor, c: torch.Tensor):
        b_l1 = torch.sum(torch.abs(b), dim=1)
        norm_factor = b_l1 + torch.abs(c)
        norm_factor = torch.where(norm_factor == 0, torch.ones_like(norm_factor), norm_factor)
        b_normalized = b / norm_factor.unsqueeze(1)
        c_normalized = c / norm_factor
        return b_normalized, c_normalized

    def _project_parameters(self):
        with torch.no_grad():
            b_proj, c_proj = self._project_bc_tensors(self.b.data, self.c.data)
            self.b.data.copy_(b_proj)
            self.c.data.copy_(c_proj)

    def forward(self, x: torch.Tensor):
        linear = x @ self.b.T + self.c
        activated = torch.relu(linear)
        output = activated @ self.a
        return output / self.n
    
    @classmethod
    def from_smaller(cls, smaller_model: "BarronNet2D", num_new_neurons: int) -> "BarronNet2D":
        n_old = smaller_model.n
        n_new = n_old + num_new_neurons
        
        new_model = cls(n_new, smaller_model.input_dim, smaller_model.a.dtype, smaller_model.device)

        with torch.no_grad():
            new_model.a.data[:n_old] = smaller_model.a.data
            new_model.b.data[:n_old, :] = smaller_model.b.data
            new_model.c.data[:n_old] = smaller_model.c.data
            new_model._project_parameters()
        return new_model

# -----------------------------------------------------------------------------
# 3. 数据生成与工具函数
# -----------------------------------------------------------------------------

def compute_h1_regularization(
    f_flat: torch.Tensor, N: int, h: torch.Tensor, a_reg_param: float
):
    """
    a_reg * ||f||_{H^1(Ω)} with the correct grid spacing Δ = 1/(N-1)
    Note: do NOT use pde_solver.h here, it equals 2/(N-1) in your solver.
    """
    # 使用真实的采样网格步长 Δ=1/(N-1)（与 linspace(0,1,N) 一致）
    delta = 1.0 / (N - 1)

    # 与 PDESolver 约定一致 (Y, X)
    f_grid = f_flat.reshape(N, N).T

    # 二阶边界差分；注意返回顺序为 (沿第0维, 沿第1维) = (y, x)
    df_dy, df_dx = torch.gradient(f_grid, spacing=(delta, delta), edge_order=2)

    # ∫Ω f^2 dx ≈ sum(f^2) * Δ^2,  ∫Ω |∇f|^2 dx ≈ sum((fx^2+fy^2)) * Δ^2
    l2_norm_sq   = torch.sum(f_grid**2) * (delta**2)
    grad_l2_sq   = torch.sum(df_dx**2 + df_dy**2) * (delta**2)

    h1_norm = torch.sqrt(l2_norm_sq + grad_l2_sq + 1e-30)
    return a_reg_param * h1_norm


# --- END MODIFICATION ---

def get_true_f(grid):
    x, y = grid[:, 0], grid[:, 1]
    return x + y + 1

def eit_generate_ground_truth(pde_solver: PDESolver):
    f_true_flat = get_true_f(pde_solver.grid)
    x = pde_solver.grid[:, 0].reshape(pde_solver.N, pde_solver.N).T
    h1_grid = torch.zeros_like(x)
    h1_grid[0, :] = torch.sin(torch.pi * x[0, :])
    h1_flat = h1_grid.T.ravel()
    with torch.no_grad():
        u_true_flat = pde_solver.solve(f_true_flat, h1_flat)
    g_true = pde_solver.compute_neumann(u_true_flat, f_true_flat)
    return {"f_true": f_true_flat, "h1": h1_flat, "g_true": g_true}

def add_noise(g_exact: torch.Tensor, delta: float) -> torch.Tensor:
    noise = (2.0 * torch.rand_like(g_exact) - 1.0) * delta
    return g_exact + noise

# -----------------------------------------------------------------------------
# 4. 核心训练函数
# -----------------------------------------------------------------------------
def eit_expanding_nn_warm_start(
    delta: float, g_delta: torch.Tensor, pde_solver: PDESolver, 
    h1_flat: torch.Tensor, f_true: torch.Tensor
):
    rel_errs, n_vals = [], []
    stop_n = None
    model = None
    current_n = N_NEURONS_START
    previous_n = 0
    pbar = tqdm(total=(N_NEURONS_MAX - N_NEURONS_START) // N_NEURONS_STEP + 1, 
                desc=f"Expanding neurons for δ={delta}")

    while current_n <= N_NEURONS_MAX:
        if model is None:
            model = BarronNet2D(current_n, t_dtype=DTYPE, device=device)
        else:
            num_new_neurons = current_n - previous_n
            model = BarronNet2D.from_smaller(model, num_new_neurons=num_new_neurons)

        model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = lambda pred, target: torch.sqrt(torch.mean((pred - target)**2))

        for _ in range(EPOCHS_INCREMENT):
            opt.zero_grad()
            f_pred = model(pde_solver.grid)
            u_pred = pde_solver.solve(f_pred, h1_flat)
            g_pred = pde_solver.compute_neumann(u_pred, f_pred)
            
            # --- MODIFIED: Changed regularization term to H^1 norm ---
            # The regularization is β_n * R(f), where R(f) = a * ||f||_H^1.
            # β_n corresponds to c0 / sqrt(n), and 'a' corresponds to a_reg.
            reg_h1 = compute_h1_regularization(
                f_pred, pde_solver.N, pde_solver.h, a_reg
            )
            reg_term = (c0 / math.sqrt(current_n)) * reg_h1
            # --- END MODIFICATION ---
            
            loss = loss_fn(g_pred, g_delta) + reg_term
            loss.backward()
            opt.step()
            model._project_parameters()

        with torch.no_grad():
            f_pred = model(pde_solver.grid)
            
            # 计算 L2 相对误差 (相对于真实 f_true)
            rel_err = (torch.sqrt(torch.sum((f_pred - f_true) ** 2)) / torch.sqrt(torch.sum(f_true ** 2))).item()
            
            # Discrepancy Principle Logic
            # 计算 J_n (在带噪数据 g_delta 上的 RMSE)
            u_final = pde_solver.solve(f_pred, h1_flat)
            g_final_pred = pde_solver.compute_neumann(u_final, f_pred)
            J_n = loss_fn(g_final_pred, g_delta).item()

            # 判断是否满足停止条件
            if stop_n is None and J_n <= TAU * delta:
                stop_n = current_n
                # 打印提示信息，但继续运行直到最大神经元数量
                pbar.write(f"--> Discrepancy principle met at n={current_n} (J_n={J_n:.2e} <= τ*δ={TAU*delta:.2e})")

        n_vals.append(current_n)
        rel_errs.append(rel_err)
        pbar.set_postfix({"n": current_n, "rel_err": f"{rel_err:.3e}", "J_n": f"{J_n:.2e}"})
        pbar.update(1)

        previous_n = current_n
        if current_n == N_NEURONS_MAX: break
        current_n = min(current_n + N_NEURONS_STEP, N_NEURONS_MAX)
        
    pbar.close()
    return n_vals, rel_errs, stop_n

# -----------------------------------------------------------------------------
# 5. 主实验循环
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    pde_solver = PDESolver(N=N_GRID, device=device, dtype=DTYPE)
    
    for seed in SEED_LIST:
        print(f"\n{'='*30} Seed = {seed} {'='*30}")
        set_seed(seed)
        gt = eit_generate_ground_truth(pde_solver)
        results = {}

        for delta in DELTA_LIST:
            g_delta = add_noise(gt["g_true"], delta)
            
            n_vals, rel_errs, stop_n = eit_expanding_nn_warm_start(
                delta, g_delta, pde_solver, gt["h1"], gt["f_true"]
            )
            
            results[str(delta)] = {
                "n_vals": np.array(n_vals),
                "rel_errs": np.array(rel_errs),
                "stop_n": stop_n,
            }

        save_path = Path(f"EIT_A2_927_{seed}.npz")
        np.savez_compressed(save_path, **results)
        print(f"\n✅ Results for seed {seed} saved to {save_path.resolve()}")

        del gt, results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()