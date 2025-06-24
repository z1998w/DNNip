

from __future__ import annotations
import math
import random
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# 全局配置
# -----------------------------------------------------------------------------
SEED = 198
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 问题维度
N = 20  # Grid size

# 训练配置
EPOCHS_FIRST = 6000       # 第一个网络的训练周期
EPOCHS_INCREMENT = 5000   # 后续网络的训练周期
LR = 0.001          
TAU = 1.5               # Discrepancy principle multiplier

c0 = 0.01
a_reg = 0.01

# 神经元增长配置
START_NEURONS = 5       # 从5个神经元开始
NEURON_STEP = 5         # 每次增加5个神经元
MAX_NEURONS = 300       # 最大到300个神经元

# 预计算常量
h = 1.0 / (N - 1)
h_sq = h**2
h_sq_4 = 4 * h_sq

# 预计算网格索引
i = torch.arange(1, N-1, device=device)
j = torch.arange(1, N-1, device=device)
I, J = torch.meshgrid(i, j)
I, J = I.reshape(-1), J.reshape(-1)
idx = I * N + J
left_idx, right_idx = (I-1)*N + J, (I+1)*N + J
down_idx, up_idx = I*N + (J-1), I*N + (J+1)

# 预计算掩码
mask = torch.ones((N, N), dtype=bool, device=device)
mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1] = [False]*4
mask_flat = mask.reshape(-1)

_COLOURS = ["royalblue", "seagreen", "crimson", "darkorange", "purple", "teal"]


def u_exact(x, y): return torch.sin(x)*(1 - x)*y*(1 - y)
def a_exact(x, y): return x + y
def f_rhs(x, y):
    ux  = torch.cos(x)*(1 - x)*y*(1 - y) - torch.sin(x)*y*(1 - y)
    uxx = -2*torch.cos(x)*y*(1 - y) - torch.sin(x)*y*(1 - y)
    uy  = torch.sin(x)*(1 - x)*(1 - 2*y)
    uyy = -2*torch.sin(x)*(1 - x)
    a = x + y
    ax, ay = torch.ones_like(x), torch.ones_like(y)
    return ax*ux + a*uxx + ay*uy + a*uyy

def build_system_matrix(sigma_flat):
    sigma = sigma_flat.reshape(N, N)
    sigma_left = 2.0 / (1/sigma[I, J] + 1/sigma[I-1, J])
    sigma_right = 2.0 / (1/sigma[I, J] + 1/sigma[I+1, J])
    sigma_down = 2.0 / (1/sigma[I, J] + 1/sigma[I, J-1])
    sigma_up = 2.0 / (1/sigma[I, J] + 1/sigma[I, J+1])
    center_val = -(sigma_left + sigma_right + sigma_down + sigma_up) / h_sq
    left_val = sigma_left/h_sq - (sigma[I, J] - sigma[I-1, J])/h_sq_4
    right_val = sigma_right/h_sq + (sigma[I+1, J] - sigma[I, J])/h_sq_4
    down_val = sigma_down/h_sq - (sigma[I, J] - sigma[I, J-1])/h_sq_4
    up_val = sigma_up/h_sq + (sigma[I, J+1] - sigma[I, J])/h_sq_4
    rows = torch.cat([idx, idx, idx, idx, idx])
    cols = torch.cat([idx, left_idx, right_idx, down_idx, up_idx])
    values = torch.cat([center_val, left_val, right_val, down_val, up_val])
    return torch.sparse_coo_tensor(torch.stack([rows, cols]), values, (N*N, N*N), device=device)

def compute_neumann(u, sigma):
    u = u.reshape(N, N)
    sigma = sigma.reshape(N, N)
    g2 = {}
    g2['bottom'] = sigma[:, 0] * (1.5*u[:, 0] - 2*u[:, 1] + 0.5*u[:, 2]) / h
    g2['top'] = sigma[:, -1] * (1.5*u[:, -1] - 2*u[:, -2] + 0.5*u[:, -3]) / h
    g2['left'] = sigma[0, :] * (1.5*u[0, :] - 2*u[1, :] + 0.5*u[2, :]) / h
    g2['right'] = sigma[-1, :] * (1.5*u[-1, :] - 2*u[-2, :] + 0.5*u[-3, :]) / h
    return g2

def add_noise(g2_true, delta):
    g2_noisy = {}
    for key in g2_true:
        g2_noisy[key] = g2_true[key] + (2.0 * torch.rand_like(g2_true[key]) - 1.0) * delta
    return g2_noisy
    
class TwoLayerNet(nn.Module):
    def __init__(self, n_neurons: int, t_dtype=torch.float32):
        super().__init__()
        if n_neurons < 1: raise ValueError("n_neurons must be at least 1")
        self.n = n_neurons
        a = torch.randn(n_neurons, dtype=t_dtype, device=device)
        b = torch.randn(n_neurons, 2, dtype=t_dtype, device=device)
        c = torch.randn(n_neurons, dtype=t_dtype, device=device)
        self.a = nn.Parameter(a)
        self.b = nn.Parameter(b)
        self.c = nn.Parameter(c)
        self._project_parameters()

    def _project_parameters(self):
        with torch.no_grad():
            b_l1 = torch.sum(torch.abs(self.b.data), dim=1)
            c_abs = torch.abs(self.c.data)
            scale = torch.clamp(b_l1 + c_abs, min=1e-6)
            self.b.data /= scale.unsqueeze(1)
            self.c.data /= scale
            self.b.data[0].fill_(0)
            self.c.data[0].fill_(1)
            self.a.data.clamp_min_(1e-6)

    def forward(self, x: torch.Tensor):
        linear = torch.matmul(x, self.b.T) + self.c
        activated = torch.relu(linear)
        return activated @ self.a / self.n

    @classmethod
    def from_smaller(cls, prev: "TwoLayerNet", extra_neurons: int):
        n_new = prev.n + extra_neurons
        model = cls(n_new, t_dtype=prev.a.dtype)
        with torch.no_grad():
            model.a.data[:prev.n] = prev.a.data
            model.b.data[:prev.n] = prev.b.data
            model.c.data[:prev.n] = prev.c.data
        return model
# -----------------------------------------------------------------------------
def R_of_f(model: TwoLayerNet, a_reg: float = 1.0):
    # 计算每个神经元j的 (||b_j||_1 + |c_j|)
    b_l1_norm = torch.sum(torch.abs(model.b), dim=1)  # 形状 [n_neurons]
    bc_term = b_l1_norm + torch.abs(model.c)          # 形状 [n_neurons]
    
    # 按公式计算正则化项
    regularization = (a_reg / model.n) * torch.sum(torch.abs(model.a) * bc_term)
    return regularization

def get_ground_truth():
    print("Pre-computing ground truth...", end="")
    start_time = time.time()
    x = torch.linspace(0, 1, N, device=device)
    X, Y = torch.meshgrid(x, x)  # 默认是 'xy' 模式
                 # 转置以模拟 'ij' 行-列索引

    grid = torch.stack([X, Y], dim=-1).reshape(-1, 2)
    sigma_true = a_exact(grid[:, 0], grid[:, 1])
    u_bc = u_exact(grid[:, 0], grid[:, 1])
    f_values = f_rhs(grid[:, 0], grid[:, 1])
    
    A = build_system_matrix(sigma_true).coalesce()
    b = f_values - torch.sparse.mm(A, u_bc.unsqueeze(1)).squeeze(1)
    b_reduced = b[mask_flat]
    A_reduced = A.to_dense()[mask_flat, :][:, mask_flat]
    u_interior = torch.linalg.solve(A_reduced, b_reduced)
    u = u_bc.clone()
    u[mask_flat] = u_interior
    g2_true = compute_neumann(u, sigma_true)
    
    print(f" done in {time.time() - start_time:.4f} seconds.")
    return grid, sigma_true.detach(), g2_true, u_bc.detach(), f_values.detach()

# -----------------------------------------------------------------------------
# 主实验
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # 1. 只计算一次真值
    grid, sigma_true, g2_true, u_bc, f_rhs_values = get_ground_truth()
    
    delta_list = [0.0005, 0.005, 0.05, 0.1, 0.2]
    results = {}

    for delta in delta_list:
        print("\n" + "=" * 60)
        print(f"Running experiment for noise level δ = {delta}")
        
        # 2. 对每个delta，只生成一次噪音数据
        g2_delta = add_noise(g2_true, delta)
        g2_delta_all = torch.cat([g2_delta[k] for k in g2_true]).detach()

        n_vals, rel_errs, stop_n = [], [], None
        prev_model = None
        
        # 3. 严格按照配置的步长增加神经元
        neuron_counts = list(range(START_NEURONS, MAX_NEURONS + 1, NEURON_STEP))
        
        for n in neuron_counts:
            if prev_model is None:
                model = TwoLayerNet(n).to(device)
                epochs = EPOCHS_FIRST
            else:
                model = TwoLayerNet.from_smaller(prev_model, NEURON_STEP).to(device)
                epochs = EPOCHS_INCREMENT
            
            optimizer = torch.optim.Adam(model.parameters(), lr=LR)
            
            for epoch in range(epochs):
                optimizer.zero_grad()
                sigma_pred = model(grid)
                A = build_system_matrix(sigma_pred).coalesce()
                b = f_rhs_values - torch.sparse.mm(A, u_bc.unsqueeze(1)).squeeze(1)
                b_reduced = b[mask_flat]
                
                # 4. 增加 try-except 保护
                try:
                    A_reduced = A.to_dense()[mask_flat, :][:, mask_flat]
                    u_interior = torch.linalg.solve(A_reduced, b_reduced)
                except torch.linalg.LinAlgError:
                    print(f"Warning: Singular matrix at n={n}, epoch={epoch}. Skipping step.")
                    # 清空梯度，防止使用陈旧的梯度
                    optimizer.zero_grad(set_to_none=True)
                    continue

                u = u_bc.clone()
                u[mask_flat] = u_interior
                
                g2_pred = compute_neumann(u, sigma_pred)
                g2_pred_all = torch.cat([g2_pred[k] for k in g2_true])
                reg_term = (c0 / math.sqrt(model.n)) * R_of_f(model, a_reg)
                loss = torch.sqrt(torch.mean((g2_pred_all - g2_delta_all) ** 2))+ reg_term
                loss.backward()
                optimizer.step()
                model._project_parameters()

            # --- 评估当前神经元数量n下的结果 ---
            with torch.no_grad():
                sigma_pred_eval = model(grid)
                A_eval = build_system_matrix(sigma_pred_eval).coalesce()
                b_eval = f_rhs_values - torch.sparse.mm(A_eval, u_bc.unsqueeze(1)).squeeze(1)
                b_reduced_eval = b_eval[mask_flat]
                A_reduced_eval = A_eval.to_dense()[mask_flat, :][:, mask_flat]
                u_interior_eval = torch.linalg.solve(A_reduced_eval, b_reduced_eval)
                u_eval = u_bc.clone()
                u_eval[mask_flat] = u_interior_eval
                
                g2_pred_eval = compute_neumann(u_eval, sigma_pred_eval)
                g2_pred_all_eval = torch.cat([g2_pred_eval[k] for k in g2_true])
                
                J_n = torch.sqrt(torch.mean((g2_pred_all_eval - g2_delta_all) ** 2)).item()
                rel_err = (torch.norm(sigma_pred_eval - sigma_true) / torch.norm(sigma_true)).item()
                
                n_vals.append(n)
                rel_errs.append(rel_err)
                print(f"n={n:3d} | J_n={J_n:.3e} | rel_err={rel_err:.3e}")
                
                if stop_n is None and J_n <= TAU * delta:
                    stop_n = n
                    print(f"Discrepancy principle met at n = {n}; training continues to max_n.")
            
            prev_model = model
        
        if stop_n is None:
            stop_n = MAX_NEURONS
        results[delta] = (n_vals, rel_errs, stop_n)

    # ---------------- 绘图 ----------------
    plt.figure(figsize=(10, 8))
    for idx, delta in enumerate(delta_list):
        n_vals, rel_errs, stop_n = results[delta]
        colour = _COLOURS[idx % len(_COLOURS)]
        try:
            stop_idx = n_vals.index(stop_n)
            plt.plot(n_vals, rel_errs, color=colour, label=fr"$\delta={delta}$", linewidth=2)
            plt.axvline(stop_n, color=colour, linestyle="--", alpha=0.8, linewidth=1.5)
            plt.scatter(stop_n, rel_errs[stop_idx], color=colour, edgecolors="black", s=80, zorder=5)
        except ValueError:
             print(f"Warning: stop_n={stop_n} not found in n_vals for delta={delta}. Plotting without markers.")
             plt.plot(n_vals, rel_errs, color=colour, label=fr"$\delta={delta}$ (no stop)", linewidth=2)


    plt.xlabel(r"Number of neurons $n$", fontsize=20, fontweight="bold")
    plt.ylabel(r"Relative $L^2$ error", fontsize=20, fontweight="bold")
    plt.title(f"Error with Increasing $n$ (seed = {SEED})", fontsize=24, fontweight="bold")
    plt.legend(fontsize=15)
    plt.tight_layout()
    plt.xticks(fontsize=16)
    plt.yticks(fontsize=16)
    out = Path(f"EIT_A2_relative_L2_error_vs_n_{SEED}.png")
    plt.savefig(out, dpi=300)
    print(f"Plot saved to {out.resolve()}")
    plt.show()