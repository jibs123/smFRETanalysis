import numpy as np
import pandas as pd
import os
import glob
from dataclasses import dataclass
from typing import Dict, List, Tuple
from scipy.optimize import minimize
from scipy.linalg import logm

# --- 数据容器定义 ---
@dataclass
class FitResult:
    D: int
    success: bool
    nll: float
    bic: float
    params: np.ndarray
    T: np.ndarray
    pmf: np.ndarray
    dt_seconds: float

# --- 核心功能：动态阈值加载 ---
def load_traces_dynamic_threshold(folder_path: str) -> Dict[str, np.ndarray]:
    """
    遍历文件夹下的 txt 文件，对每个文件计算其自身的平均值作为阈值。
    """
    traces = {}
    file_pattern = os.path.join(folder_path, "*.txt")
    files = glob.glob(file_pattern)
    
    if not files:
        print(f"错误：在文件夹 {folder_path} 中未找到 .txt 文件")
        return traces

    print(f"正在分析文件夹: {folder_path}")
    print(f"采用方案：每条轨迹独立计算平均值作为 FRET 阈值")

    for fpath in files:
        fname = os.path.basename(fpath)
        try:
            # iSMS 格式：跳过前 9 行，读取最后一列 Fit 数据
            data = pd.read_csv(fpath, skiprows=9, header=None, sep='\s+')
            fret_values = data.iloc[:, -1].values
            
            # --- 动态阈值逻辑 ---
            # 计算当前文件的平均值
            local_threshold = np.mean(fret_values)
            
            # 高于平均值为 1 (High)，低于为 0 (Low)
            states = (fret_values > local_threshold).astype(int)
            traces[fname] = states
            
        except Exception as e:
            print(f"文件 {fname} 处理失败: {e}")
            
    print(f"成功处理 {len(traces)} 条轨迹。")
    return traces

# --- 停留时间提取 ---
def extract_dwells(traces: Dict[str, np.ndarray], drop_first_last: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    high_dwells = []
    low_dwells = []

    for s in traces.values():
        if s.size < 2: continue
        
        # 寻找状态切换点
        change_indices = np.where(s[1:] != s[:-1])[0] + 1
        split_indices = np.concatenate(([0], change_indices, [len(s)]))
        
        lens = np.diff(split_indices)
        vals = s[split_indices[:-1]]

        # 如果需要去除首尾不完整的 dwell (建议数据量大时开启)
        if drop_first_last and len(vals) > 2:
            vals = vals[1:-1]
            lens = lens[1:-1]

        high_dwells.extend(lens[vals == 1])
        low_dwells.extend(lens[vals == 0])

    return np.array(high_dwells, dtype=int), np.array(low_dwells, dtype=int)

# --- Coxian 拟合逻辑 (D=1, 2) ---
def _unpack_coxian(theta, D):
    T = np.zeros((D, D)); mu = np.zeros(D)
    idx = 0
    for i in range(D):
        if i < D - 1:
            z = theta[idx:idx+3]; idx += 3
            p = np.exp(z - np.max(z)); p /= p.sum()
            T[i,i], T[i,i+1], mu[i] = p[0], p[1], p[2]
        else:
            z = theta[idx:idx+2]; idx += 2
            p = np.exp(z - np.max(z)); p /= p.sum()
            T[i,i], mu[i] = p[0], p[1]
    return T, mu

def _negloglik(theta, dwells, D):
    T, mu = _unpack_coxian(theta, D)
    pi = np.zeros(D); pi[0] = 1.0
    max_t = int(np.max(dwells))
    pmf = np.zeros(max_t)
    # 快速计算 PMF: f(t) = pi * T^(t-1) * mu
    curr_pi = pi.copy()
    for t in range(1, max_t + 1):
        pmf[t-1] = curr_pi @ mu
        curr_pi = curr_pi @ T
    pmf = np.clip(pmf, 1e-300, None)
    pmf /= pmf.sum()
    return -np.sum(np.log(pmf[dwells - 1]))

def run_fitting(high_dwells, dt):
    results = []
    for D in [1, 2,3]: # 尝试单指数和双指数
        k_params = 3*(D-1)+2
        best = minimize(_negloglik, np.zeros(k_params), args=(high_dwells, D), method='L-BFGS-B')
        bic = k_params * np.log(len(high_dwells)) + 2.0 * best.fun
        T, _ = _unpack_coxian(best.x, D)
        results.append(FitResult(D, best.success, best.fun, bic, best.x, T, None, dt))
    results.sort(key=lambda x: x.bic)
    return results

# --- 执行主程序 ---
if __name__ == '__main__':
    # 1. 设置文件夹路径
    FOLDER = r'C:/Users/Bosong/Desktop/test/1pN'  # 修改这里！
    DT = 0.2  # 采样时间 0.2s

    # 2. 加载并转换数据
    traces_data = load_traces_dynamic_threshold(FOLDER)
    
    if traces_data:
        # 3. 提取 Dwell Times
        # 注意：如果每条轨迹跳变次数较少，建议 drop_first_last 保持为 False
        h_dwells, l_dwells = extract_dwells(traces_data, drop_first_last=False)
        
        print(f"\n汇总统计:")
        print(f"总计提取 High FRET 寿命个数: {len(h_dwells)}")
        print(f"总计提取 Low FRET 寿命个数: {len(l_dwells)}")
        print(f"Low FRET 平均寿命: {np.mean(l_dwells) * DT:.3f} s")

        if len(h_dwells) > 10:
            # 4. 模型拟合
            fits = run_fitting(h_dwells, DT)
            
            print("\n--- 模型选择 (BIC 越小越好) ---")
            for f in fits:
                print(f"D={f.D} 隐藏状态: BIC={f.bic:.2f}")

            # 5. 提取速率矩阵 Q
            best_fit = fits[0]
            print(f"\n最佳模型: D={best_fit.D}")
            
            # 构建转移矩阵 P 并转为速率矩阵 Q
            D = best_fit.D
            P = np.zeros((D+1, D+1))
            P[:D, :D] = best_fit.T
            P[:D, -1] = 1.0 - best_fit.T.sum(axis=1)
            P[-1, -1] = 1.0
            Q = np.real(logm(P) / DT)
            
            print("\n提取的速率矩阵 Q (s^-1):")
            # 状态顺序: H1, (H2...), Low
            labels = [f"H{i+1}" for i in range(D)] + ["Low"]
            q_df = pd.DataFrame(Q, index=labels, columns=labels)
            print(q_df.round(4))