"""论文有限阶傅里叶核的周期 GPR；在等价的低维权重空间求解后验均值。"""
import numpy as np
from data_types import CycleModel


def fourier_basis(phase, harmonics):
    """生成共同基函数。输入：任意形状相位数组、阶数 H；输出：末维为 [sinφ,cosφ,...,sinHφ,cosHφ] 的数组。"""
    angles = np.asarray(phase)[..., None] * np.arange(1, harmonics + 1)
    return np.stack((np.sin(angles), np.cos(angles)), axis=-1).reshape((*angles.shape[:-1], 2 * harmonics))


def predict(coefficients, phase):
    """预测零均值周期分量。输入：交错排列的系数和相位；输出：rad/s 波形，形状与相位一致。"""
    return fourier_basis(phase, len(coefficients) // 2) @ coefficients


def cluster_observations(phase, values, cfg):
    """按单位圆球面 k-means 聚类。输入：相位、去均值观测；输出：簇相位、观测均值和簇内方差。

    以 1-cos(相位差) 比较圆周距离，保证 0 与 2π 等价；簇内方差沿用论文用作观测噪声，
    不除以簇内样本数。低样本量的方差下限由 noise_std_floor_rad_s 控制。
    """
    wrapped = np.mod(phase, 2 * np.pi)
    count = cfg.cluster_centers
    # 初始中心取实际观测相位，依次最大化到已有中心的最小圆周距离。
    centers = np.empty(count)
    centers[0] = wrapped[np.argmin(wrapped)]
    distance = 1 - np.cos(wrapped - centers[0])
    for index in range(1, count):
        centers[index] = wrapped[np.argmax(distance)]
        distance = np.minimum(distance, 1 - np.cos(wrapped - centers[index]))
    for _ in range(cfg.cluster_iterations):
        labels = np.argmax(np.cos(wrapped[:, None] - centers[None, :]), axis=1)
        sizes = np.bincount(labels, minlength=count)
        sin_sum = np.bincount(labels, weights=np.sin(wrapped), minlength=count)
        cos_sum = np.bincount(labels, weights=np.cos(wrapped), minlength=count)
        new = np.mod(np.arctan2(sin_sum / sizes, cos_sum / sizes), 2 * np.pi)
        movement = np.max(np.abs(np.angle(np.exp(1j * (new - centers)))))
        centers = new
        if movement < cfg.cluster_tolerance_rad:
            break
    labels = np.argmax(np.cos(wrapped[:, None] - centers[None, :]), axis=1)
    sizes = np.bincount(labels, minlength=count)
    means = np.bincount(labels, weights=values, minlength=count) / sizes
    variances = np.bincount(labels, weights=(values - means[labels]) ** 2, minlength=count) / sizes
    variances = np.maximum(variances, cfg.noise_std_floor_rad_s ** 2)
    return centers, means, variances


def fit_periodic(phase, centered_values, cfg):
    """拟合周期 GPR。输入：共同相位下的去均值数据；输出：共同傅里叶基的后验均值系数。

    k(φa,φb)=2 F(φa)^T F(φb)，等价先验 b~N(0,2I)。
    后验均值解：(I/2 + F^T Σn^-1 F)b = F^T Σn^-1 y。
    此后验均值与核矩阵 GPR 的预测均值等价。
    """
    centers, means, variance = cluster_observations(phase, centered_values, cfg)
    design = fourier_basis(centers, cfg.harmonics)
    precision = np.eye(2 * cfg.harmonics) * 0.5 + design.T @ (design / variance[:, None])
    return np.linalg.solve(precision, design.T @ (means / variance))


def fit_cycles(cycles, cfg):
    """逐周期独立拟合。输入：合格周期列表和共同配置；输出：周期模型列表，不改变评分或波形尺度。"""
    models = []
    for cycle in cycles:
        coefficients = fit_periodic(cycle.phase, cycle.centered_channel, cfg)
        error = cycle.centered_channel - predict(coefficients, cycle.phase)
        models.append(CycleModel(cycle, coefficients, float(np.sqrt(np.mean(error ** 2)))))
    return models
