"""所有合格周期按原始完整度评分融合，不按拟合残差重新挑选或修改权重。"""
import numpy as np
from data_types import FusedModel


def fuse_models(models):
    """融合周期模型。输入：非空周期模型列表；输出：平均系数、周期间加权离散矩阵、频率统计。

    使用描述性二阶矩 Σa_c(b_c-b̄)(b_c-b̄)^T，不作无偏修正，不加入 GP 后验方差。
    任意相位的周期离散度是 F(φ)^T S F(φ)，表示周期重复性而非均值标准误。
    """
    coefficients = np.array([model.coefficients for model in models])
    scores = np.array([model.cycle.score for model in models])
    weights = scores / scores.sum()
    mean = weights @ coefficients
    difference = coefficients - mean
    scatter = difference.T @ (weights[:, None] * difference)
    frequencies = np.array([model.cycle.frequency_hz for model in models])
    return FusedModel(mean, scatter, weights, float(weights @ frequencies),
                       float(frequencies.min()), float(frequencies.max()))
