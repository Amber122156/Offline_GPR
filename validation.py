"""使用未参与阶段性融合的连续时间区间评估周期重复性和补偿效果。"""
import numpy as np
from data_types import ValidationResult
from periodic_gpr import predict, fourier_basis


def validate_model(model, cycles):
    """验证固定模型。输入：已融合模型和非空留出周期；输出：逐周期预测、补偿残差和统计指标。

    谐波能量使用共同相位基上的最小二乘投影计算，周期频率分辨能力由实际窗口时长决定。
    验证阶段不重拟合补偿模型，也不修改相位参考或融合权重。
    """
    predicted, corrected = [], []
    before_power, after_power, before_harmonic, after_harmonic, mean_shifts = [], [], [], [], []
    for cycle in cycles:
        estimate = predict(model.coefficients, cycle.phase)
        residual = cycle.centered_channel - estimate
        predicted.append(estimate); corrected.append(residual)
        design = fourier_basis(cycle.phase, len(model.coefficients) // 2)
        before_projection = design @ np.linalg.lstsq(design, cycle.centered_channel, rcond=None)[0]
        after_projection = design @ np.linalg.lstsq(design, residual, rcond=None)[0]
        before_power.append(float(np.mean(cycle.centered_channel ** 2)))
        after_power.append(float(np.mean(residual ** 2)))
        before_harmonic.append(float(np.mean(before_projection ** 2)))
        after_harmonic.append(float(np.mean(after_projection ** 2)))
        mean_shifts.append(float(np.mean(residual)))
    metrics = dict(cycle_count=len(cycles),
                   centered_rms_before_rad_s=float(np.sqrt(np.mean(before_power))),
                   centered_rms_after_rad_s=float(np.sqrt(np.mean(after_power))),
                   harmonic_rms_before_rad_s=float(np.sqrt(np.mean(before_harmonic))),
                   harmonic_rms_after_rad_s=float(np.sqrt(np.mean(after_harmonic))),
                   harmonic_power_reduction_db=float(10 * np.log10(np.mean(before_harmonic) / np.mean(after_harmonic))),
                   max_abs_cycle_mean_shift_rad_s=float(np.max(np.abs(mean_shifts))),
                   mean_abs_cycle_mean_shift_rad_s=float(np.mean(np.abs(mean_shifts))))
    return ValidationResult(cycles, predicted, corrected, metrics)
