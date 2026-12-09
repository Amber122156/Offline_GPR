"""FIFO 序列的 FFT 估频、临时 GPR 学习及历史预测互相关相位校正。"""
import logging
import numpy as np
from data_types import PhaseResult
from preprocessing import raw_completeness
from periodic_gpr import fit_periodic, predict


def analysis_segments(data, cfg, start, end):
    """选取连续观测区间。输入：处理数据、配置和时间范围；输出：FIFO 实测及短缺口补点的片段列表。

    保留实测时间和值；局部补点来自预处理，长缺口两侧分别处理。
    """
    segments = []
    for first, last in data.segments:
        left = max(start, data.time[first] + cfg.segment_edge_trim_s)
        right = min(end, data.time[last - 1] - cfg.segment_edge_trim_s)
        a, b = np.searchsorted(data.time, [left, right])
        if right - left >= cfg.spectrum_window_s:
            segments.append((data.time[a:b], data.channel[a:b]))
    return segments


def estimate_frequency(time, values, cfg):
    """以 FFT 搜索基频。输入：连续 FIFO 窗口的时间、channel 和配置；输出：主峰 Hz、峰值功率比、带内标志。

    短缺口已局部补点，采样间隔取实际时间跨度/(点数-1)，FFT 按此等间隔近似解释窗口。
    去均值后加 Hann 窗，补零细化频率网格；补零不产生时间样本，也不提高窗口的物理分辨率。
    """
    dt = (time[-1] - time[0]) / (len(time) - 1)
    count = 1 << int(np.ceil(np.log2(max(len(time), 1 / (dt * cfg.frequency_step_hz)))))
    frequency = np.fft.rfftfreq(count, dt)
    spectrum = np.fft.rfft((values - np.mean(values)) * np.hanning(len(values)), n=count)
    selected = (frequency >= cfg.frequency_min_hz) & (frequency <= cfg.frequency_max_hz)
    frequency, power = frequency[selected], np.abs(spectrum[selected]) ** 2
    peak = int(np.argmax(power))
    ratio = power[peak] / max(float(np.median(power)), np.finfo(float).tiny)
    return float(frequency[peak]), float(ratio), 0 < peak < len(power) - 1


def spectrum_windows(time, channel, data, cfg):
    """遍历 FFT 窗口。输入：连续序列、原始质量数据和配置；输出：窗口末索引、起索引、频率、可用性。

    覆盖率只计算真实观测；插值不提高质量评分，搜索带边缘的主峰不用于更新。
    """
    end = int(np.searchsorted(time, time[0] + cfg.spectrum_window_s))
    while end < len(time):
        first = int(np.searchsorted(time, time[end] - cfg.spectrum_window_s))
        frequency, ratio, interior = estimate_frequency(time[first:end + 1], channel[first:end + 1], cfg)
        _, coverage, _ = raw_completeness(data.raw_time, time[first], time[end],
                                          data.nominal_dt, cfg.gap_detect_dt_factor)
        good = coverage >= cfg.frequency_min_raw_coverage and ratio >= cfg.frequency_min_peak_ratio and interior
        yield end, first, frequency, good
        end = int(np.searchsorted(time, time[end] + cfg.spectrum_update_s))


def match_phase(time, values, predicted, frequency):
    """以历史波形互相关求偏移。输入：同一时间区间的实测/预测及频率；输出：相位误差 rad、相关度。

    搜索整数样本位移 k，将其换算为 2π*f*dt*k；周期等价偏移折回 [-π,π]。
    峰值按相关和选择，质量相关度用该位移下实际重叠部分的范数归一化。
    """
    measured = values - np.mean(values)
    estimate = predicted - np.mean(predicted)
    correlation = np.correlate(estimate, measured, mode="full")
    best = int(np.argmax(correlation))
    lag = best - (len(values) - 1)
    if lag >= 0:
        observed, aligned = measured[:len(values) - lag], estimate[lag:]
    else:
        observed, aligned = measured[-lag:], estimate[:len(values) + lag]
    norm = np.linalg.norm(observed) * np.linalg.norm(aligned)
    similarity = correlation[best] / max(float(norm), np.finfo(float).tiny)
    dt = (time[-1] - time[0]) / (len(time) - 1)
    error = 2 * np.pi * frequency * dt * lag
    return float(np.arctan2(np.sin(error), np.cos(error))), float(np.clip(similarity, -1, 1))


def fit_temporary(channel, phase, cfg):
    """更新临时 GPR。输入：含足够完整周期的历史 channel、递增相位和配置；输出：临时模型系数。

    只取最近 temporary_cycles 个已结束周期，每周期独立去均值；相位沿用历史标签。
    """
    groups = np.floor(phase / (2 * np.pi)).astype(int)
    last_complete = int(groups[-1]) - 1
    first, last = np.searchsorted(groups, [last_complete - cfg.temporary_cycles + 1, last_complete + 1])
    centered = channel[first:last].copy()
    selected_groups = groups[first:last]
    for group in range(last_complete - cfg.temporary_cycles + 1, last_complete + 1):
        selected = selected_groups == group
        centered[selected] -= np.mean(centered[selected])
    return fit_periodic(phase[first:last], centered, cfg)


def track_phase(data, cfg, start_s, end_s, *, adaptive, coefficients=None):
    """按时序跟踪相位。输入：数据、范围、学习模式及可选的已有系数；输出：逐采样点的 PhaseResult。

    adaptive=True 时，足够数据到达后建立临时 GPR，并在完整周期结束时更新最近周期的模型。
    adaptive=False 时，调用者提供冻结系数，全程不拟合。两种模式均保存预测生成时的历史值。
    每段先等待有效 FFT；已有模型用于断点后的共同相位初始化，第一段初相位任意。
    """
    parts, segments = [], []
    total, updates = 0, 0
    stage = "临时 GPR 学习" if adaptive else "冻结模型验证"
    for time, channel in analysis_segments(data, cfg, start_s, end_s):
        windows = list(spectrum_windows(time, channel, data, cfg))
        initialized = False
        for window_index, (initial, first, frequency, good) in enumerate(windows):
            if not good:
                continue
            phase = 2 * np.pi * frequency * (time - time[0])
            if coefficients is not None:
                left = int(np.searchsorted(time, time[initial] - cfg.correlation_cycles / frequency))
                correction, similarity = match_phase(time[left:initial + 1], channel[left:initial + 1],
                                                      predict(coefficients, phase[left:initial + 1]), frequency)
                if similarity < cfg.phase_min_correlation:
                    continue
                phase[:initial + 1] += correction
            else:
                coefficients = fit_temporary(channel[first:initial + 1], phase[first:initial + 1], cfg)
                updates += 1
            initialized = True
            break
        if not initialized:
            data.records.append(dict(action="exclude_phase_segment", start_s=float(time[0]), end_s=float(time[-1]),
                                     source_index_start=int(data.raw_source_index[np.searchsorted(data.raw_time, time[0])]),
                                     source_index_end=int(data.raw_source_index[np.searchsorted(data.raw_time, time[-1])]),
                                     count=len(time), detail=f"{stage}：频谱或已有模型相关度不足，未建立共同相位"))
            continue
        n = len(time)
        hz = np.full(n, frequency)
        valid = np.zeros(n, dtype=bool)
        similarities, errors = np.zeros(n), np.zeros(n)
        predicted = np.zeros(n)
        predicted[initial] = predict(coefficients, phase[initial])
        next_window = window_index + 1
        last_frequency_time = time[initial]
        next_correlation = time[initial] + cfg.correlation_cycles / frequency
        last_cycle = int(np.floor(phase[initial] / (2 * np.pi)))
        spectrum_ok, correlation_ready = True, False
        error, similarity, stable_time = 0.0, 0.0, 0.0
        for i in range(initial + 1, n):
            if next_window < len(windows) and i == windows[next_window][0]:
                _, _, estimate, spectrum_ok = windows[next_window]
                if spectrum_ok:
                    alpha = 1 - np.exp(-(time[i] - last_frequency_time) / cfg.frequency_filter_tau_s)
                    frequency += alpha * (estimate - frequency)
                last_frequency_time = time[i]
                next_window += 1
            dt = time[i] - time[i - 1]
            step = 2 * np.pi * frequency * dt
            phase[i] = phase[i - 1] + step
            predicted[i] = predict(coefficients, phase[i])
            if time[i] >= next_correlation:
                left = int(np.searchsorted(time, time[i] - cfg.correlation_cycles / frequency))
                if left >= initial:
                    error, similarity = match_phase(time[left:i + 1], channel[left:i + 1],
                                                     predicted[left:i + 1], frequency)
                    limit = min(cfg.phase_correction_max_rad, step * cfg.phase_step_correction_fraction)
                    phase[i] += np.clip(cfg.phase_correction_gain * error, -limit, limit)
                    correlation_ready = True
                next_correlation = time[i] + cfg.correlation_update_s
            cycle = int(np.floor(phase[i] / (2 * np.pi)))
            if adaptive and cycle > last_cycle:
                coefficients = fit_temporary(channel[:i + 1], phase[:i + 1], cfg)
                updates += 1
            last_cycle = cycle
            hz[i], similarities[i], errors[i] = frequency, similarity, error
            locked = (spectrum_ok and correlation_ready and similarity >= cfg.phase_min_correlation
                      and abs(error) <= cfg.phase_max_alignment_error_rad)
            stable_time = stable_time + dt if locked else 0.0
            valid[i] = stable_time >= cfg.phase_settle_cycles / frequency
        parts.append((time, channel, phase, hz, valid, similarities, errors))
        segments.append((total, total + n)); total += n
    if not parts:
        raise ValueError(f"{stage}范围内没有可建立共同相位的连续片段，请核对时间范围、缺口和频带配置。")
    logging.info("%s：临时模型拟合 %d 次，已建立 %d 个相位片段", stage, updates, len(segments))
    arrays = [np.concatenate([part[i] for part in parts]) for i in range(7)]
    return PhaseResult(*arrays, segments)
