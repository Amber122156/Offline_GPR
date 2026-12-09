"""以展开相位划分周期，使用原始数据评分，使用修复后的样本独立去均值。"""
import numpy as np
from data_types import CycleData
from preprocessing import raw_completeness


def extract_cycles(data, phase_result, cfg):
    """划分并筛选完整周期。输入：修复/原始数据及相位结果；输出：合格周期列表和周期级筛选记录。

    周期边界由相位跨越整数 2π 的时刻决定，不用每个波峰独立扭曲时间。
    完整度只用真实时间戳；周期均值和训练观测使用修复数据，保留 rad/s 原始尺度。
    相位跟踪与训练使用同一份实测及局部补点序列，各周期沿用跟踪得到的共同相位。
    """
    cycles, rows = [], []
    cycle_id = 0
    for first, last in phase_result.segments:
        time = phase_result.time[first:last]
        phase = phase_result.phase[first:last]
        levels = np.arange(np.ceil(phase[0] / (2 * np.pi)),
                           np.floor(phase[-1] / (2 * np.pi)) + 1) * 2 * np.pi
        edges = np.interp(levels, phase, time)
        for c in range(len(edges) - 1):
            start, end = float(edges[c]), float(edges[c + 1])
            cycle_id += 1
            left, right = np.searchsorted(data.time, [start, end])
            train_t, train_y = data.time[left:right], data.channel[left:right]
            phase_left = max(0, np.searchsorted(time, start) - 1)
            phase_right = min(len(time), np.searchsorted(time, end) + 1)
            locked = bool(np.all(phase_result.valid[first + phase_left:first + phase_right]))
            raw_count, coverage, missing = raw_completeness(data.raw_time, start, end,
                                                            data.nominal_dt, cfg.gap_detect_dt_factor)
            score = coverage ** cfg.coverage_power * np.exp(-cfg.gap_penalty * missing)
            frequency = 1 / (end - start)
            reason = "accepted"
            if not locked:
                reason = "phase_not_locked_or_initializing"
            elif coverage < cfg.cycle_min_raw_coverage:
                reason = "raw_coverage_too_low"
            elif missing > cfg.cycle_max_missing_fraction:
                reason = "continuous_missing_too_long"
            elif score < cfg.cycle_min_score:
                reason = "score_too_low"
            elif len(train_y) < cfg.cluster_centers:
                reason = "samples_less_than_cluster_centers"
            mean = float(np.mean(train_y))
            rows.append(dict(cycle_id=cycle_id, start_s=start, end_s=end, frequency_hz=frequency,
                             raw_count=raw_count, training_count=len(train_y), coverage=coverage,
                             max_missing_fraction=missing, score=float(score), mean_channel_rad_s=mean,
                             decision=reason))
            if reason == "accepted":
                cycle_phase = np.interp(train_t, time, phase) - levels[c]
                cycles.append(CycleData(cycle_id, start, end, train_t, cycle_phase, train_y - mean,
                                        mean, raw_count, len(train_y), coverage, missing, float(score), frequency))
    return cycles, rows
