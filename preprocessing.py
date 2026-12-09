"""原始数据清理、局部插值与连续片段切分；每项修改写入区间处理记录。"""
import numpy as np
from data_types import ProcessedGyroData


def raw_completeness(time, start, end, nominal_dt, gap_factor):
    """评价原始区间完整度。输入：已排序真实时间、区间和采样间隔；输出：样本数、覆盖率、最大缺失比例。

    覆盖率按真实样本数与预期样本数之比计算。内部间隔超过抖动阈值才算缺口，
    两端到第一个/最后一个真实样本的未覆盖时间也计入最大缺失长度。
    """
    left, right = np.searchsorted(time, [start, end])
    observed = time[left:right]
    if len(observed) == 0:
        return 0, 0.0, 1.0
    duration = end - start
    differences = np.diff(observed)
    missing = np.where(differences > nominal_dt * gap_factor, differences - nominal_dt, 0.0)
    boundary = max(0.0, observed[0] - start - nominal_dt,
                   end - observed[-1] - nominal_dt)
    largest = max(boundary, float(np.max(missing, initial=0.0)))
    return len(observed), min(1.0, len(observed) * nominal_dt / duration), largest / duration


def preprocess(raw, cfg):
    """处理一份日志。输入：FIFO 原始样本和配置；输出：真实观测、修复序列、连续片段及修改记录。

    不覆盖任何保留的实测值。完全重复记录去重；相同时间的冲突值全部排除。
    短缺口只插入局部线性估计点，较长缺口直接切段。评分始终使用 raw_time。
    """
    records = []
    time, channel, source = raw.time.copy(), raw.channel.copy(), raw.source_index.copy()
    order = np.argsort(time, kind="stable")
    moved = np.flatnonzero(order != np.arange(len(order)))
    if len(moved):
        records.append(dict(action="reorder", start_s=float(time.min()), end_s=float(time.max()),
                            source_index_start=int(source.min()), source_index_end=int(source.max()),
                            count=int(len(moved)), detail="按采样时间稳定排序；数值未修改"))
    time, channel, source = time[order], channel[order], source[order]
    keep = np.ones(len(time), dtype=bool)
    _, first_indices, counts = np.unique(time, return_index=True, return_counts=True)
    for start, count in zip(first_indices[counts > 1], counts[counts > 1]):
        end = start + count
        same_value = np.all(channel[start:end] == channel[start])
        keep[start + int(same_value):end] = False
        records.append(dict(action="deduplicate" if same_value else "delete_timestamp_conflict",
                            start_s=float(time[start]), end_s=float(time[end - 1]),
                            source_index_start=int(source[start:end].min()),
                            source_index_end=int(source[start:end].max()),
                            count=int(end - start - int(same_value)),
                            detail="保留第一条完全相同记录" if same_value else "同一采样时刻数值冲突，全部删除"))
    time, channel, source = time[keep], channel[keep], source[keep]
    rt, ry, rs = time.copy(), channel.copy(), source.copy()
    gaps = np.flatnonzero(np.diff(time) > raw.nominal_dt * cfg.gap_detect_dt_factor)
    long_gaps = gaps[(time[gaps + 1] - time[gaps]) > cfg.short_gap_max_s]
    boundaries = np.r_[0, long_gaps + 1, len(time)]
    chunks_t, chunks_y, segments = [], [], []
    offset = 0
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        insert_t, insert_y = [], []
        for i in gaps[(gaps >= first) & (gaps < last - 1)]:
            missing_count = max(1, int(round((time[i + 1] - time[i]) / raw.nominal_dt)) - 1)
            new_t = np.linspace(time[i], time[i + 1], missing_count + 2)[1:-1]
            new_y = np.interp(new_t, time[i:i + 2], channel[i:i + 2])
            insert_t.extend(new_t); insert_y.extend(new_y)
            records.append(dict(action="linear_interpolation", start_s=float(time[i]), end_s=float(time[i + 1]),
                                source_index_start=int(source[i]), source_index_end=int(source[i + 1]),
                                count=missing_count, detail="仅增补缺失位置，未覆盖两端真实样本"))
        st = np.r_[time[first:last], insert_t]
        sy = np.r_[channel[first:last], insert_y]
        order = np.argsort(st, kind="stable")
        chunks_t.append(st[order]); chunks_y.append(sy[order])
        segments.append((offset, offset + len(st))); offset += len(st)
    for i in long_gaps:
        records.append(dict(action="split_gap", start_s=float(time[i]), end_s=float(time[i + 1]),
                            source_index_start=int(source[i]), source_index_end=int(source[i + 1]), count=0,
                            detail=f"间隔 {time[i+1]-time[i]:.9f} s 超过插值阈值 {cfg.short_gap_max_s} s，不插值"))
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        start, end = float(time[first]), float(time[last - 1])
        for left, right in ((start, min(end, start + cfg.segment_edge_trim_s)),
                            (max(start, end - cfg.segment_edge_trim_s), end)):
            records.append(dict(action="exclude_segment_edge", start_s=left, end_s=right,
                                source_index_start=int(source[first]), source_index_end=int(source[last - 1]),
                                count=int(np.sum((time[first:last] >= left) & (time[first:last] <= right))),
                                detail="排除片段边界；原始源索引字段给出所在连续片段，时间字段定位实际排除范围"))
        left = max(cfg.analysis_start_s, start + cfg.segment_edge_trim_s)
        right = min(cfg.analysis_end_s, end - cfg.segment_edge_trim_s)
        if left < right and right - left < cfg.spectrum_window_s:
            records.append(dict(action="exclude_short_segment", start_s=left, end_s=right,
                                source_index_start=int(source[first]), source_index_end=int(source[last - 1]), count=0,
                                detail="剩余连续区间短于真实时间频谱窗口，无法建立有效相位"))
    return ProcessedGyroData(rt, ry, rs, np.concatenate(chunks_t), np.concatenate(chunks_y),
                             segments, raw.nominal_dt, records)
