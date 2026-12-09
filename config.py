"""集中修改数值参数"""
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """训练配置。单位写在字段注释中；在 run_training.py 入口统一校验。"""
    output_root: Path = Path(__file__).resolve().parent / "results"
    training_channel: str = "wy"
    fifo_instance: int = 0
    analysis_start_s: float = 20.0        # 相对 ULog 起始时刻，单位 s
    analysis_end_s: float = 80.0
    validation_fraction: float = 0.2     # 末尾连续区间用于阶段性验证

    gap_detect_dt_factor: float = 1.8    # 超过典型采样间隔的此倍数才记为缺口
    short_gap_max_s: float = 0.008       # 仅短缺口线性插值；其余缺口切段
    segment_edge_trim_s: float = 0.010

    spectrum_window_s: float = 1.28     # 真实 FIFO 时间窗口长度，s
    spectrum_update_s: float = 0.16     # 频谱更新间隔，s
    frequency_step_hz: float = 0.02     # FFT 补零后频率网格的最大间距，不是物理分辨率
    frequency_min_hz: float = 8.0
    frequency_max_hz: float = 19.0
    frequency_filter_tau_s: float = 0.5
    frequency_min_raw_coverage: float = 0.85
    frequency_min_peak_ratio: float = 4.0 # 搜索带内主峰功率 / 中位功率
    temporary_cycles: int = 4          # 临时 GPR 使用的最近完整周期数
    correlation_cycles: float = 1.0
    correlation_update_s: float = 0.025 # 在 FIFO 实测及局部补点上触发互相关更新，s
    phase_correction_gain: float = 0.15
    phase_correction_max_rad: float = 0.08
    phase_step_correction_fraction: float = 0.4  # 保证展开相位始终正向推进
    phase_min_correlation: float = 0.75 # 真实观测与周期参考的最低归一化相关度
    phase_max_alignment_error_rad: float = 0.55
    phase_settle_cycles: float = 1.0

    cycle_min_raw_coverage: float = 0.85
    cycle_max_missing_fraction: float = 0.09
    cycle_min_score: float = 0.5
    coverage_power: float = 2.0
    gap_penalty: float = 3.0

    harmonics: int = 3
    cluster_centers: int = 14
    cluster_iterations: int = 40
    cluster_tolerance_rad: float = 1e-6
    noise_std_floor_rad_s: float = 0.01

    export_check_points: int = 2048
    export_max_abs_error_rad_s: float = 1e-5
    runtime_frequency_margin_hz: float = 0.5  # 候选适用频段，不代表已验证整个频段


# 每次只训练一个通道；覆盖表之外的参数沿用 Config 默认值。
training_channel = "wz"  # wx / wy / wz
CHANNEL_AXES = {"wx": "x", "wy": "y", "wz": "z"}
CHANNEL_OVERRIDES = {
    "wx": {"frequency_min_hz": 8.0, "frequency_max_hz": 19.0},
    "wy": {"frequency_min_hz": 8.0, "frequency_max_hz": 19.0},
    "wz": {"frequency_min_hz": 8.0, "frequency_max_hz": 19.0},
}


def build_config(channel, overrides=None):
    """合并默认参数与所选通道参数，返回实际生效配置。"""
    if channel not in CHANNEL_AXES:
        raise ValueError(f"不支持的 training_channel：{channel!r}，请选择 wx / wy / wz")
    profiles = CHANNEL_OVERRIDES if overrides is None else overrides
    values = profiles.get(channel, {})
    unknown = values.keys() - (Config.__dataclass_fields__.keys() - {"training_channel"})
    if unknown:
        raise ValueError(f"通道 {channel} 包含未知或不可覆盖参数：{sorted(unknown)}")
    return replace(Config(), training_channel=channel, **values)


CONFIG = build_config(training_channel)
