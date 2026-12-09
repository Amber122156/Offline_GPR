"""内部数据契约：时间以日志起点为零（s）；channel 表示本次所选轴角速度（rad/s）。"""
from dataclasses import dataclass
import numpy as np


@dataclass
class RawGyroData:
    time: np.ndarray
    channel: np.ndarray
    source_index: np.ndarray
    nominal_dt: float
    log_start_us: int
    device_id: int
    source_path: str


@dataclass
class ProcessedGyroData:
    # raw_* 是删除无效/重复记录并排序后的真实观测，未插值、未改写数值。
    raw_time: np.ndarray
    raw_channel: np.ndarray
    raw_source_index: np.ndarray
    time: np.ndarray
    channel: np.ndarray
    segments: list[tuple[int, int]]     # time/channel 中的半开索引范围
    nominal_dt: float
    records: list[dict]


@dataclass
class PhaseResult:
    time: np.ndarray
    channel: np.ndarray
    phase: np.ndarray                  # 每个连续片段内严格递增，跨片段不延续计数
    frequency: np.ndarray
    valid: np.ndarray
    correlation: np.ndarray
    alignment_error: np.ndarray
    segments: list[tuple[int, int]]


@dataclass
class CycleData:
    cycle_id: int
    start_s: float
    end_s: float
    time: np.ndarray
    phase: np.ndarray
    centered_channel: np.ndarray
    mean_channel: float
    raw_count: int
    training_count: int
    coverage: float
    max_missing_fraction: float
    score: float
    frequency_hz: float


@dataclass
class CycleModel:
    cycle: CycleData
    coefficients: np.ndarray
    fit_rmse: float


@dataclass
class FusedModel:
    coefficients: np.ndarray
    coefficient_scatter: np.ndarray
    weights: np.ndarray
    frequency_mean_hz: float
    frequency_min_hz: float
    frequency_max_hz: float


@dataclass
class ValidationResult:
    cycles: list[CycleData]
    predicted: list[np.ndarray]
    corrected: list[np.ndarray]
    metrics: dict
