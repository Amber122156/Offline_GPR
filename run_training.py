"""入口：输入日志路径，一次运行创建一个独立结果文件夹；错误直接抛出。"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
from config import CONFIG, CHANNEL_AXES
from ulog_reader import read_fifo, decode_fifo
from preprocessing import preprocess
from phase_estimation import track_phase
from cycle_processing import extract_cycles
from periodic_gpr import fit_cycles
from model_fusion import fuse_models
from validation import validate_model
from model_export import export_model
from reporting import write_processing_log, write_reports


def main():
    """运行离线工具。输入：终端日志路径和 config.py；输出：独立结果目录、模型、PX4 头文件及分析记录。

    文件、配置和外部 FIFO 字段在本入口统一校验一次。内部计算按 data_types 的约定执行，
    数据筛选是算法步骤；不捕获并吞掉解析、相位或数值计算错误，不自动改变参数重试。
    """
    parser = argparse.ArgumentParser(description="固定频率悬停：FIFO 单通道周期 GPR 离线训练")
    parser.add_argument("log", nargs="?", help="ULog 路径；省略时在终端输入")
    args = parser.parse_args()
    entered = args.log if args.log is not None else input("请输入 ULog 日志路径：\n").strip()
    path = Path(entered.strip().strip('"').strip("'")).expanduser().resolve(strict=True)
    cfg = CONFIG
    if not path.is_file() or path.suffix.lower() != ".ulg":
        raise ValueError("输入必须是存在的 .ulg 日志文件。")
    checks = {
        "分析范围与验证比例": 0 <= cfg.analysis_start_s < cfg.analysis_end_s and 0 < cfg.validation_fraction < 1,
        "缺口和边界参数": cfg.gap_detect_dt_factor > 1 and 0 < cfg.short_gap_max_s < 1 / cfg.frequency_max_hz and cfg.segment_edge_trim_s >= 0,
        "阶数和聚类数量": isinstance(cfg.harmonics, int) and isinstance(cfg.cluster_centers, int) and 1 <= cfg.harmonics and 2 * cfg.harmonics <= cfg.cluster_centers,
        "频率搜索范围": 0 < cfg.frequency_min_hz < cfg.frequency_max_hz and 0 < cfg.frequency_step_hz < (cfg.frequency_max_hz - cfg.frequency_min_hz) / 3,
        "临时模型窗口长度": isinstance(cfg.temporary_cycles, int) and cfg.temporary_cycles >= 1 and cfg.spectrum_window_s * cfg.frequency_min_hz >= cfg.temporary_cycles + 1,
        "相关窗口长度": 0 < cfg.correlation_cycles / cfg.frequency_min_hz < cfg.spectrum_window_s,
        "迭代和检查数量": all(isinstance(v, int) and v >= 1 for v in (cfg.cluster_iterations, cfg.export_check_points)),
        "更新间隔": 0 < cfg.spectrum_update_s <= cfg.spectrum_window_s and 0 < cfg.correlation_update_s <= cfg.spectrum_window_s,
        "滤波和相位校正": cfg.frequency_filter_tau_s > 0 and 0 < cfg.phase_correction_gain <= 1 and cfg.phase_correction_max_rad > 0 and 0 < cfg.phase_step_correction_fraction < 1,
        "锁定条件": 0 < cfg.phase_min_correlation <= 1 and 0 < cfg.phase_max_alignment_error_rad <= np.pi and cfg.phase_settle_cycles >= 0,
        "质量阈值": 0 < cfg.frequency_min_raw_coverage <= 1 and cfg.frequency_min_peak_ratio > 1 and 0 < cfg.cycle_min_raw_coverage <= 1 and 0 < cfg.cycle_max_missing_fraction < 1 and 0 < cfg.cycle_min_score <= 1,
        "评分和噪声": cfg.coverage_power > 0 and cfg.gap_penalty >= 0 and cfg.noise_std_floor_rad_s > 0 and cfg.cluster_tolerance_rad > 0,
        "导出和频率余量": cfg.export_max_abs_error_rad_s > 0 and cfg.runtime_frequency_margin_hz >= 0,
    }
    failed = [name for name, good in checks.items() if not good]
    if failed:
        raise ValueError("config.py 参数不满足约定：" + "、".join(failed))
    ulog, fifo = read_fifo(path, cfg.fifo_instance)
    axis = CHANNEL_AXES[cfg.training_channel]
    required = {"samples", "timestamp_sample", "dt", "scale", "device_id"} | {f"{axis}[{i}]" for i in range(32)}
    missing_fields = required - fifo.keys()
    if missing_fields:
        raise ValueError(f"sensor_gyro_fifo 缺少字段：{sorted(missing_fields)}")
    if not (np.all((fifo["samples"] >= 1) & (fifo["samples"] <= 32))
            and np.all(np.isfinite(fifo["dt"])) and np.all(fifo["dt"] > 0)
            and np.all(np.isfinite(fifo["scale"])) and np.all(fifo["scale"] > 0)):
        raise ValueError("FIFO 的有效样本数、dt 或 scale 不符合 PX4 字段约定。")
    raw = decode_fifo(path, ulog, fifo, cfg.training_channel)
    if cfg.analysis_end_s > raw.time.max():
        raise ValueError(f"分析终点 {cfg.analysis_end_s:g} s 超过日志 FIFO 终点 {raw.time.max():.3f} s，请修改 config.py。")
    if cfg.cluster_centers >= 1 / (raw.nominal_dt * cfg.frequency_max_hz):
        raise ValueError("聚类中心数量超过一个最快周期的典型样本数，请修改 config.py。")
    if cfg.harmonics * cfg.frequency_max_hz >= 0.5 / raw.nominal_dt:
        raise ValueError("所选最高谐波超过 FIFO 典型采样率可支持的范围，请修改 config.py。")
    # 后续均为已校验数据；数值失败显式抛出，不自动回退或悄悄添加正则项。
    np.seterr(divide="raise", invalid="raise", over="raise")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    output = cfg.output_root / f"{path.stem}_{cfg.training_channel}_{stamp}"
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")])
    snapshot = asdict(cfg); snapshot["output_root"] = str(cfg.output_root)
    (output / "config_used.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    logging.info("结果目录：%s", output)
    logging.info("[1/7] 已恢复 %d 个 FIFO %s 样本，开始数据处理", len(raw.time), cfg.training_channel)
    data = preprocess(raw, cfg)
    write_processing_log(output, data)
    split_s = cfg.analysis_end_s - cfg.validation_fraction * (cfg.analysis_end_s - cfg.analysis_start_s)
    logging.info("[2/7] FFT 估频和临时 GPR 时序学习，验证分界 %.3f s", split_s)
    phase = track_phase(data, cfg, cfg.analysis_start_s, cfg.analysis_end_s, adaptive=True)
    write_processing_log(output, data)
    logging.info("[3/7] 按原始完整度筛选完整周期")
    cycles, rows = extract_cycles(data, phase, cfg)
    if not cycles:
        raise ValueError(f"没有通过完整度和相位锁定要求的周期。数据处理记录已写入 {output}，请核对时间范围和配置。")
    training_cycles = [c for c in cycles if c.end_s <= split_s]
    if not training_cycles:
        raise ValueError("验证分界前没有合格训练周期，请核对时间范围和相位锁定结果。")
    logging.info("[4/7] 独立拟合 %d 个合格周期，其中 %d 个位于验证分界前", len(cycles), len(training_cycles))
    models = fit_cycles(cycles, cfg)
    training_models = [m for m in models if m.cycle.end_s <= split_s]
    training_model = fuse_models(training_models)
    logging.info("[5/7] 冻结训练模型，独立回放验证区间的 FFT 和互相关")
    validation_phase = track_phase(data, cfg, split_s, cfg.analysis_end_s,
                                   adaptive=False, coefficients=training_model.coefficients)
    write_processing_log(output, data)
    validation_cycles, validation_rows = extract_cycles(data, validation_phase, cfg)
    if not validation_cycles:
        raise ValueError("冻结模型验证区间没有合格周期，请核对相位锁定结果、时间范围和配置。")
    validation = validate_model(training_model, validation_cycles)
    fused = fuse_models(models)
    final_fit = validate_model(fused, cycles)
    source_hasher = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            source_hasher.update(block)
    logging.info("[6/7] 检查 float32 波形误差并导出 JSON 和 PX4 头文件")
    model_id, export_error = export_model(output, raw, fused, models, cfg, source_hasher.hexdigest())
    logging.info("[7/7] 写出周期统计、结果说明及分析图")
    write_reports(output, raw, data, phase, rows, models, fused,
                  validation, validation_rows, final_fit, split_s, cfg, model_id, export_error)
    logging.info("完成。模型编号：%s", model_id)
    logging.info("留出验证谐波投影能量下降：%.3f dB", validation.metrics["harmonic_power_reduction_db"])
    logging.info("float32 导出最大绝对误差：%.9g rad/s", export_error)
    logging.info("PX4 模型：%s", output / "px4" / "periodic_gpr_model.hpp")


if __name__ == "__main__":
    main()
