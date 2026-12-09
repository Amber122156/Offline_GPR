"""写出区间处理记录、周期统计、中文结果说明和五类分析图。"""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from periodic_gpr import predict, fourier_basis
from config import CHANNEL_AXES


def write_processing_log(output, data):
    """保存可追溯的区间处理记录。输入：输出目录和处理数据；输出：processing_log.csv。"""
    fields = ["action", "start_s", "end_s", "source_index_start", "source_index_end", "count", "detail"]
    with (output / "processing_log.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader(); writer.writerows(data.records)


def write_reports(output, raw, data, phase, rows, models, fused,
                  validation, validation_rows, training_fit, split_s, cfg, model_id, export_error):
    """生成运行报告。输入：各阶段结果及配置；输出：周期 CSV、指标 JSON、中文说明和五张 PNG 图。

    留出验证与最终全量模型的拟合效果分别标注；图中的 ±标准差只描述周期间离散程度。
    被排除周期没有拟合误差，CSV 相应单元格留空，decision 给出原因。
    """
    axis = CHANNEL_AXES[cfg.training_channel]
    lookup = {m.cycle.cycle_id: (m, float(w)) for m, w in zip(models, fused.weights)}
    for row in rows:
        cid = row["cycle_id"]
        row["time_partition"] = ("train" if row["end_s"] <= split_s else
                                  "validation" if row["start_s"] >= split_s else "split_boundary")
        if cid in lookup:
            model, weight = lookup[cid]
            row["final_weight"] = weight
            row["fit_rmse_rad_s"] = model.fit_rmse
        else:
            row["final_weight"] = 0.0
            row["fit_rmse_rad_s"] = ""
    with (output / "cycle_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (output / "validation_cycle_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(validation_rows[0]))
        writer.writeheader(); writer.writerows(validation_rows)
    metrics = dict(training_channel=cfg.training_channel, validation=validation.metrics, final_all_cycle_fit=training_fit.metrics,
                   validation_split_s=split_s, model_id=model_id,
                   phase_tracking=dict(training="adaptive_temporary_gpr", validation="frozen_training_fused_model"),
                   export_float32_max_abs_error_rad_s=export_error,
                   validation_note="验证的相位与补偿均调用 split 前的冻结融合模型，不更新 GPR；最终全量拟合另用时序学习的全部合格周期。")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    rejected = {}
    for row in rows:
        if row["decision"] != "accepted":
            rejected[row["decision"]] = rejected.get(row["decision"], 0) + 1
    reasons = "\n".join(f"- `{key}`：{count} 个周期" for key, count in rejected.items())
    text = f"""# 本次离线训练结果

- 模型编号：`{model_id}`
- 日志：`{raw.source_path}`
- 数据：`sensor_gyro_fifo` 实例 {cfg.fifo_instance} 的 {axis} 轴（{cfg.training_channel}），缩放后 rad/s，FRD 板坐标系。
- 分析范围：日志起点后 {cfg.analysis_start_s:g}–{cfg.analysis_end_s:g} s；由使用者配置为悬停候选范围，未自动分类工况。
- 原始样本数：{len(raw.time)}；典型包内采样间隔：{raw.nominal_dt * 1e6:g} μs。
- 候选完整周期：{len(rows)}；最终合格周期：{len(models)}；共同谐波阶数：{cfg.harmonics}。
- 最终周期频率均值：{fused.frequency_mean_hz:.5f} Hz；周期频率范围：{fused.frequency_min_hz:.5f}–{fused.frequency_max_hz:.5f} Hz。
  这里周期频率按相位边界间隔计算，包含相位校正的影响；不是文件名的设定频率。

## 留出验证

验证分界：{split_s:.6f} s。验证模型只由分界前结束的合格周期融合。
验证区间独立进行 FFT 和互相关相位跟踪，使用该冻结模型生成历史预测，全程不拟合临时 GPR。
最终模型另由全分析区间时序学习得到的合格周期融合；跨分界周期满足质量要求时也参与最终融合。

- 留出周期：{validation.metrics['cycle_count']}。
- 去均值信号 RMS：{validation.metrics['centered_rms_before_rad_s']:.6f} → {validation.metrics['centered_rms_after_rad_s']:.6f} rad/s。
- 共同基频/谐波投影 RMS：{validation.metrics['harmonic_rms_before_rad_s']:.6f} → {validation.metrics['harmonic_rms_after_rad_s']:.6f} rad/s。
- 谐波投影能量下降：{validation.metrics['harmonic_power_reduction_db']:.3f} dB；负值表示变差。
- 最大周期均值偏移：{validation.metrics['max_abs_cycle_mean_shift_rad_s']:.6f} rad/s。

FFT 和相位跟踪使用 FIFO 实测及短缺口局部补点；完整度只看原始数据，周期去均值用于离线评价。
这不是完整 PX4 实时回放。当前留出周期仅 {validation.metrics['cycle_count']} 个，属于本日志的开发验证，尚无跨日志验证。
谐波指标来自共同相位基上的投影。
这里只验证周期波形及补偿效果，没有证明 PX4 姿态估计改善。

## 数据与模型约定

- 原始 FIFO 时间按包末时间、有效样本数和 dt 恢复；没有将一个 FIFO 包当成单个样本。
- 保留的实测值不替换；短缺口局部线性插值；长缺口切段；边界和短片段排除位置见 processing_log.csv。
- 完整度仅使用原始真实样本，实测及局部补点用于 FFT、相位跟踪和逐周期拟合。
- score=coverage^p * exp(-lambda * max_missing_fraction)，再归一化为周期融合权重。
- 原始 sample 索引为 FIFO 解包后、删除和重排之前的样本序号，不是字节偏移。
- FFT 采样间隔取窗口实际时间跨度/(点数-1)，按该平均间隔近似采样时间；去均值后使用 Hann 窗。
- FFT 补零细化频率网格，不增加时间观测，也不提高实际窗口的物理分辨率。
- 临时 GPR 使用最近 {cfg.temporary_cycles} 个完整周期，每周期独立去均值，周期结束后更新；历史相位标签不重置。
- 先等待有效 FFT 和临时模型，再积累足够实测/预测历史，启动整数样本位移互相关及相位校正。
- 历史预测按生成时的模型和相位保存；相位积分使用相邻时间戳之差，长缺口后用已有模型重新对齐。
- 相位校正先乘增益，再按固定上限与单步推进量比例限幅；单位圆聚类使用 1-cos(相位差) 和圆周均值。
- kernel=2 F(phi_a)^T F(phi_b)，在等价权重空间求 GPR 后验均值；每周期独立拟合。
- 完整度评分不使用拟合残差。核和阶数规则共同，簇内方差用作观测噪声。
- final model 使用全部合格周期的共同系数加权平均；周期均值不会输出为在线扣除项。
- 离散度仅为加权周期间波形差异，不加入 GP 后验方差，不解释成 95% 置信区间。
- float32 波形导出误差：{export_error:.9g} rad/s。

## 排除原因

{reasons}

## 文件使用

- `model/model.json`：完整模型定义；`model/cycle_models.npz`：全部周期系数、评分、权重及离散矩阵。
- `px4/periodic_gpr_model.hpp`：替换后重新编译、刷写；接入约定见同目录 integration_notes.md。
- `config_used.json`：本次全部参数快照；`metrics.json`：独立验证及最终拟合指标，二者分开记录。
- `cycle_summary.csv` 记录全量时序学习周期；time_partition 仅表示时间归属，未拟合周期的误差单元格为空。
- `validation_cycle_summary.csv` 单独记录冻结模型验证的周期筛选；compensation.png 使用其中的合格周期。
- Python 错误会直接抛出，不自动跳过数值失败、不自动改参数、不以其他算法回退。
"""
    (output / "summary.md").write_text(text, encoding="utf-8")
    figure_dir = output / "figures"; figure_dir.mkdir()
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    selected = (data.raw_time >= cfg.analysis_start_s) & (data.raw_time <= cfg.analysis_end_s)
    axes[0].plot(data.raw_time[selected], data.raw_channel[selected], lw=.4)
    axes[0].set_ylabel(f"原始 ω{axis} / (rad/s)")
    tt = data.raw_time[selected]
    axes[1].semilogy(tt[1:], np.diff(tt) * 1000, ".", ms=2)
    axes[1].axhline(cfg.short_gap_max_s * 1000, color="red", ls="--", label="短缺口上限")
    axes[1].set_ylabel("真实样本时间间隔 / ms"); axes[1].set_xlabel("距日志起点 / s"); axes[1].legend()
    fig.suptitle("原始数据和缺口；插值点不计入完整度评分")
    for axis in axes: axis.grid(alpha=.2)
    fig.savefig(figure_dir / "data_quality.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), layout="constrained", sharex=True)
    for first, last in phase.segments:
        valid = phase.valid[first:last]
        time = phase.time[first:last]
        axes[0].plot(time, phase.frequency[first:last], lw=.8)
        axes[1].plot(time, np.mod(phase.phase[first:last], 2 * np.pi), ".", ms=.8)
        axes[2].plot(time, phase.correlation[first:last], lw=.7)
        axes[2].plot(time[~valid], phase.correlation[first:last][~valid], ".", ms=2, color="red")
    axes[0].set_ylabel("跟踪频率 / Hz"); axes[1].set_ylabel("相位 / rad")
    axes[2].set_ylabel("互相关相关度"); axes[2].set_xlabel("距日志起点 / s")
    axes[2].axhline(cfg.phase_min_correlation, ls="--", color="gray")
    for axis in axes: axis.axvline(split_s, color="purple", ls="--"); axis.grid(alpha=.2)
    fig.suptitle("全量训练的 FFT / 临时 GPR 相位跟踪；红点为未锁定/初始化区间，紫线为验证分界")
    fig.savefig(figure_dir / "frequency_phase.png", dpi=160); plt.close(fig)

    grid = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    for model in models:
        ax.plot(grid, predict(model.coefficients, grid), color="#1565c0", alpha=.10, lw=.6)
    ax.plot(grid, predict(fused.coefficients, grid), color="black", lw=2, label="完整度加权平均模型")
    ax.set(xlabel="共同相位 / rad", ylabel=f"周期 ω{axis} / (rad/s)", title=f"全部 {len(models)} 个合格周期的独立模型")
    ax.legend(); ax.grid(alpha=.2); fig.savefig(figure_dir / "cycle_models.png", dpi=160); plt.close(fig)

    basis = fourier_basis(grid, cfg.harmonics)
    mean = predict(fused.coefficients, grid)
    deviation = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", basis, fused.coefficient_scatter, basis), 0))
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.plot(grid, mean, color="#1565c0", label="最终周期模型")
    ax.fill_between(grid, mean - deviation, mean + deviation, alpha=.25, label="±1 个周期间标准差（不是置信区间）")
    ax.set(xlabel="共同相位 / rad", ylabel=f"周期 ω{axis} / (rad/s)", title="最终模型与周期间波形离散度")
    ax.legend(); ax.grid(alpha=.2); fig.savefig(figure_dir / "fused_model.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    for cycle, estimate, residual in zip(validation.cycles, validation.predicted, validation.corrected):
        axes[0].plot(cycle.time, cycle.centered_channel, color="#607d8b", lw=.6)
        axes[0].plot(cycle.time, estimate, color="#1565c0", lw=.7)
        axes[1].plot(cycle.time, residual, color="#b55312", lw=.6)
    axes[0].set_ylabel("去均值测量/预测 / (rad/s)"); axes[1].set_ylabel("补偿残差 / (rad/s)")
    axes[1].set_xlabel("距日志起点 / s")
    for axis in axes: axis.grid(alpha=.2)
    fig.suptitle("留出验证：灰色为测量、蓝色为训练模型预测；周期间缺口不连接")
    fig.savefig(figure_dir / "compensation.png", dpi=160); plt.close(fig)
