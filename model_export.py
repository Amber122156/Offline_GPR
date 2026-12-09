"""从同一个最终模型对象生成 JSON、周期数值归档及 PX4 C++ 头文件。"""
import hashlib
import json
from dataclasses import asdict
import numpy as np
from periodic_gpr import predict
from config import CHANNEL_AXES


def export_model(output, raw, model, cycle_models, cfg, source_hash):
    """导出结果。输入：输出目录、来源、最终/周期模型、配置、源文件哈希；输出：模型编号和单精度误差。

    头文件只提供模型和相位默认参数，不修改 PX4 模块。先检验 float32 的波形计算误差，
    再生成可编译的科学计数法浮点常量。周期离散度保留在 JSON，不增加飞控在线计算。
    """
    axis = CHANNEL_AXES[cfg.training_channel]
    model_dir = output / "model"
    px4_dir = output / "px4"
    model_dir.mkdir(); px4_dir.mkdir()
    phase_grid = np.linspace(0, 2 * np.pi, cfg.export_check_points, endpoint=False)
    float_coeff = model.coefficients.astype(np.float32)
    float_phase = phase_grid.astype(np.float32)
    # 用头文件实际采用的 float32 Clenshaw 顺序校验导出误差，以原始双精度傅里叶和作对照。
    sine, cosine = np.sin(float_phase), np.cos(float_phase)
    twice_cosine = np.float32(2) * cosine
    u1 = u2 = v1 = v2 = np.float32(0)
    for harmonic in range(cfg.harmonics - 1, -1, -1):
        u1, u2 = float_coeff[2 * harmonic + 1] + twice_cosine * u1 - u2, u1
        v1, v2 = float_coeff[2 * harmonic] + twice_cosine * v1 - v2, v1
    approximation = sine * v1 + cosine * u1 - u2
    export_error = float(np.max(np.abs(approximation - predict(model.coefficients, phase_grid))))
    if export_error > cfg.export_max_abs_error_rad_s:
        raise ValueError(f"单精度导出误差 {export_error:.9g} rad/s 超过配置阈值；未生成 PX4 头文件。")
    scientific_config = asdict(cfg)
    scientific_config.pop("output_root")
    identity = json.dumps(dict(source_sha256=source_hash, config=scientific_config,
                               coefficients=model.coefficients.tolist()), sort_keys=True)
    model_id = hashlib.sha256(identity.encode()).hexdigest()[:16]
    runtime_min = max(cfg.frequency_min_hz, model.frequency_min_hz - cfg.runtime_frequency_margin_hz)
    runtime_max = min(cfg.frequency_max_hz, model.frequency_max_hz + cfg.runtime_frequency_margin_hz)
    document = dict(
        schema_version=3, model_id=model_id, training_channel=cfg.training_channel,
        source=dict(path=raw.source_path, sha256=source_hash, fifo_instance=cfg.fifo_instance),
        signal=dict(topic="sensor_gyro_fifo", axis=axis, frame="FRD_board", unit="rad/s",
                    scaling=f"fifo.{axis}[j] * fifo.scale", input_stage="FIFO before vehicle_angular_velocity filtering/calibration"),
        basis=dict(type="finite_fourier", harmonics=cfg.harmonics,
                   coefficient_order="A1,B1,A2,B2,...,AH,BH", constant_term=False),
        phase=dict(unit="rad", range="[0,2*pi)", direction="increasing_with_time",
                   frequency_estimator="hann_windowed_fft",
                   observation_source="FIFO measurements plus local interpolation in short gaps",
                   fft_sampling_interval="(last_timestamp-first_timestamp)/(sample_count-1)",
                   fft_grid="power-of-two zero padding to frequency_step_hz; not physical resolution",
                   correction="integer-lag cross-correlation of measured and historical predicted waveforms",
                   zero="arbitrary initial phase; temporary GPR preserves phase labels and aligns later segments",
                   runtime_reference="exported final model; no GPR fitting during deployment"),
        training=dict(cycle_count=len(cycle_models), mean_removal="each repaired training cycle independently",
                      score_source="original real samples, never interpolated samples",
                      fusion="normalized completeness-score weighted Fourier coefficients",
                      temporary_gpr_cycles=cfg.temporary_cycles,
                      frequency_mean_hz=model.frequency_mean_hz,
                      frequency_min_hz=model.frequency_min_hz, frequency_max_hz=model.frequency_max_hz),
        coefficients=model.coefficients.tolist(),
        uncertainty=dict(meaning="weighted_between_cycle_waveform_scatter_not_GP_posterior_variance",
                         coefficient_scatter=model.coefficient_scatter.tolist(),
                         phase_variance_formula="F(phi).T @ coefficient_scatter @ F(phi)",
                         confidence_level="no probability coverage level is assumed"),
        runtime=dict(candidate_frequency_min_hz=runtime_min, candidate_frequency_max_hz=runtime_max,
                     frequency_range_note="configuration proposal; only the observed narrow training band was evaluated",
                     tracking_defaults={name: value for name, value in scientific_config.items()
                                        if name.startswith(("phase_", "spectrum_", "frequency_", "correlation_"))},
                     subtract_cycle_mean=False, export_float32_max_abs_error_rad_s=export_error))
    (model_dir / "model.json").write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(model_dir / "cycle_models.npz",
                        training_channel=np.array(cfg.training_channel),
                        cycle_ids=np.array([m.cycle.cycle_id for m in cycle_models]),
                        cycle_start_s=np.array([m.cycle.start_s for m in cycle_models]),
                        cycle_end_s=np.array([m.cycle.end_s for m in cycle_models]),
                        coefficients=np.array([m.coefficients for m in cycle_models]),
                        scores=np.array([m.cycle.score for m in cycle_models]), weights=model.weights,
                        cycle_means_rad_s=np.array([m.cycle.mean_channel for m in cycle_models]),
                        fused_coefficients=model.coefficients, coefficient_scatter=model.coefficient_scatter)
    lines = ["// 自动生成：更换本文件后须重新编译并刷写 PX4 固件。", "#pragma once",
             "#include <math.h>", "#include <cstdint>", "", "namespace offline_gpr {",
             "static constexpr std::uint32_t kSchemaVersion = 3;",
             f'static constexpr char kTrainingChannel[] = "{cfg.training_channel}";',
             f'static constexpr char kModelId[] = "{model_id}";',
             f"static constexpr std::uint16_t kHarmonics = {cfg.harmonics};"]
    for name, values in (("kSinCoefficients", model.coefficients[0::2]),
                          ("kCosCoefficients", model.coefficients[1::2])):
        literals = ", ".join(f"{float(v):.9e}f" for v in np.asarray(values, dtype=np.float32))
        lines.append(f"static constexpr float {name}[kHarmonics] = {{{literals}}};")
    constants = dict(kTrainingFrequencyHz=model.frequency_mean_hz, kRuntimeFrequencyMinHz=runtime_min,
                     kRuntimeFrequencyMaxHz=runtime_max, kSpectrumWindowS=cfg.spectrum_window_s,
                     kSpectrumUpdateS=cfg.spectrum_update_s, kFrequencyStepHz=cfg.frequency_step_hz,
                     kFrequencySearchMinHz=cfg.frequency_min_hz, kFrequencySearchMaxHz=cfg.frequency_max_hz,
                     kFrequencyFilterTauS=cfg.frequency_filter_tau_s,
                     kCorrelationCycles=cfg.correlation_cycles, kPhaseCorrectionGain=cfg.phase_correction_gain,
                     kPhaseCorrectionMaxRad=cfg.phase_correction_max_rad,
                     kPhaseStepCorrectionFraction=cfg.phase_step_correction_fraction,
                     kPhaseMinCorrelation=cfg.phase_min_correlation,
                     kPhaseMaxAlignmentErrorRad=cfg.phase_max_alignment_error_rad,
                     kPhaseSettleCycles=cfg.phase_settle_cycles,
                     kCorrelationUpdateS=cfg.correlation_update_s,
                     kFrequencyMinRawCoverage=cfg.frequency_min_raw_coverage,
                     kFrequencyMinPeakRatio=cfg.frequency_min_peak_ratio)
    for name, value in constants.items():
        lines.append(f"static constexpr float {name} = {float(np.float32(value)):.9e}f;")
    lines += ["", f"// 输入：相位 [0,2π)；输出：互相关参考或应从 {cfg.training_channel} 扣除的周期分量 rad/s，不含周期均值。",
              "inline float predict_oscillation(float phase)",
              "{", "    // Clenshaw 递推与有限傅里叶和等价；每个样本只计算一次 sin 和 cos。",
              "    const float s = sinf(phase);", "    const float c = cosf(phase);",
              "    float u1 = 0.0f, u2 = 0.0f, v1 = 0.0f, v2 = 0.0f;",
              "    for (std::uint16_t h = kHarmonics; h > 0; --h) {",
              "        const float u = kCosCoefficients[h - 1] + 2.0f * c * u1 - u2;",
              "        const float v = kSinCoefficients[h - 1] + 2.0f * c * v1 - v2;",
              "        u2 = u1;", "        u1 = u;", "        v2 = v1;", "        v1 = v;",
              "    }", "    return s * v1 + c * u1 - u2;", "}",
              "} // namespace offline_gpr", ""]
    (px4_dir / "periodic_gpr_model.hpp").write_text("\n".join(lines), encoding="utf-8")
    notes = f"""# PX4 接入约定

模型编号：`{model_id}`，阶数：{cfg.harmonics}。

1. 将 `periodic_gpr_model.hpp` 包含到自定义补偿模块中；更新文件后重新编译、刷写。
2. 在线输入必须与训练输入一致：`sensor_gyro_fifo.{axis}[j] * scale`，FRD 板坐标系，rad/s。
   FIFO 时间为包末采样时间，按 `timestamp_sample-(samples-1-j)*dt` 恢复。
   本工具没有施加额外校准、板到机体旋转或低通滤波。若接入另一级信号，需先核对传递关系。
3. 离线 FFT 使用 FIFO 实测及短缺口局部补点，按 `kFrequencyStepHz` 补零。
   v1.14.3 在线模块保留真实采样，连续性中断后重新积累窗口。两端均按窗口实际跨度和点数计算平均间隔，去均值后加 Hann 窗。
   在线使用有界长度 FFT 与三点主峰插值，窗口时长、搜索频带和模型适用频带来自本头文件。
   先积累有效 FFT 窗口，利用冻结模型匹配初始相位；再积累一周期实测/预测历史，启动互相关校正。
   保存 `predict_oscillation(phi)` 在各时刻生成的历史预测，搜索整数样本位移并换算为相位误差。
   积分使用实际相邻时间差；校正先乘增益，再按固定上限及单步推进量比例限幅。
   窗口、更新间隔以秒定义，默认参数在头文件中。长缺口后重新初始化并匹配同一个导出模型。
   PX4 只调用最终模型，不执行临时 GPR 拟合。
   该头文件不是完整的相位跟踪或 PX4 模块实现。
4. 锁定且处于允许工况时：`{cfg.training_channel}_corrected = {cfg.training_channel}_measured - offline_gpr::predict_oscillation(phi)`。
   不额外减去训练周期均值；其他通道不做此补偿。实际送入 EKF 的位置由 PX4 模块决定。
5. 相位更新要保证正向推进；未锁定或超出允许频率时，按模块约定停用补偿。
6. `kRuntimeFrequencyMinHz/MaxHz` 是配置生成的候选范围，训练覆盖情况见该次训练报告。
7. `model.json` 的离散矩阵仅描述周期之间波形差异，不是置信概率或飞行效果保证。

单精度波形检查最大绝对误差：{export_error:.9g} rad/s。
本工具只生成离线模型及头文件，不包含 PX4 完整固件编译或飞行验证。
"""
    (px4_dir / "integration_notes.md").write_text(notes, encoding="utf-8")
    return model_id, export_error
