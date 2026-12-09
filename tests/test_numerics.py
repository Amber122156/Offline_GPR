"""有意义的数学和完整流程检查；使用标准库 unittest，不引入测试框架依赖。"""
import sys
from pathlib import Path
from dataclasses import replace
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG, Config, build_config
from data_types import RawGyroData, CycleModel, CycleData
from ulog_reader import decode_fifo
from preprocessing import preprocess, raw_completeness
from periodic_gpr import fourier_basis, fit_periodic, predict, cluster_observations, fit_cycles
from phase_estimation import track_phase, estimate_frequency, analysis_segments, match_phase
from cycle_processing import extract_cycles
from model_fusion import fuse_models
from validation import validate_model
from model_export import export_model
from reporting import write_reports


class NumericalTests(unittest.TestCase):
    """验证数值定义和真实数据处理边界。"""

    def test_channel_configuration_and_fifo_selection(self):
        profiles = {"wx": {"frequency_min_hz": 9.0}, "wy": {"frequency_min_hz": 10.0}}
        self.assertEqual(build_config("wx", profiles).frequency_min_hz, 9.0)
        self.assertEqual(build_config("wy", profiles).frequency_min_hz, 10.0)
        self.assertEqual(build_config("wz", profiles).frequency_min_hz, Config().frequency_min_hz)
        self.assertEqual(build_config("wx", profiles).harmonics, Config().harmonics)
        with self.assertRaises(ValueError):
            build_config("invalid")
        with self.assertRaises(ValueError):
            build_config("wx", {"wx": {"frequency_min_hzz": 9.0}})
        with self.assertRaises(ValueError):
            build_config("wx", {"wx": {"training_channel": "wy"}})
        for channel, axis, value in (("wx", "x", 1), ("wy", "y", 2), ("wz", "z", 3)):
            with self.subTest(channel=channel):
                # Only the selected axis is present: other axes must not be required.
                fifo = dict(timestamp_sample=np.array([1001000]), samples=np.array([2]),
                            dt=np.array([500.]), scale=np.array([.01]), device_id=np.array([123]))
                for i in range(32):
                    fifo[f"{axis}[{i}]"] = np.array([value + i])
                raw = decode_fifo(Path('synthetic.ulg'), SimpleNamespace(start_timestamp=1000000),
                                  fifo, channel)
                np.testing.assert_allclose(raw.channel, np.array([value, value + 1]) * .01)
                np.testing.assert_allclose(raw.time, [.0005, .001])

    def test_fft_uses_fifo_timing_and_local_repairs(self):
        """输入：采样抖动、短缺样和高频干扰；输出：局部补点后的 FIFO FFT 正确识别低频的断言。"""
        rng = np.random.default_rng(22)
        time = np.arange(0, 1.4, .0005) + rng.uniform(-.00005, .00005, 2800)
        keep = rng.uniform(size=len(time)) > .04
        time = time[keep]
        values = np.sin(2 * np.pi * 15.6 * time) + 3 * np.sin(2 * np.pi * 182 * time)
        raw = RawGyroData(time, values, np.flatnonzero(keep), .0005, 0, 1, 'synthetic')
        data = preprocess(raw, CONFIG)
        frequency, ratio, interior = estimate_frequency(data.time, data.channel, CONFIG)
        self.assertAlmostEqual(frequency, 15.6, delta=.03)
        self.assertGreater(ratio, CONFIG.frequency_min_peak_ratio)
        self.assertTrue(interior)
        indices = np.searchsorted(data.time, time)
        np.testing.assert_array_equal(data.channel[indices], values)

    def test_cross_correlation_correction_sign(self):
        """输入：预测超前实测的完整周期；输出：互相关相位修正方向正确且显著减小波形误差。"""
        time = np.arange(0, .1, .0005)
        phase = 2 * np.pi * 10 * time
        measured = np.sin(phase) + .2 * np.sin(2 * phase)
        predicted = np.sin(phase + .3) + .2 * np.sin(2 * (phase + .3))
        error, similarity = match_phase(time, measured, predicted, 10.)
        corrected = np.sin(phase + .3 + error) + .2 * np.sin(2 * (phase + .3 + error))
        self.assertLess(error, 0.)
        self.assertGreater(similarity, .95)
        self.assertLess(np.mean((corrected - measured) ** 2), .1 * np.mean((predicted - measured) ** 2))

    def test_circular_clusters_start_on_observed_phases(self):
        """输入：分布成多组的 45 个相位观测；输出：14 个簇有观测且周期模型可解的断言。"""
        phase = np.arange(45) * 2 * np.pi / 11.0928
        values = np.sin(phase)
        centers, means, variance = cluster_observations(phase, values, CONFIG)
        self.assertEqual(len(centers), CONFIG.cluster_centers)
        self.assertTrue(np.all(np.isfinite(means)))
        self.assertTrue(np.all(variance > 0))
        self.assertTrue(np.all(np.isfinite(fit_periodic(phase, values, CONFIG))))

    def test_weight_space_equals_gp_kernel(self):
        """输入：不均匀相位及已知周期数据；输出：权重空间预测与完整核矩阵后验均值一致的断言。"""
        rng = np.random.default_rng(2)
        phase = np.sort(rng.uniform(0, 2 * np.pi, 240))
        values = np.sin(phase) + .2 * np.cos(2 * phase) + rng.normal(0, .02, len(phase))
        cfg = replace(CONFIG, harmonics=3)
        centers, means, noise = cluster_observations(phase, values, cfg)
        design = fourier_basis(centers, cfg.harmonics)
        query = np.linspace(0, 2 * np.pi, 101)
        kernel = 2 * design @ design.T
        cross = 2 * fourier_basis(query, cfg.harmonics) @ design.T
        expected = cross @ np.linalg.solve(kernel + np.diag(noise), means)
        actual = predict(fit_periodic(phase, values, cfg), query)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
        self.assertLess(abs(predict(fit_periodic(phase, values, cfg), np.arange(2048) * 2 * np.pi / 2048).mean()), 1e-12)

    def test_fifo_only_valid_samples_and_end_timestamp(self):
        """输入：两包有效样本数不同的 FIFO；输出：恢复时间、scale 和未使用槽位均符合约定的断言。"""
        fifo = dict(timestamp_sample=np.array([1001500, 1002500]), samples=np.array([3, 2]),
                    dt=np.array([500., 500.]), scale=np.array([.01, .02]), device_id=np.array([123, 123]))
        for i in range(32):
            fifo[f'y[{i}]'] = np.array([i + 1, i + 4])
        raw = decode_fifo(Path('synthetic.ulg'), SimpleNamespace(start_timestamp=1000000), fifo)
        np.testing.assert_allclose(raw.time, [.0005, .001, .0015, .002, .0025])
        np.testing.assert_allclose(raw.channel, [.01, .02, .03, .08, .10])

    def test_repairs_do_not_change_real_values_or_score(self):
        """输入：乱序、重复及一个短缺口；输出：实测值保留、插值记录存在、评分只看原始数据的断言。"""
        t = np.array([.004, .0, .001, .001, .005, .006])
        y = np.array([4., 0., 1., 1., 5., 6.])
        raw = RawGyroData(t, y, np.arange(len(t)), .001, 0, 1, 'synthetic')
        data = preprocess(raw, CONFIG)
        np.testing.assert_array_equal(data.raw_time, [0., .001, .004, .005, .006])
        index = np.searchsorted(data.time, data.raw_time)
        np.testing.assert_array_equal(data.channel[index], data.raw_channel)
        np.testing.assert_allclose(data.channel, [0, 1, 2, 3, 4, 5, 6])
        n, coverage, missing = raw_completeness(data.raw_time, 0, .007, .001, CONFIG.gap_detect_dt_factor)
        self.assertEqual(n, 5); self.assertAlmostEqual(coverage, 5 / 7); self.assertAlmostEqual(missing, 2 / 7)
        self.assertIn('linear_interpolation', [r['action'] for r in data.records])

    def test_weighted_scatter_is_between_cycle_variation(self):
        """输入：两个已知系数和评分的周期模型；输出：权重、系数均值、离散矩阵符合定义的断言。"""
        x = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        a = CycleData(1, 0, .1, x, x, np.sin(x), 0., 100, 100, 1., 0., .25, 10.)
        b = replace(a, cycle_id=2, score=.75)
        m1 = CycleModel(a, np.array([1., .2]), 0.)
        m2 = CycleModel(b, np.array([.8, .1]), 0.)
        model = fuse_models([m1, m2])
        np.testing.assert_allclose(model.coefficients, [.85, .125])
        expected = .25 * np.outer(m1.coefficients - model.coefficients, m1.coefficients - model.coefficients)
        expected += .75 * np.outer(m2.coefficients - model.coefficients, m2.coefficients - model.coefficients)
        np.testing.assert_allclose(model.coefficient_scatter, expected)
        f = fourier_basis(x, 1)
        variance = np.einsum('ij,jk,ik->i', f, model.coefficient_scatter, f)
        target = .25 * (predict(m1.coefficients, x) - predict(model.coefficients, x)) ** 2
        target += .75 * (predict(m2.coefficients, x) - predict(model.coefficients, x)) ** 2
        np.testing.assert_allclose(variance, target, atol=1e-15)

    def test_phase_restart_validation_and_export(self):
        """输入：有短缺口和长断点的悬停信号；输出：时序学习、冻结验证、相位重启和导出一致性。"""
        rng = np.random.default_rng(4)
        t = np.arange(0, 12., .001)
        angle = 2 * np.pi * 10.6 * t + .7
        y = .03 + np.sin(angle) + .12 * np.sin(2 * angle) + rng.normal(0, .01, len(t))
        keep = ~(((t >= 4.05) & (t < 4.053)) | ((t >= 6.2) & (t < 6.4)))
        raw = RawGyroData(t[keep], y[keep], np.flatnonzero(keep), .001, 0, 1, 'synthetic')
        cfg = replace(CONFIG, analysis_start_s=0., analysis_end_s=12., validation_fraction=.25,
                      phase_min_correlation=.9)
        data = preprocess(raw, cfg)
        for time, channel in analysis_segments(data, cfg, 0., 12.):
            indices = np.searchsorted(data.time, time)
            np.testing.assert_array_equal(time, data.time[indices])
            np.testing.assert_array_equal(channel, data.channel[indices])
        phase = track_phase(data, cfg, 0., 12., adaptive=True)
        self.assertGreater(phase.time[phase.valid][0], cfg.spectrum_window_s + 1 / 10.6)
        for first, last in phase.segments:
            self.assertTrue(np.all(np.diff(phase.phase[first:last]) > 0))
        cycles, rows = extract_cycles(data, phase, cfg)
        self.assertTrue(any(c.start_s > 6.4 for c in cycles))
        self.assertFalse(any(c.start_s < 6.2 and c.end_s > 6.4 for c in cycles))
        self.assertTrue(any(c.training_count > c.raw_count and c.score < 1 for c in cycles))
        models = fit_cycles(cycles, cfg)
        training = [m for m in models if m.cycle.end_s <= 9.]
        training_model = fuse_models(training)
        original_coefficients = training_model.coefficients.copy()
        with patch('phase_estimation.fit_temporary', side_effect=AssertionError('冻结验证不得拟合 GPR')):
            validation_phase = track_phase(data, cfg, 9., 12., adaptive=False,
                                           coefficients=training_model.coefficients)
        np.testing.assert_array_equal(original_coefficients, training_model.coefficients)
        held_out, validation_rows = extract_cycles(data, validation_phase, cfg)
        result = validate_model(training_model, held_out)
        self.assertGreater(result.metrics['harmonic_power_reduction_db'], 15.)
        fused = fuse_models(models)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            out = Path(folder)
            model_id, error = export_model(out, raw, fused, models, cfg, 'synthetic_source_hash')
            document = json.loads((out / 'model/model.json').read_text(encoding='utf8'))
            header = (out / 'px4/periodic_gpr_model.hpp').read_text(encoding='utf8')
            self.assertEqual(document['model_id'], model_id)
            self.assertIn(model_id, header)
            self.assertLess(error, cfg.export_max_abs_error_rad_s)
            self.assertFalse(document['runtime']['subtract_cycle_mean'])
            self.assertEqual(document['phase']['frequency_estimator'], 'hann_windowed_fft')
            self.assertEqual(document['schema_version'], 3)
            np.testing.assert_allclose(document['coefficients'], fused.coefficients)
        for channel, axis in (("wx", "x"), ("wy", "y"), ("wz", "z")):
            with self.subTest(channel=channel), tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
                out = Path(folder)
                export_model(out, raw, fused, models, replace(cfg, training_channel=channel), 'hash')
                document = json.loads((out / 'model/model.json').read_text(encoding='utf8'))
                self.assertEqual(document['training_channel'], channel)
                self.assertEqual(document['signal']['axis'], axis)
                self.assertEqual(document['signal']['scaling'], f'fifo.{axis}[j] * fifo.scale')
                self.assertIn(f'kTrainingChannel[] = "{channel}"',
                              (out / 'px4/periodic_gpr_model.hpp').read_text(encoding='utf8'))
                if channel == "wz":
                    write_reports(out, raw, data, phase, rows, models, fused, result,
                                  validation_rows, validate_model(fused, cycles), 9.,
                                  replace(cfg, training_channel=channel), document['model_id'], error)
                    self.assertIn('wz', (out / 'summary.md').read_text(encoding='utf8'))
                    self.assertEqual(json.loads((out / 'metrics.json').read_text(encoding='utf8'))['training_channel'], 'wz')
                    self.assertEqual(len(list((out / 'figures').glob('*.png'))), 5)
                    with np.load(out / 'model/cycle_models.npz') as archive:
                        self.assertEqual(archive['training_channel'].item(), 'wz')
                        self.assertIn('cycle_means_rad_s', archive)

    def test_temporary_learning_does_not_use_future_waveforms(self):
        """输入：前半段相同、后半段形状不同的日志；输出：过去相位不受未来变化影响的断言。"""
        time = np.arange(0, 7., .002)
        phase = 2 * np.pi * 10.6 * time
        first = np.sin(phase) + .2 * np.sin(2 * phase)
        second = first.copy()
        second[time >= 4.] += .5 * np.cos(2 * phase[time >= 4.])
        cfg = replace(CONFIG, analysis_start_s=0., analysis_end_s=7.)
        data = []
        results = []
        for values in (first, second):
            raw = RawGyroData(time, values, np.arange(len(time)), .002, 0, 1, 'synthetic')
            data.append(preprocess(raw, cfg))
            results.append(track_phase(data[-1], cfg, 0., 7., adaptive=True))
        before = results[0].time < 4.
        np.testing.assert_array_equal(results[0].phase[before], results[1].phase[before])
        np.testing.assert_array_equal(results[0].valid[before], results[1].valid[before])


if __name__ == '__main__':
    unittest.main()
