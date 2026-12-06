// 自动生成：更换本文件后须重新编译并刷写 PX4 固件。
#pragma once
#include <cmath>
#include <cstdint>

namespace offline_gpr {
static constexpr std::uint32_t kSchemaVersion = 3;
static constexpr char kModelId[] = "29a4ab81a7e6eb01";
static constexpr std::uint16_t kHarmonics = 3;
static constexpr float kSinCoefficients[kHarmonics] = {6.961237788e-01f, -6.434573233e-02f, -1.429957524e-02f};
static constexpr float kCosCoefficients[kHarmonics] = {-4.832712710e-01f, 5.502629280e-02f, -1.974407770e-02f};
static constexpr float kTrainingFrequencyHz = 1.064467049e+01f;
static constexpr float kRuntimeFrequencyMinHz = 1.007917118e+01f;
static constexpr float kRuntimeFrequencyMaxHz = 1.118892288e+01f;
static constexpr float kSpectrumWindowS = 1.279999971e+00f;
static constexpr float kSpectrumUpdateS = 1.599999964e-01f;
static constexpr float kFrequencyStepHz = 1.999999955e-02f;
static constexpr float kFrequencySearchMinHz = 8.000000000e+00f;
static constexpr float kFrequencySearchMaxHz = 1.900000000e+01f;
static constexpr float kFrequencyFilterTauS = 5.000000000e-01f;
static constexpr float kCorrelationCycles = 1.000000000e+00f;
static constexpr float kPhaseCorrectionGain = 1.500000060e-01f;
static constexpr float kPhaseCorrectionMaxRad = 7.999999821e-02f;
static constexpr float kPhaseStepCorrectionFraction = 4.000000060e-01f;
static constexpr float kPhaseMinCorrelation = 7.500000000e-01f;
static constexpr float kPhaseMaxAlignmentErrorRad = 5.500000119e-01f;
static constexpr float kPhaseSettleCycles = 1.000000000e+00f;
static constexpr float kCorrelationUpdateS = 2.500000037e-02f;
static constexpr float kFrequencyMinRawCoverage = 8.500000238e-01f;
static constexpr float kFrequencyMinPeakRatio = 4.000000000e+00f;

// 输入：共同相位 [0,2π)；输出：互相关参考或应从 wy 扣除的周期分量 rad/s，不含周期均值。
inline float predict_oscillation(float phase)
{
    float value = 0.0f;
    for (std::uint16_t h = 0; h < kHarmonics; ++h) {
        const float angle = static_cast<float>(h + 1) * phase;
        value += kSinCoefficients[h] * std::sin(angle) + kCosCoefficients[h] * std::cos(angle);
    }
    return value;
}
} // namespace offline_gpr
