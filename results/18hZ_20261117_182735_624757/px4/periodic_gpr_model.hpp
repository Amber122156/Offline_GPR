// 自动生成：更换本文件后须重新编译并刷写 PX4 固件。
#pragma once
#include <cmath>
#include <cstdint>

namespace offline_gpr {
static constexpr std::uint32_t kSchemaVersion = 3;
static constexpr char kModelId[] = "cf55fbd29ba953fc";
static constexpr std::uint16_t kHarmonics = 3;
static constexpr float kSinCoefficients[kHarmonics] = {-3.431966901e-01f, -1.183705684e-02f, 2.038368210e-02f};
static constexpr float kCosCoefficients[kHarmonics] = {-6.028650403e-01f, -8.878512308e-03f, 7.184309885e-03f};
static constexpr float kTrainingFrequencyHz = 1.593050480e+01f;
static constexpr float kRuntimeFrequencyMinHz = 1.500971985e+01f;
static constexpr float kRuntimeFrequencyMaxHz = 1.740276909e+01f;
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
