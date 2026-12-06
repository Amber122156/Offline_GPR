// 自动生成：更换本文件后须重新编译并刷写 PX4 固件。
#pragma once
#include <cmath>
#include <cstdint>

namespace offline_gpr {
static constexpr std::uint32_t kSchemaVersion = 2;
static constexpr char kModelId[] = "cd8e5620c255bf08";
static constexpr std::uint16_t kHarmonics = 3;
static constexpr float kSinCoefficients[kHarmonics] = {-7.618467808e-01f, -4.072522372e-02f, -1.520175021e-03f};
static constexpr float kCosCoefficients[kHarmonics] = {-3.830472827e-01f, 2.815810218e-02f, -3.110276349e-02f};
static constexpr float kReferenceSinCoefficients[kHarmonics] = {-7.897426486e-01f, -6.662386656e-02f, 2.223878866e-03f};
static constexpr float kReferenceCosCoefficients[kHarmonics] = {-4.113233685e-01f, 2.913667413e-04f, -7.899034768e-03f};
static constexpr float kTrainingFrequencyHz = 1.594012547e+01f;
static constexpr float kRuntimeFrequencyMinHz = 1.498558426e+01f;
static constexpr float kRuntimeFrequencyMaxHz = 1.739556503e+01f;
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
static constexpr std::uint32_t kCorrelationPhaseBins = 128;

// 输入：共同相位 [0,2π) 和两组 H 阶系数；输出：周期角速度 rad/s。
inline float evaluate(float phase, const float *sin_coeff, const float *cos_coeff)
{
    float value = 0.0f;
    for (std::uint16_t h = 0; h < kHarmonics; ++h) {
        const float angle = static_cast<float>(h + 1) * phase;
        value += sin_coeff[h] * std::sin(angle) + cos_coeff[h] * std::cos(angle);
    }
    return value;
}

// 输入：已锁定的共同相位；输出：应从同一级 wy 中扣除的周期分量 rad/s，不含周期均值。
inline float predict_oscillation(float phase)
{
    return evaluate(phase, kSinCoefficients, kCosCoefficients);
}

// 输入：候选相位；输出：互相关定相使用的固定参考波形 rad/s。
inline float predict_phase_reference(float phase)
{
    return evaluate(phase, kReferenceSinCoefficients, kReferenceCosCoefficients);
}
} // namespace offline_gpr
