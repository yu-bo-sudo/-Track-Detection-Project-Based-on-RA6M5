/**
 * @file pipe_detect.c
 * @brief 管道敲击检测模块
 *
 * 信号处理、特征提取、模型推理的完整实现。
 * 无硬件依赖，仅使用 CMSIS-DSP 进行数学运算。
 */
#include "pipe_detect.h"
#include "arm_math.h"
#include "rf_model_v2.h"
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/*============================================================================*/
/* 内部参数 */
/*============================================================================*/

#define FFT_SIZE               256
#define ADC_MAX_VALUE          4095

/* 高通滤波 */
#define HPF_ALPHA              0.95f

/* 信号放大 */
#define AMPLIFY_GAIN           2.0f

/* 高能计数 */
#define HIGH_ENERGY_RATIO      10.0f

/* 信号有效性 */
#define MIN_SIGNAL_ENERGY      0.0003f
#define MIN_CONFIDENCE         60

/* 瞬态检测 */
#define SNR_THRESHOLD          2.5f
#define GRADIENT_THRESHOLD     0.04f

/* 噪声底估算 */
#define NOISE_FLOOR_ALPHA      0.9995f
#define NOISE_FLOOR_INIT       0.001f
#define NOISE_UPDATE_THRESH    0.05f

/*============================================================================*/
/* 内部状态 */
/*============================================================================*/

static float audio_buffer[PIPE_FRAME_SIZE];
static float audio_filtered[PIPE_FRAME_SIZE];

static arm_rfft_fast_instance_f32 fft_instance;
static float fft_input[FFT_SIZE];
static float fft_output[FFT_SIZE];
static float fft_magnitude[FFT_SIZE / 2];

static float features[28];
static float features_normalized[28];

static float hpf_prev_out = 0.0f;
static float hpf_prev_in  = 0.0f;

static float hanning_window[FFT_SIZE];
static int   hanning_initialized = 0;

static float noise_floor = NOISE_FLOOR_INIT;

/*============================================================================*/
/* 内部函数 */
/*============================================================================*/

static void fft_init(void)
{
    arm_rfft_fast_init_f32(&fft_instance, FFT_SIZE);
}

static void hanning_init(void)
{
    if (!hanning_initialized)
    {
        for (uint32_t i = 0; i < FFT_SIZE; i++)
        {
            hanning_window[i] = 0.5f * (1.0f - cosf(2.0f * M_PI * i / (FFT_SIZE - 1)));
        }
        hanning_initialized = 1;
    }
}

static void adc_to_audio(const uint16_t *adc_data, float *audio, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
    {
        audio[i] = ((float)adc_data[i] - 2048.0f) / 2048.0f;
    }
}

static void high_pass_filter(const float *input, float *output, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
    {
        float curr = input[i];
        output[i] = HPF_ALPHA * hpf_prev_out + HPF_ALPHA * (curr - hpf_prev_in);
        hpf_prev_out = output[i];
        hpf_prev_in  = curr;
    }
}

static void amplify_signal(float *audio, uint32_t len)
{
    arm_scale_f32(audio, AMPLIFY_GAIN, audio, len);
}

static int is_valid_knock(const float *audio, uint32_t len)
{
    /* 1. 能量显著高于底噪 */
    float energy;
    arm_power_f32(audio, len, &energy);
    float expected_noise_energy = noise_floor * (float)len;
    if (energy < expected_noise_energy * SNR_THRESHOLD)
    {
        return 0;
    }

    /* 2. 最大梯度（敲击起峰陡峭，人声平缓） */
    float max_grad = 0.0f;
    for (uint32_t i = 1; i < len; i++)
    {
        float grad = fabsf(audio[i] - audio[i - 1]);
        if (grad > max_grad) max_grad = grad;
    }
    if (max_grad < GRADIENT_THRESHOLD)
    {
        return 0;
    }

    return 1;
}

static void extract_time_features(const float *audio, float *feat)
{
    uint32_t seg_len = PIPE_FRAME_SIZE / 8;

    /* 特征 0-7: 8 个分段能量 */
    for (uint32_t i = 0; i < 8; i++)
    {
        float e;
        arm_power_f32(&audio[i * seg_len], seg_len, &e);
        feat[i] = e;
    }

    /* 特征 8: 总能量 */
    arm_power_f32(audio, PIPE_FRAME_SIZE, &feat[8]);

    /* 特征 9: 平均绝对值 */
    arm_mean_f32(audio, PIPE_FRAME_SIZE, &feat[9]);
    feat[9] = fabsf(feat[9]);

    /* 特征 10: 差分和 */
    float diff_sum = 0.0f;
    for (uint32_t i = 1; i < PIPE_FRAME_SIZE; i++)
    {
        diff_sum += fabsf(audio[i] - audio[i - 1]);
    }
    feat[10] = diff_sum;

    /* 特征 11: 高能计数 */
    float mean_abs;
    arm_mean_f32(audio, PIPE_FRAME_SIZE, &mean_abs);
    mean_abs = fabsf(mean_abs);
    float th = mean_abs * HIGH_ENERGY_RATIO;

    uint32_t cnt = 0;
    for (uint32_t i = 0; i < PIPE_FRAME_SIZE; i++)
    {
        if (fabsf(audio[i]) > th) cnt++;
    }
    feat[11] = (float)cnt;
}

static void extract_freq_features(const float *audio, float *feat)
{
    /* 汉宁窗 + FFT */
    for (uint32_t i = 0; i < FFT_SIZE; i++)
    {
        fft_input[i] = audio[i] * hanning_window[i];
    }
    arm_rfft_fast_f32(&fft_instance, fft_input, fft_output, 0);

    /* 幅度谱 */
    arm_cmplx_mag_f32(fft_output, fft_magnitude, FFT_SIZE / 2);

    /* 特征 0-7: 8 个频段能量 */
    uint32_t bin_len = (FFT_SIZE / 2) / 8;
    for (uint32_t i = 0; i < 8; i++)
    {
        float e;
        arm_power_f32(&fft_magnitude[i * bin_len], bin_len, &e);
        feat[i] = e;
    }

    /* 总幅度 */
    float mag_sum = 0.0f;
    for (uint32_t i = 0; i < FFT_SIZE / 2; i++)
    {
        mag_sum += fft_magnitude[i];
    }

    /* 特征 8: 频谱质心 */
    float centroid = 0.0f;
    for (uint32_t i = 0; i < FFT_SIZE / 2; i++)
    {
        centroid += (float)i * fft_magnitude[i];
    }
    feat[8] = (mag_sum > 1e-10f) ? (centroid / mag_sum) : 0.0f;

    /* 特征 9: 频谱带宽 */
    float variance = 0.0f;
    for (uint32_t i = 0; i < FFT_SIZE / 2; i++)
    {
        float d = (float)i - feat[8];
        variance += fft_magnitude[i] * d * d;
    }
    feat[9] = (mag_sum > 1e-10f) ? sqrtf(variance / mag_sum) : 0.0f;

    /* 特征 10: 滚降点 (85%) */
    float th85 = 0.85f * mag_sum;
    float cum = 0.0f;
    uint32_t rolloff = FFT_SIZE / 2 - 1;
    for (uint32_t i = 0; i < FFT_SIZE / 2; i++)
    {
        cum += fft_magnitude[i];
        if (cum >= th85) { rolloff = i; break; }
    }
    feat[10] = (float)rolloff;

    /* 特征 11: 频谱平坦度 */
    float arith;
    arm_mean_f32(fft_magnitude, FFT_SIZE / 2, &arith);
    float geo = 0.0f;
    for (uint32_t i = 0; i < FFT_SIZE / 2; i++)
    {
        if (fft_magnitude[i] > 1e-10f) geo += logf(fft_magnitude[i]);
    }
    geo = expf(geo / (FFT_SIZE / 2));
    feat[11] = (arith > 1e-10f) ? (geo / arith) : 0.0f;

    /* 特征 12: 低频 / 高频能量比 */
    float low = 0.0f, high = 0.0f;
    for (uint32_t i = 0; i < FFT_SIZE / 8; i++)
        low += fft_magnitude[i];
    for (uint32_t i = 3 * FFT_SIZE / 8; i < FFT_SIZE / 2; i++)
        high += fft_magnitude[i];
    feat[12] = (high > 1e-10f) ? (low / high) : 0.0f;

    /* 特征 13: 峰值频率 */
    uint32_t pidx = 0;
    float pval = 0.0f;
    for (uint32_t i = 0; i < FFT_SIZE / 2; i++)
    {
        if (fft_magnitude[i] > pval) { pval = fft_magnitude[i]; pidx = i; }
    }
    feat[13] = (float)pidx;

    /* 特征 14: 峰值高度 */
    feat[14] = pval;

    /* 特征 15: 频谱熵 */
    float ent = 0.0f;
    if (mag_sum > 1e-10f)
    {
        for (uint32_t i = 0; i < FFT_SIZE / 2; i++)
        {
            float p = fft_magnitude[i] / mag_sum;
            if (p > 1e-10f) ent -= p * logf(p);
        }
    }
    feat[15] = ent;
}

/*============================================================================*/
/* 公开 API */
/*============================================================================*/

void pipe_detect_init(void)
{
    fft_init();
    hanning_init();
}

int pipe_detect_process(const uint16_t *adc_frame, int *out_confidence)
{
    if (out_confidence) *out_confidence = 0;

    /* 1. ADC → 浮点音频 */
    adc_to_audio(adc_frame, audio_buffer, PIPE_FRAME_SIZE);

    /* 2. 高通滤波（消除 DC 偏移） */
    high_pass_filter(audio_buffer, audio_filtered, PIPE_FRAME_SIZE);

    /* 3. 信号放大 */
    amplify_signal(audio_filtered, PIPE_FRAME_SIZE);

    /* 4. 能量检查 */
    float energy;
    arm_power_f32(audio_filtered, PIPE_FRAME_SIZE, &energy);
    if (energy < MIN_SIGNAL_ENERGY)
    {
        return PIPE_STATUS_UNKNOWN;
    }

    /* 5. 瞬态检测（区分敲击 vs 人声/磕碰） */
    if (!is_valid_knock(audio_filtered, PIPE_FRAME_SIZE))
    {
        return PIPE_STATUS_UNKNOWN;
    }

    /* 6. 特征提取 */
    extract_time_features(audio_filtered, features);
    extract_freq_features(audio_filtered, &features[12]);

    /* 7. 归一化 + 预测 */
    normalize_features_v2(features, features_normalized);
    int status = rf_predict_v2(features_normalized);
    int conf   = rf_predict_confidence_v2(features_normalized);

    if (out_confidence) *out_confidence = conf;

    /* 8. 置信度过滤 */
    if (conf < MIN_CONFIDENCE)
    {
        return PIPE_STATUS_UNKNOWN;
    }

    return status;
}

void pipe_detect_reset(void)
{
    hpf_prev_out = 0.0f;
    hpf_prev_in  = 0.0f;
    noise_floor  = NOISE_FLOOR_INIT;
}

void pipe_detect_update_noise(float abs_sample)
{
    if (abs_sample < NOISE_UPDATE_THRESH)
    {
        noise_floor = NOISE_FLOOR_ALPHA * noise_floor
                    + (1.0f - NOISE_FLOOR_ALPHA) * (abs_sample * abs_sample);
    }
}
