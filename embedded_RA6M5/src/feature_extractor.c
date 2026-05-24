/**
 * @file feature_extractor.c
 * @brief 特征提取模块实现 - 使用CMSIS-DSP FFT，与hal_entry.c对齐
 */

#include "feature_extractor.h"
#include "arm_math.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/*============================================================================*/
/* 私有变量 */
/*============================================================================*/

/* 滤波器状态 */
static float hpf_prev_out = 0.0f;
static float hpf_prev_in = 0.0f;

/* FFT工作区 */
static float fft_input[FFT_LEN];
static float fft_output[FFT_LEN];
static float fft_magnitude[FFT_LEN / 2];
static arm_rfft_fast_instance_f32 fft_instance;
static int fft_initialized = 0;

/* 汉宁窗表 */
static float hanning_window[FFT_LEN];
static int hanning_initialized = 0;

/*============================================================================*/
/* API实现 */
/*============================================================================*/

void feature_extractor_init(void)
{
    hpf_prev_out = 0.0f;
    hpf_prev_in = 0.0f;
    fft_initialized = 0;
    hanning_initialized = 0;
}

void feature_extractor_init_fft(void)
{
    if (!fft_initialized) {
        arm_rfft_fast_init_f32(&fft_instance, FFT_LEN);
        fft_initialized = 1;
    }
    if (!hanning_initialized) {
        for (uint32_t i = 0; i < FFT_LEN; i++) {
            hanning_window[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / (FFT_LEN - 1)));
        }
        hanning_initialized = 1;
    }
}

void adc_to_audio(const uint16_t *adc_data, float *audio, uint32_t len)
{
    for (uint32_t i = 0; i < len; i++)
    {
        audio[i] = ((float)adc_data[i] - 2048.0f) / 2048.0f;
    }
}

void high_pass_filter(const float *input, float *output, uint32_t len)
{
    float alpha = AUDIO_HPF_ALPHA;

    for (uint32_t i = 0; i < len; i++)
    {
        float curr = input[i];
        output[i] = alpha * hpf_prev_out + alpha * (curr - hpf_prev_in);
        hpf_prev_out = output[i];
        hpf_prev_in = curr;
    }
}

void compute_fft_magnitude(const float *audio, float *magnitude_out, uint32_t len)
{
    if (!fft_initialized) {
        feature_extractor_init_fft();
    }

    /* 应用汉宁窗 + FFT */
    for (uint32_t i = 0; i < len; i++) {
        fft_input[i] = audio[i] * hanning_window[i];
    }
    arm_rfft_fast_f32(&fft_instance, fft_input, fft_output, 0);

    /* 计算幅度谱 */
    arm_cmplx_mag_f32(fft_output, magnitude_out, len / 2);
}

void extract_time_features(const float *audio, float *features)
{
    uint32_t frame_len = AUDIO_FRAME_LEN;
    uint32_t segment_len = frame_len / 8;

    /* 特征0-7: 8个分段能量 */
    for (uint32_t i = 0; i < 8; i++)
    {
        uint32_t start = i * segment_len;
        float energy = 0.0f;
        for (uint32_t j = start; j < start + segment_len; j++)
        {
            energy += audio[j] * audio[j];
        }
        features[i] = energy;
    }

    /* 特征8: 总能量 */
    float total_energy = 0.0f;
    for (uint32_t i = 0; i < frame_len; i++)
    {
        total_energy += audio[i] * audio[i];
    }
    features[8] = total_energy;

    /* 特征9: 平均绝对值 */
    float mean_abs = 0.0f;
    for (uint32_t i = 0; i < frame_len; i++)
    {
        mean_abs += fabsf(audio[i]);
    }
    mean_abs /= (float)frame_len;
    features[9] = mean_abs;

    /* 特征10: 差分和 */
    float diff_sum = 0.0f;
    for (uint32_t i = 1; i < frame_len; i++)
    {
        diff_sum += fabsf(audio[i] - audio[i - 1]);
    }
    features[10] = diff_sum;

    /* 特征11: 高能计数点 */
    float threshold = mean_abs * HIGH_ENERGY_RATIO;
    uint32_t high_cnt = 0;
    for (uint32_t i = 0; i < frame_len; i++)
    {
        if (fabsf(audio[i]) > threshold)
        {
            high_cnt++;
        }
    }
    features[11] = (float)high_cnt;
}

void extract_freq_features(const float *audio, float *features)
{
    uint32_t n_bins = FFT_LEN / 2;
    uint32_t bin_len = n_bins / 8;

    /* 计算FFT幅度谱 */
    compute_fft_magnitude(audio, fft_magnitude, FFT_LEN);

    /* 总幅度 */
    float mag_sum = 0.0f;
    for (uint32_t i = 0; i < n_bins; i++)
    {
        mag_sum += fft_magnitude[i];
    }

    /* 特征0-7: 8个频段能量 */
    for (uint32_t i = 0; i < 8; i++)
    {
        float energy = 0.0f;
        for (uint32_t j = i * bin_len; j < (i + 1) * bin_len; j++)
        {
            energy += fft_magnitude[j] * fft_magnitude[j];
        }
        features[i] = energy;
    }

    if (mag_sum < 1e-10f)
    {
        /* 无有效信号，剩余特征填0 */
        for (uint32_t i = 8; i < 16; i++) features[i] = 0.0f;
        return;
    }

    /* 特征8: 频谱质心 */
    float centroid = 0.0f;
    for (uint32_t i = 0; i < n_bins; i++)
    {
        centroid += (float)i * fft_magnitude[i];
    }
    features[8] = centroid / mag_sum;

    /* 特征9: 频谱带宽 */
    float variance = 0.0f;
    for (uint32_t i = 0; i < n_bins; i++)
    {
        float diff = (float)i - features[8];
        variance += fft_magnitude[i] * diff * diff;
    }
    features[9] = sqrtf(variance / mag_sum);

    /* 特征10: 滚降点 (85%) */
    float cumsum = 0.0f;
    float threshold = 0.85f * mag_sum;
    uint32_t rolloff = n_bins - 1;
    for (uint32_t i = 0; i < n_bins; i++)
    {
        cumsum += fft_magnitude[i];
        if (cumsum >= threshold)
        {
            rolloff = i;
            break;
        }
    }
    features[10] = (float)rolloff;

    /* 特征11: 频谱平坦度 */
    float arith_mean = mag_sum / (float)n_bins;
    float log_sum = 0.0f;
    uint32_t nonzero_cnt = 0;
    for (uint32_t i = 0; i < n_bins; i++)
    {
        if (fft_magnitude[i] > 1e-10f)
        {
            log_sum += logf(fft_magnitude[i]);
            nonzero_cnt++;
        }
    }
    float geo_mean = (nonzero_cnt > 0) ? expf(log_sum / (float)n_bins) : 0.0f;
    features[11] = (arith_mean > 1e-10f) ? (geo_mean / arith_mean) : 0.0f;

    /* 特征12: 低频/高频能量比 */
    float low_energy = 0.0f, high_energy = 0.0f;
    for (uint32_t i = 0; i < n_bins / 8; i++)
    {
        low_energy += fft_magnitude[i];
    }
    for (uint32_t i = 3 * n_bins / 8; i < n_bins; i++)
    {
        high_energy += fft_magnitude[i];
    }
    features[12] = low_energy / (high_energy + 1e-10f);

    /* 特征13: 峰值频率索引 */
    uint32_t peak_idx = 0;
    float peak_val = fft_magnitude[0];
    for (uint32_t i = 1; i < n_bins; i++)
    {
        if (fft_magnitude[i] > peak_val)
        {
            peak_val = fft_magnitude[i];
            peak_idx = i;
        }
    }
    features[13] = (float)peak_idx;

    /* 特征14: 峰值幅度 */
    features[14] = peak_val;

    /* 特征15: 频谱熵 */
    float entropy = 0.0f;
    for (uint32_t i = 0; i < n_bins; i++)
    {
        float prob = fft_magnitude[i] / mag_sum;
        if (prob > 1e-10f)
        {
            entropy -= prob * logf(prob);
        }
    }
    features[15] = entropy;
}

void extract_features(const float *audio, float *features)
{
    float processed[AUDIO_FRAME_LEN];

    /* 高通滤波 */
    high_pass_filter(audio, processed, AUDIO_FRAME_LEN);

    /* 信号放大 */
    for (uint32_t i = 0; i < AUDIO_FRAME_LEN; i++)
    {
        processed[i] *= AUDIO_AMPLIFY_GAIN;
    }

    /* 提取时域特征 (前12维) */
    extract_time_features(processed, features);

    /* 提取频域特征 (后16维) */
    extract_freq_features(processed, &features[TIME_FEAT_DIM]);
}
