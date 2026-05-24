/*
 * knock_detector_v2.c - 管道敲击检测模块实现 (时域+频域特征版本)
 */

#include "knock_detector_v2.h"
#include "rf_model_v2.h"  /* 训练生成的模型文件 */
#include "arm_math.h"     /* ARM DSP库 */

/* ==================== 内部变量 ==================== */
static float s_prev_sample = 0.0f;           /* 高通滤波状态 */
static uint32_t s_cool_timer = 0;            /* 冷却计时器 */
static float s_time_features[TIME_FEAT_DIM]; /* 时域特征 */
static float s_freq_features[FREQ_FEAT_DIM]; /* 频域特征 */
static float s_all_features[TOTAL_FEAT_DIM]; /* 合并特征 */
static float s_normalized[TOTAL_FEAT_DIM];   /* 归一化特征 */

/* FFT缓冲区 */
static q15_t s_fft_input[KNOCK_FRAME_LEN];
static q15_t s_fft_output[KNOCK_FRAME_LEN * 2];
static float s_fft_mag[KNOCK_FRAME_LEN / 2];

/* ARM FFT实例 */
static arm_rfft_instance_q15 s_fft_inst;

/* ==================== 瞬态检测参数 ==================== */
#define TRANSIENT_RISE_RATIO_MIN    0.3f
#define TRANSIENT_RISE_RATIO_MAX    0.7f
#define TRANSIENT_SUM_THRESHOLD     500

/* ==================== 内部函数 ==================== */

/**
 * @brief 高通滤波
 */
static int16_t hp_filter(int16_t sample)
{
    float curr = (float)sample;
    float out = KNOCK_HPF_ALPHA * s_prev_sample + KNOCK_HPF_ALPHA * (curr - s_prev_sample);
    s_prev_sample = curr;
    return (int16_t)out;
}

/**
 * @brief 信号放大
 */
static int16_t amplify(int16_t sample)
{
    return (int16_t)((int32_t)sample * KNOCK_AMPLIFY_GAIN);
}

/**
 * @brief 计算梯度
 */
static int32_t compute_gradient(int16_t *buf, int len)
{
    int32_t max_grad = 0;
    for (int i = 1; i < len; i++) {
        int32_t g = buf[i] - buf[i-1];
        if (g < 0) g = -g;
        if (g > max_grad) max_grad = g;
    }
    return max_grad;
}

/**
 * @brief 瞬态检测
 */
static int detect_transient(int16_t *buf, int len)
{
    int32_t rise_sum = 0, fall_sum = 0, total_sum = 0;

    for (int i = 1; i < len; i++) {
        int32_t diff = (int32_t)buf[i] - (int32_t)buf[i-1];
        if (diff > 0) rise_sum += diff;
        else fall_sum += (-diff);
        total_sum += (diff > 0) ? diff : (-diff);
    }

    if (total_sum < TRANSIENT_SUM_THRESHOLD) return 0;

    float rise_ratio = (float)rise_sum / (float)total_sum;

    if (rise_ratio >= TRANSIENT_RISE_RATIO_MIN &&
        rise_ratio <= TRANSIENT_RISE_RATIO_MAX &&
        rise_sum > 0 && fall_sum > 0) {

        int32_t peak_pos = 0;
        int16_t max_val = buf[0];
        for (int i = 1; i < len; i++) {
            if (buf[i] > max_val) {
                max_val = buf[i];
                peak_pos = i;
            }
        }

        float peak_ratio = (float)peak_pos / (float)len;
        if (peak_ratio >= 0.2f && peak_ratio <= 0.8f) {
            return 1;
        }
    }

    return 0;
}

/**
 * @brief 提取时域特征 (12维)
 */
static void extract_time_features(int16_t *audio, float *feat)
{
    int32_t f[8] = {0};

    /* 8个频段能量 */
    for (int i = 0; i < 32; i++)   f[0] += (int32_t)audio[i] * audio[i];
    for (int i = 32; i < 64; i++)  f[1] += (int32_t)audio[i] * audio[i];
    for (int i = 64; i < 96; i++)  f[2] += (int32_t)audio[i] * audio[i];
    for (int i = 96; i < 128; i++) f[3] += (int32_t)audio[i] * audio[i];
    for (int i = 128; i < 160; i++)f[4] += (int32_t)audio[i] * audio[i];
    for (int i = 160; i < 192; i++)f[5] += (int32_t)audio[i] * audio[i];
    for (int i = 192; i < 224; i++)f[6] += (int32_t)audio[i] * audio[i];
    for (int i = 224; i < 256; i++)f[7] += (int32_t)audio[i] * audio[i];

    for (int i = 0; i < 8; i++) feat[i] = (float)f[i];

    /* 计算额外特征 */
    int32_t sum_abs = 0, sum_diff = 0, total_energy = 0;

    for (int i = 0; i < KNOCK_FRAME_LEN; i++) {
        int32_t v = (int32_t)audio[i];
        int32_t abs_v = (v < 0) ? -v : v;
        sum_abs += abs_v;
        total_energy += v * v;
        if (i > 0) {
            int32_t diff = abs((int32_t)audio[i] - (int32_t)audio[i-1]);
            sum_diff += diff;
        }
    }

    float mean_abs = (float)sum_abs / KNOCK_FRAME_LEN;
    float th = mean_abs * 10.0f;
    int high_cnt = 0;
    for (int i = 0; i < KNOCK_FRAME_LEN; i++) {
        int32_t v = (audio[i] < 0) ? -(int32_t)audio[i] : (int32_t)audio[i];
        if ((float)v > th) high_cnt++;
    }

    feat[8] = (float)total_energy;
    feat[9] = mean_abs;
    feat[10] = (float)sum_diff;
    feat[11] = (float)high_cnt;
}

/**
 * @brief 计算FFT幅度谱
 */
static void compute_fft_magnitude(int16_t *audio)
{
    /* 准备输入数据 */
    for (int i = 0; i < KNOCK_FRAME_LEN; i++) {
        s_fft_input[i] = audio[i];
    }

    /* 执行FFT */
    arm_rfft_q15(&s_fft_inst, s_fft_input, s_fft_output);

    /* 计算幅度谱 */
    for (int k = 0; k < KNOCK_FRAME_LEN / 2; k++) {
        int32_t real = s_fft_output[2 * k];
        int32_t imag = s_fft_output[2 * k + 1];
        int32_t mag_sq = (real * real + imag * imag) >> 15;
        s_fft_mag[k] = sqrtf((float)mag_sq);
    }
}

/**
 * @brief 提取频域特征 (16维)
 */
static void extract_freq_features(float *feat)
{
    int k;
    float mag_sum = 0.0f;

    /* 计算总幅度 */
    for (k = 0; k < 128; k++) {
        mag_sum += s_fft_mag[k];
    }

    /* 特征0-7: 8个频段能量 */
    for (int bin = 0; bin < 8; bin++) {
        float energy = 0.0f;
        for (k = bin * 16; k < (bin + 1) * 16; k++) {
            energy += s_fft_mag[k] * s_fft_mag[k];
        }
        feat[bin] = energy;
    }

    /* 特征8: 频谱质心 */
    float centroid = 0.0f;
    for (k = 0; k < 128; k++) {
        centroid += (float)k * s_fft_mag[k];
    }
    feat[8] = centroid / (mag_sum + 1e-6f);

    /* 特征9: 频谱带宽 */
    float variance = 0.0f;
    for (k = 0; k < 128; k++) {
        float diff = (float)k - feat[8];
        variance += s_fft_mag[k] * diff * diff;
    }
    feat[9] = sqrtf(variance / (mag_sum + 1e-6f));

    /* 特征10: 滚降点 */
    float cumsum = 0.0f;
    float threshold = 0.85f * mag_sum;
    for (k = 0; k < 128; k++) {
        cumsum += s_fft_mag[k];
        if (cumsum >= threshold) {
            feat[10] = (float)k;
            break;
        }
    }

    /* 特征11: 频谱平坦度 */
    float geo_mean = 1.0f;
    for (k = 0; k < 128; k++) {
        if (s_fft_mag[k] > 1e-6f) {
            geo_mean *= powf(s_fft_mag[k], 1.0f / 128.0f);
        }
    }
    feat[11] = geo_mean / (mag_sum / 128.0f + 1e-6f);

    /* 特征12: 低频/高频比 */
    float low_energy = 0.0f, high_energy = 0.0f;
    for (k = 0; k < 32; k++) low_energy += s_fft_mag[k];
    for (k = 96; k < 128; k++) high_energy += s_fft_mag[k];
    feat[12] = low_energy / (high_energy + 1e-6f);

    /* 特征13: 峰值频率 */
    int peak_k = 0;
    float peak_mag = s_fft_mag[0];
    for (k = 1; k < 128; k++) {
        if (s_fft_mag[k] > peak_mag) {
            peak_mag = s_fft_mag[k];
            peak_k = k;
        }
    }
    feat[13] = (float)peak_k;

    /* 特征14: 峰值高度 */
    feat[14] = peak_mag;

    /* 特征15: 频谱熵 */
    float entropy = 0.0f;
    for (k = 0; k < 128; k++) {
        float p = s_fft_mag[k] / (mag_sum + 1e-6f);
        if (p > 1e-6f) {
            entropy -= p * logf(p);
        }
    }
    feat[15] = entropy;
}

/* ==================== 公开接口 ==================== */

void KnockDetectorV2_Init(void)
{
    s_prev_sample = 0.0f;
    s_cool_timer = 0;

    /* 初始化FFT */
    arm_rfft_init_q15(&s_fft_inst, KNOCK_FRAME_LEN, 0, 1);

    for (int i = 0; i < TOTAL_FEAT_DIM; i++) {
        s_all_features[i] = 0.0f;
    }
}

void KnockDetectorV2_Preprocess(int16_t *buffer, int len)
{
    for (int i = 0; i < len; i++) {
        buffer[i] = amplify(hp_filter(buffer[i]));
    }
}

KnockResultV2 KnockDetectorV2_Process(int16_t *buffer, int len)
{
    KnockResultV2 result = {0};

    /* 计算梯度 */
    result.gradient = compute_gradient(buffer, len);

    /* 检查是否触发 */
    if (s_cool_timer == 0 &&
        result.gradient > KNOCK_GRAD_THRESHOLD &&
        detect_transient(buffer, len)) {

        result.is_knock = 1;
        s_cool_timer = KNOCK_COOL_TIME;

        /* 提取时域特征 */
        extract_time_features(buffer, s_time_features);

        /* 计算FFT */
        compute_fft_magnitude(buffer);

        /* 提取频域特征 */
        extract_freq_features(s_freq_features);

        /* 合并特征 */
        for (int i = 0; i < TIME_FEAT_DIM; i++) {
            s_all_features[i] = s_time_features[i];
        }
        for (int i = 0; i < FREQ_FEAT_DIM; i++) {
            s_all_features[TIME_FEAT_DIM + i] = s_freq_features[i];
        }

        /* 归一化 */
        normalize_features_v2(s_all_features, s_normalized);

        /* 随机森林预测 */
        result.result = rf_predict_v2(s_normalized);
        result.confidence = rf_predict_confidence_v2(s_normalized);
    }

    return result;
}

void KnockDetectorV2_UpdateCooldown(void)
{
    if (s_cool_timer > 0) {
        s_cool_timer--;
    }
}

int KnockDetectorV2_CanDetect(void)
{
    return (s_cool_timer == 0) ? 1 : 0;
}