/**
 * @file feature_extractor.h
 * @brief 特征提取模块 - 提取28维特征(时域12维 + 频域16维)
 *        频域特征基于CMSIS-DSP FFT计算
 */

#ifndef FEATURE_EXTRACTOR_H_
#define FEATURE_EXTRACTOR_H_

#include <stdint.h>

/*============================================================================*/
/* 配置参数 */
/*============================================================================*/

/* 音频参数 */
#define AUDIO_SAMPLE_RATE       8000    /* 采样率 8kHz */
#define AUDIO_FRAME_LEN         256     /* 帧长度 */
#define AUDIO_HPF_ALPHA         0.95f   /* 高通滤波系数 */
#define AUDIO_AMPLIFY_GAIN      2.0f    /* 信号放大倍数 */

/* 特征参数 */
#define TIME_FEAT_DIM           12      /* 时域特征维度 */
#define FREQ_FEAT_DIM           16      /* 频域特征维度 */
#define TOTAL_FEAT_DIM          28      /* 总特征维度 */

/* FFT参数 */
#define FFT_LEN                 256     /* FFT长度 */
#define FFT_FREQ_BINS           8       /* 频段数量 */

/* 高能计数参数 */
#define HIGH_ENERGY_RATIO       10.0f   /* 高能阈值倍数 */

/*============================================================================*/
/* API函数 */
/*============================================================================*/

/**
 * @brief 初始化特征提取器（滤波器状态）
 */
void feature_extractor_init(void);

/**
 * @brief 初始化FFT（仅在需要FFT计算时调用）
 */
void feature_extractor_init_fft(void);

/**
 * @brief 从音频帧提取完整28维特征
 * @param audio 输入音频数据 (256点, 归一化到-1.0~1.0)
 * @param features 输出特征向量
 */
void extract_features(const float *audio, float *features);

/**
 * @brief 从ADC原始值转换为归一化音频
 * @param adc_data ADC原始数据 (12-bit, 0~4095)
 * @param audio 输出归一化音频 (-1.0~1.0)
 * @param len 数据长度
 */
void adc_to_audio(const uint16_t *adc_data, float *audio, uint32_t len);

/**
 * @brief 高通滤波器 - 去除低频噪音
 * @param input 输入音频
 * @param output 输出音频
 * @param len 数据长度
 */
void high_pass_filter(const float *input, float *output, uint32_t len);

/**
 * @brief 计算FFT幅度谱
 * @param audio 输入音频数据
 * @param magnitude_out 输出幅度谱 (FFT_LEN/2点)
 * @param len 输入数据长度
 */
void compute_fft_magnitude(const float *audio, float *magnitude_out, uint32_t len);

/**
 * @brief 提取时域特征 (12维)
 * @param audio 输入音频
 * @param features 输出特征
 */
void extract_time_features(const float *audio, float *features);

/**
 * @brief 提取频域特征 (16维) - 基于CMSIS-DSP FFT
 * @param audio 输入音频（已预处理）
 * @param features 输出特征
 */
void extract_freq_features(const float *audio, float *features);

#endif /* FEATURE_EXTRACTOR_H_ */
