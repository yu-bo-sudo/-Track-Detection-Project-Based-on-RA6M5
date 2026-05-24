/**
 * @file pipe_detect.h
 * @brief 管道敲击检测模块 API
 *
 * 信号处理 + 特征提取 + 模型推理，与硬件完全解耦。
 * 只需传入 256 点 ADC 原始值，返回检测结果。
 */
#ifndef PIPE_DETECT_H
#define PIPE_DETECT_H

#include <stdint.h>

/* 检测结果 */
#define PIPE_STATUS_GOOD    0
#define PIPE_STATUS_BAD     1
#define PIPE_STATUS_UNKNOWN 2

/* 音频参数（与训练数据一致） */
#define PIPE_SAMPLE_RATE    8000
#define PIPE_FRAME_SIZE     256

/**
 * @brief 初始化检测模块（FFT、汉宁窗、HPF状态）
 */
void pipe_detect_init(void);

/**
 * @brief 处理一帧 ADC 数据
 *
 * @param adc_frame  256 点 ADC 原始值 (0-4095)
 * @param out_confidence  输出置信度 (0-100)，失败时为 0
 * @return PIPE_STATUS_GOOD / BAD / UNKNOWN
 */
int pipe_detect_process(const uint16_t *adc_frame, int *out_confidence);

/**
 * @brief 重置 HPF 内部状态（切换场景时调用）
 */
void pipe_detect_reset(void);

/**
 * @brief 更新噪声底估算
 *
 * 从主循环的监控阶段调用，传入当前样本的 abs 值。
 * 模块内部判定是否更新，无需调用方做条件判断。
 */
void pipe_detect_update_noise(float abs_sample);

#endif /* PIPE_DETECT_H */
