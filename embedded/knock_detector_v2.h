/*
 * knock_detector_v2.h - 管道敲击检测模块 (时域+频域特征版本)
 */

#ifndef KNOCK_DETECTOR_V2_H
#define KNOCK_DETECTOR_V2_H

#include <stdint.h>

/* ==================== 配置参数 ==================== */
#define KNOCK_FRAME_LEN        256     /* 音频帧长度 */
#define TIME_FEAT_DIM          12      /* 时域特征维度 */
#define FREQ_FEAT_DIM          16      /* 频域特征维度 */
#define TOTAL_FEAT_DIM         28      /* 总特征维度 */

/* 检测参数 */
#define KNOCK_HPF_ALPHA        0.95f   /* 高通滤波系数 */
#define KNOCK_GRAD_THRESHOLD   45      /* 梯度阈值 */
#define KNOCK_COOL_TIME        1500    /* 冷却时间 */
#define KNOCK_AMPLIFY_GAIN     2       /* 信号放大倍数 */

/* ==================== 检测结果结构体 ==================== */
typedef struct {
    int32_t gradient;       /* 当前梯度值 */
    int result;             /* 预测结果 (0=好管道, 1=坏管道) */
    int confidence;         /* 置信度百分比 (0-100) */
    int is_knock;           /* 是否检测到敲击 (0/1) */
} KnockResultV2;

/* ==================== API 接口 ==================== */

/**
 * @brief 初始化敲击检测器V2
 */
void KnockDetectorV2_Init(void);

/**
 * @brief 采集并预处理一帧音频数据
 * @param buffer 输入/输出缓冲区
 * @param len 缓冲区长度
 */
void KnockDetectorV2_Preprocess(int16_t *buffer, int len);

/**
 * @brief 处理音频帧并检测敲击
 * @param buffer 预处理后的音频数据
 * @param len 数据长度
 * @return 检测结果
 */
KnockResultV2 KnockDetectorV2_Process(int16_t *buffer, int len);

/**
 * @brief 更新冷却计时器
 */
void KnockDetectorV2_UpdateCooldown(void);

/**
 * @brief 检查是否可以触发检测
 * @return 1=可以检测, 0=冷却中
 */
int KnockDetectorV2_CanDetect(void);

#endif /* KNOCK_DETECTOR_V2_H */