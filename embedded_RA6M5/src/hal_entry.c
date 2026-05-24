/**
 * @file hal_entry.c
 * @brief 管道敲击音检测 - 硬件适配层
 *
 * 职责:
 * 1. ADC 采集 & 触发检测
 * 2. LED / UART 结果反馈
 * 3. 调用 pipe_detect 模块进行信号处理与模型推理
 *
 * 所有信号处理算法均在 pipe_detect.c 中，与硬件完全解耦。
 * 将此文件替换为自己的 ADC/UART/LED 驱动即可移植。
 */
#include "hal_data.h"
#include "pipe_detect.h"
#include <stdio.h>
#include <string.h>

/*============================================================================*/
/* 硬件配置 — 替换为自己的驱动 */
/*============================================================================*/

#define FRAME_SIZE           PIPE_FRAME_SIZE   /* 与检测模块保持一致 */

#define LED_PIN              BSP_IO_PORT_04_PIN_00

/* 触发阈值 */
#define TRIGGER_THRESHOLD    0.08f
#define DROPOUT_THRESHOLD    0.15f

/* 数据采集模式 — 0=检测  1=二进制流输出(用于收集训练数据) */
#define DATA_CAPTURE_MODE    0

/*============================================================================*/
/* 全局变量 */
/*============================================================================*/

/* ADC 缓冲区 */
static uint16_t adc_buffer[FRAME_SIZE];

/* 串口 */
static char uart_buffer[256];

/* 统计 */
static uint32_t total_detects = 0;
static uint32_t good_count    = 0;
static uint32_t bad_count     = 0;
static uint32_t unknown_count = 0;

/* 触发状态 */
static uint16_t g_adc_center  = 2048;
static float    trigger_sta   = TRIGGER_THRESHOLD;

/*============================================================================*/
/* LED */
/*============================================================================*/

static void led_init(void)
{
    R_IOPORT_PinWrite(&g_ioport_ctrl, LED_PIN, BSP_IO_LEVEL_LOW);
}

static void led_on(void)
{
    R_IOPORT_PinWrite(&g_ioport_ctrl, LED_PIN, BSP_IO_LEVEL_HIGH);
}

static void led_off(void)
{
    R_IOPORT_PinWrite(&g_ioport_ctrl, LED_PIN, BSP_IO_LEVEL_LOW);
}

static void led_blink(uint32_t count, uint32_t interval_ms)
{
    for (uint32_t i = 0; i < count; i++)
    {
        led_on();
        R_BSP_SoftwareDelay(interval_ms, BSP_DELAY_UNITS_MILLISECONDS);
        led_off();
        R_BSP_SoftwareDelay(interval_ms, BSP_DELAY_UNITS_MILLISECONDS);
    }
}

/*============================================================================*/
/* UART */
/*============================================================================*/

static void uart_print(const char *str)
{
    uint32_t len = strlen(str);
    R_SCI_UART_Write(&g_uart2_ctrl, (uint8_t *)str, len);
    R_BSP_SoftwareDelay(len * 100, BSP_DELAY_UNITS_MICROSECONDS);
}

static void uart_init(void)
{
    fsp_err_t err = R_SCI_UART_Open(&g_uart2_ctrl, &g_uart2_cfg);
    if (FSP_SUCCESS != err) { while (1); }
    R_BSP_SoftwareDelay(10, BSP_DELAY_UNITS_MILLISECONDS);
}

/*============================================================================*/
/* ADC — 替换为自己的 ADC 读取函数 */
/*============================================================================*/

static void adc_init(void)
{
    fsp_err_t err;
    err = R_ADC_Open(&g_adc0_ctrl, &g_adc0_cfg);
    if (FSP_SUCCESS != err) return;
    err = R_ADC_ScanCfg(&g_adc0_ctrl, &g_adc0_channel_cfg);
}

static uint16_t read_adc_sample(void)
{
    fsp_err_t err;
    uint16_t value = 0;

    err = R_ADC_ScanStart(&g_adc0_ctrl);
    if (FSP_SUCCESS != err) return 0;

    adc_status_t status;
    do { R_ADC_StatusGet(&g_adc0_ctrl, &status); }
    while (status.state == ADC_STATE_SCAN_IN_PROGRESS);

    err = R_ADC_Read(&g_adc0_ctrl, ADC_CHANNEL_1, &value);
    return (FSP_SUCCESS == err) ? value : 0;
}

static void capture_audio_frame(void)
{
    for (uint32_t i = 0; i < FRAME_SIZE; i++)
    {
        adc_buffer[i] = read_adc_sample();
        R_BSP_SoftwareDelay(125, BSP_DELAY_UNITS_MICROSECONDS);
    }
}

/* ADC 中心值校准（启动时自动测量硬件静默值） */
static void calibrate_adc_center(void)
{
#define N 101
    uint16_t samples[N];
    for (uint32_t i = 0; i < N; i++)
    {
        samples[i] = read_adc_sample();
        R_BSP_SoftwareDelay(10, BSP_DELAY_UNITS_MICROSECONDS);
    }
    /* 插入排序取中位数 */
    for (uint32_t i = 1; i < N; i++)
    {
        uint16_t key = samples[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && samples[j] > key) { samples[j + 1] = samples[j]; j--; }
        samples[j + 1] = key;
    }
    g_adc_center = samples[N / 2];

    char buf[64];
    snprintf(buf, sizeof(buf), "[CALIB] ADC center = %u\r\n", (unsigned)g_adc_center);
    uart_print(buf);
#undef N
}

/*============================================================================*/
/* 数据采集模式（二进制流式输出，用于收集训练数据） */
/*============================================================================*/
#if DATA_CAPTURE_MODE

static uint8_t g_stream_buf[2 + FRAME_SIZE * 2];
static volatile bool g_stream_baud_ok = false;

static void switch_to_stream_baud(void)
{
    baud_setting_t baud;
    memset(&baud, 0, sizeof(baud));

    fsp_err_t err = R_SCI_UART_BaudCalculate(230400, true, 50, &baud);
    if (err != FSP_SUCCESS) { uart_print("[ERR] BaudCalculate\r\n"); return; }

    err = R_SCI_UART_BaudSet(&g_uart2_ctrl, &baud);
    if (err != FSP_SUCCESS) { uart_print("[ERR] BaudSet\r\n"); return; }

    g_stream_baud_ok = true;
}

static void stream_adc_frame(void)
{
    for (uint32_t i = 0; i < FRAME_SIZE; i++)
    {
        adc_buffer[i] = read_adc_sample();
        if (i < FRAME_SIZE - 1)
            R_BSP_SoftwareDelay(125, BSP_DELAY_UNITS_MICROSECONDS);
    }

    g_stream_buf[0] = 0xAA;
    g_stream_buf[1] = 0x55;
    for (uint32_t i = 0; i < FRAME_SIZE; i++)
    {
        g_stream_buf[2 + i * 2]     = (uint8_t)( adc_buffer[i]       & 0xFF);
        g_stream_buf[3 + i * 2]     = (uint8_t)((adc_buffer[i] >> 8) & 0xFF);
    }
    R_SCI_UART_Write(&g_uart2_ctrl, g_stream_buf, sizeof(g_stream_buf));
}

#endif /* DATA_CAPTURE_MODE */

/*============================================================================*/
/* 主入口 */
/*============================================================================*/

void hal_entry(void)
{
    led_init();
    led_blink(3, 100);

    uart_init();
    adc_init();
    pipe_detect_init();

    R_BSP_SoftwareDelay(100, BSP_DELAY_UNITS_MILLISECONDS);

    uart_print("\r\n========================================\r\n");
    uart_print("  Pipe Detection System\r\n");
    uart_print("========================================\r\n\r\n");

#if DATA_CAPTURE_MODE
    /* ========== 数据流模式 ========== */
    uart_print("[STREAM] Switching to 230400 baud...\r\n");
    R_BSP_SoftwareDelay(100, BSP_DELAY_UNITS_MILLISECONDS);
    switch_to_stream_baud();
    R_BSP_SoftwareDelay(50, BSP_DELAY_UNITS_MILLISECONDS);
    uart_print("[STREAM] Start streaming\r\n");
    while (1) { stream_adc_frame(); }

#else
    /* ========== 检测模式 ========== */
    calibrate_adc_center();

    uart_print("[INFO] System ready\r\n");
    uart_print("[INFO] Waiting for knock...\r\n\r\n");

    while (1)
    {
        /* 监测音频能量 */
        uint16_t sample = read_adc_sample();
        float audio_val = ((float)sample - (float)g_adc_center) / 2048.0f;
        float abs_val = (audio_val >= 0.0f) ? audio_val : -audio_val;

        /* 更新噪声底估算 */
        pipe_detect_update_noise(abs_val);

        /* 短时平均 — 持续噪音会阻挡重复触发 */
        trigger_sta = 0.9f * trigger_sta + 0.1f * abs_val;

        /* 瞬态起峰才触发 */
        if (abs_val > TRIGGER_THRESHOLD && trigger_sta < TRIGGER_THRESHOLD * 0.5f)
        {
            uart_print("[EVENT] Knock detected!\r\n");

            /* 采集一帧 */
            adc_buffer[0] = sample;
            for (uint32_t i = 1; i < FRAME_SIZE; i++)
            {
                adc_buffer[i] = read_adc_sample();
                R_BSP_SoftwareDelay(125, BSP_DELAY_UNITS_MICROSECONDS);
            }

            /* 检测 */
            int confidence;
            int status = pipe_detect_process(adc_buffer, &confidence);

            /* 更新统计 */
            total_detects++;
            if (status == PIPE_STATUS_GOOD)      good_count++;
            else if (status == PIPE_STATUS_BAD)  bad_count++;
            else                                 unknown_count++;

            /* 打印结果 */
            const char *label = (status == PIPE_STATUS_GOOD) ? "GOOD"
                              : (status == PIPE_STATUS_BAD)  ? "BAD" : "UNKNOWN";
            snprintf(uart_buffer, sizeof(uart_buffer),
                     "\r\n--- Result ---\r\n"
                     "Status: %s\r\n"
                     "Confidence: %d%%\r\n"
                     "Total: %lu  Good: %lu  Bad: %lu  Unknown: %lu\r\n",
                     label, confidence,
                     (unsigned long)total_detects,
                     (unsigned long)good_count,
                     (unsigned long)bad_count,
                     (unsigned long)unknown_count);
            uart_print(uart_buffer);

            /* LED 反馈 */
            if (status == PIPE_STATUS_BAD) {
                led_on();
                R_BSP_SoftwareDelay(2000, BSP_DELAY_UNITS_MILLISECONDS);
                led_off();
            } else if (status == PIPE_STATUS_GOOD) {
                led_blink(2, 100);
            } else {
                led_blink(3, 50);
            }

            uart_print("[INFO] Waiting for next knock...\r\n\r\n");

            /* 等待信号回落 */
            uint32_t wait_count = 0;
            do {
                sample = read_adc_sample();
                audio_val = ((float)sample - (float)g_adc_center) / 2048.0f;
                R_BSP_SoftwareDelay(10, BSP_DELAY_UNITS_MILLISECONDS);
                if (++wait_count > 200) break;
            } while ((audio_val >= 0.0f ? audio_val : -audio_val) > DROPOUT_THRESHOLD);

            R_BSP_SoftwareDelay(300, BSP_DELAY_UNITS_MILLISECONDS);
            trigger_sta = TRIGGER_THRESHOLD;
        }

        R_BSP_SoftwareDelay(10, BSP_DELAY_UNITS_MILLISECONDS);
    }

#endif /* DATA_CAPTURE_MODE */
}

/*============================================================================*/
/* Warm start */
/*============================================================================*/

FSP_CPP_HEADER
void R_BSP_WarmStart(bsp_warm_start_event_t event);
FSP_CPP_FOOTER

void R_BSP_WarmStart(bsp_warm_start_event_t event)
{
    if (BSP_WARM_START_RESET == event)
    {
#if BSP_FEATURE_FLASH_LP_VERSION != 0
        R_FACI_LP->DFLCTL = 1U;
#endif
    }
    if (BSP_WARM_START_POST_C == event)
    {
        R_IOPORT_Open(&IOPORT_CFG_CTRL, &IOPORT_CFG_NAME);
    }
}
