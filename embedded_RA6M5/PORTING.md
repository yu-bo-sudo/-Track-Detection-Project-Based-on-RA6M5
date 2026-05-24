# 管道敲击检测 — 移植说明

## 文件作用

| 文件 | 说明 |
|------|------|
| `hal_entry.c` | 硬件适配层：ADC 采集、触发检测、UART/LED 反馈 |
| `pipe_detect.h` | 检测模块 API |
| `pipe_detect.c` | 信号处理 + 特征提取 + 模型推理，**与硬件解耦** |
| `rf_model_v2.h` | 模型参数（训练生成，不要手动改） |

## 移植方案

只需在 `hal_entry.c` 中替换三个硬件接口：

- **ADC 采集** — `read_adc_sample()` 返回 12-bit 值 (0~4095)，采样率 **8000Hz**，每点间隔 125µs
- **UART 输出** — `uart_print()`，不需要可置空
- **LED 指示** — `led_on/off/blink()`，不需要可删掉

然后在 Keil 里把 `pipe_detect.c` 添加为源文件即可编译，其他三个文件不需要动。

## 参数说明

### hal_entry.c（触发相关）

| 参数 | 默认值 | 作用 |
|------|--------|------|
| `TRIGGER_THRESHOLD` | 0.08 | 触发灵敏度，越大越不灵敏 |
| `DROPOUT_THRESHOLD` | 0.15 | 触发后等待信号回落到此值才恢复监听，防止重复触发 |

### pipe_detect.c（检测算法）

| 参数 | 默认值 | 作用 |
|------|--------|------|
| `HPF_ALPHA` | 0.95 | 高通滤波，约 64Hz 截止 |
| `AMPLIFY_GAIN` | 2.0 | 信号放大倍数 |
| `MIN_SIGNAL_ENERGY` | 0.0003 | 最小信号能量，低于此值跳过检测 |
| `MIN_CONFIDENCE` | 60 | 模型置信度门槛(%)，低于此值标为未知 |
| `SNR_THRESHOLD` | 2.5 | 信噪比门槛 |
| `GRADIENT_THRESHOLD` | 0.04 | 最小梯度，排除说话等缓起声音 |

## 依赖

- CMSIS-DSP（FFT 运算）
- 建议开启硬件 FPU，否则推理速度会变慢
