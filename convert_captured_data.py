"""
将设备采集的原始ADC数据转换为WAV文件，用于模型训练

使用方法：
1. 在 hal_entry.c 中设置 DATA_CAPTURE_MODE 1，编译烧录
2. 用串口工具监听输出
3. 敲好管道 → 复制以 [DATA],... 开头的行到 data_raw/good_01.csv
4. 敲坏管道 → 复制到 data_raw/bad_01.csv
5. 环境噪音（不敲）→ 复制到 data_raw/noise_01.csv
6. 运行: python convert_captured_data.py
7. 转换后的WAV文件会放到 data/good/ data/bad/ data/zaoyin/
8. 运行 python train_augmented.py 重新训练
"""

import os
import numpy as np
import soundfile as sf
import sys

DATA_RAW_DIR = "data_raw"
OUTPUT_DIRS = {
    "good": "data/good",
    "bad": "data/bad",
    "noise": "data/zaoyin",
}
SAMPLE_RATE = 8000
FRAME_SIZE = 256


def parse_csv_line(line):
    """解析 [DATA],val0,val1,...,val255 格式的行"""
    line = line.strip()
    if not line.startswith("[DATA]"):
        return None
    values_str = line[6:]  # 去掉 [DATA]
    if values_str.startswith(","):
        values_str = values_str[1:]
    values = [int(x) for x in values_str.split(",") if x.strip()]
    if len(values) != FRAME_SIZE:
        print(f"  [WARN] 预期 {FRAME_SIZE} 个值，实际 {len(values)}，跳过")
        return None
    return np.array(values, dtype=np.uint16)


def adc_to_pcm(adc_values):
    """将ADC原始值(0-4095)转换为16-bit PCM"""
    # ADC 12-bit (0-4095) → 归一化到 [-1, 1] → 16-bit PCM
    audio_float = (adc_values.astype(np.float32) - 2048.0) / 2048.0
    pcm = (audio_float * 32767).astype(np.int16)
    return pcm


def process_csv_file(csv_path, label_name):
    """将CSV文件转换为WAV"""
    if not os.path.exists(csv_path):
        print(f"  [SKIP] 文件不存在: {csv_path}")
        return None

    with open(csv_path, "r") as f:
        lines = f.readlines()

    all_pcm = []
    for line in lines:
        values = parse_csv_line(line)
        if values is not None:
            pcm = adc_to_pcm(values)
            all_pcm.append(pcm)

    if not all_pcm:
        print(f"  [ERROR] {csv_path}: 没有有效的帧数据")
        return None

    # 拼接所有帧
    audio = np.concatenate(all_pcm)
    output_path = os.path.join(OUTPUT_DIRS[label_name], os.path.basename(csv_path).replace(".csv", ".wav"))

    os.makedirs(OUTPUT_DIRS[label_name], exist_ok=True)
    sf.write(output_path, audio, SAMPLE_RATE)
    print(f"  [OK] {len(all_pcm)} 帧 → {output_path}")
    return output_path


def main():
    print("=" * 50)
    print("设备采集数据转换工具")
    print("=" * 50)

    if not os.path.exists(DATA_RAW_DIR):
        print(f"\n请创建 {DATA_RAW_DIR}/ 目录，放入CSV文件")
        print(f"格式: good_01.csv, bad_01.csv, noise_01.csv ...")
        return

    csv_files = sorted(os.listdir(DATA_RAW_DIR))
    if not csv_files:
        print(f"\n{DATA_RAW_DIR}/ 目录为空")
        print("请先采集数据...")
        return

    converted = []
    for csv_file in csv_files:
        if not csv_file.endswith(".csv"):
            continue
        csv_path = os.path.join(DATA_RAW_DIR, csv_file)

        # 通过文件名判断标签
        name_lower = csv_file.lower()
        if name_lower.startswith("good"):
            label = "good"
        elif name_lower.startswith("bad"):
            label = "bad"
        elif name_lower.startswith("noise"):
            label = "noise"
        else:
            print(f"  [SKIP] 无法识别标签: {csv_file} (文件名需以 good/bad/noise 开头)")
            continue

        print(f"\n处理: {csv_file} → {label}")
        result = process_csv_file(csv_path, label)
        if result:
            converted.append(result)

    print(f"\n{'=' * 50}")
    print(f"转换完成! {len(converted)} 个文件已生成")
    print(f"请运行以下命令重新训练:")
    print(f"  python train_augmented.py")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
