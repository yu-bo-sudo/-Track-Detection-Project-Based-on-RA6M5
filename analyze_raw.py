"""
原始数据分析和分割工具

加载 capture_raw.py 录制的 CSV，可视化能量波形，
自动检测敲击段，导出为 WAV 供训练。

用法:
  python analyze_raw.py
    1. 选择要分析的 CSV 文件
    2. 查看能量波形图，自动检测敲击段
    3. 调整阈值后重新检测
    4. 导出为 WAV 到 data/good/ data/bad/ data/zaoyin/

依赖: pip install numpy matplotlib soundfile
"""

import os
import sys
import re
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
# 尝试使用系统黑体显示中文
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi"]
plt.rcParams["axes.unicode_minus"] = False
import soundfile as sf

DATA_DIR = "data_raw"
OUTPUT_DIRS = {
    "good": "data/good",
    "bad": "data/bad",
}
SAMPLE_RATE = 8000
FRAME_SIZE = 256
WINDOW_PRE = 6   # 敲击前额外保留帧数
WINDOW_POST = 10  # 敲击后额外保留帧数


# ========== CSV 解析 ==========

def parse_header(line):
    """解析 CSV 中的注释行: # key=value → (key, value) 或 None"""
    m = re.match(r"^#\s*(\w+)=(.*)", line)
    if m:
        return m.group(1), m.group(2).strip()
    return None


def load_raw_csv(path):
    """
    加载原始 CSV 文件。
    返回 (metadata_dict, frames_list)
    其中 frames_list = [(adc_values_np, raw_line), ...]
    """
    meta = {}
    frames = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                kv = parse_header(line)
                if kv:
                    meta[kv[0]] = kv[1]
                continue
            if line.startswith("[DATA]"):
                raw = line[6:]  # 去掉 [DATA]
                if raw.startswith(","):
                    raw = raw[1:]
                values = [int(x) for x in raw.split(",") if x.strip()]
                if len(values) == FRAME_SIZE:
                    frames.append(np.array(values, dtype=np.uint16))

    label = meta.get("label", "unknown")
    return meta, frames, label


# ========== 能量分析 ==========

def compute_energies(frames):
    """
    计算每帧 RMS 能量 (归一化到 0~1)

    先用中位数估计实际 DC 偏移（硬件电路中心值≠2048），
    再计算每帧相对于该偏移的 RMS 能量。
    这样环境噪音→能量≈0, 敲击→能量>0, 阈值检测才有效。
    """
    # 取全部数值中位数作为 DC 偏移 (对敲击异常值鲁棒)
    flat = np.concatenate([v.astype(np.float32) for v in frames])
    dc_baseline = float(np.median(flat))

    energies = []
    for vals in frames:
        centered = vals.astype(np.float32) - dc_baseline
        rms = float(np.sqrt(np.mean(centered ** 2))) / 2048.0
        energies.append(rms)
    return np.array(energies, dtype=np.float32)


def detect_segments(energies, threshold, min_gap=4):
    """
    检测能量超过阈值的敲击段。
    返回 [(start_frame, end_frame), ...] 闭区间。
    min_gap: 两段之间少于 min_gap 帧则合并为一段。
    """
    above = energies > threshold
    if not above.any():
        return []

    # 找连续段的起止
    segments = []
    i = 0
    n = len(above)
    while i < n:
        if above[i]:
            start = i
            while i < n and above[i]:
                i += 1
            end = i - 1
            segments.append([start, end])
        else:
            i += 1

    # 合并间隔小的段
    if not segments:
        return []
    merged = [segments[0]]
    for seg in segments[1:]:
        if seg[0] - merged[-1][1] <= min_gap:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg)

    # 展宽窗口
    expanded = []
    for start, end in merged:
        s = max(0, start - WINDOW_PRE)
        e = min(n - 1, end + WINDOW_POST)
        # 防止重叠
        if expanded and s <= expanded[-1][1]:
            continue
        expanded.append([s, e])

    return expanded


def get_next_index(out_dir, label):
    """获取输出目录中该标签已有文件的最大序号 + 1"""
    max_n = 0
    if os.path.isdir(out_dir):
        for f in os.listdir(out_dir):
            if f.startswith(f"{label}_") and f.endswith(".wav"):
                try:
                    n = int(f[len(label) + 1:-4])
                    max_n = max(max_n, n)
                except ValueError:
                    pass
    return max_n + 1


def export_segments(frames, segments, label, out_dir):
    """
    将检测到的段导出为 WAV 文件。
    返回导出文件数。
    """
    os.makedirs(out_dir, exist_ok=True)
    start_idx = get_next_index(out_dir, label)
    count = 0

    for idx, (start, end) in enumerate(segments):
        chunk_frames = frames[start:end + 1]
        # 拼接 PCM
        pcm_list = []
        for vals in chunk_frames:
            floats = (vals.astype(np.float32) - 2048.0) / 2048.0
            pcm_list.append((floats * 32767).astype(np.int16))
        audio = np.concatenate(pcm_list)

        path = os.path.join(out_dir, f"{label}_{start_idx + count:03d}.wav")
        sf.write(path, audio, SAMPLE_RATE)
        count += 1

    return count


# ========== 噪声文件特殊处理 ==========

def export_noise_chunks(frames, chunk_frames=62, out_dir="data/zaoyin"):
    """噪声: 均匀分段保存，每段 ~2秒 (62帧)"""
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    n = len(frames)
    for start in range(0, n, chunk_frames):
        end = min(start + chunk_frames, n)
        chunk = frames[start:end]
        if len(chunk) < chunk_frames // 2:  # 太短的末尾丢弃
            break
        pcm_list = []
        for vals in chunk:
            floats = (vals.astype(np.float32) - 2048.0) / 2048.0
            pcm_list.append((floats * 32767).astype(np.int16))
        audio = np.concatenate(pcm_list)
        path = os.path.join(out_dir, f"noise_{count + 1:03d}.wav")
        sf.write(path, audio, SAMPLE_RATE)
        count += 1
    return count


# ========== 交互式分析 ==========

def find_csv_files(root_dir):
    """递归查找所有 .csv 文件"""
    result = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in sorted(filenames):
            if f.endswith(".csv"):
                result.append(os.path.join(dirpath, f))
    return sorted(result)


def select_csv():
    files = find_csv_files(DATA_DIR)
    if not files:
        print(f"{DATA_DIR}/ 目录下没有 CSV 文件")
        print("请先运行 capture_raw.py 录制数据")
        sys.exit(1)

    print(f"\n可用的原始数据文件:")
    for i, f in enumerate(files):
        label = "?"
        with open(f, "r", encoding="utf-8") as fp:
            for line in fp:
                kv = parse_header(line)
                if kv and kv[0] == "label":
                    label = kv[1]
                    break
        size = os.path.getsize(f) / 1024
        short = os.path.relpath(f, DATA_DIR)
        print(f"  [{i}] {short}  ({label}, {size:.0f} KB)")
    while True:
        try:
            idx = int(input("\n选择文件编号: "))
            if 0 <= idx < len(files):
                return files[idx]
        except (ValueError, IndexError):
            print("无效输入")


def main():
    print("=" * 60)
    print("  原始数据分析和分割工具")
    print("=" * 60)

    if not os.path.isdir(DATA_DIR):
        print(f"请先创建 {DATA_DIR}/ 目录并放入 CSV 文件")
        print(f"运行 capture_raw.py 录制数据")
        return

    path = select_csv()
    print(f"\n加载 {os.path.basename(path)} ...")

    meta, frames, label = load_raw_csv(path)
    if not frames:
        print("文件中没有有效的 [DATA] 帧")
        return

    print(f"  标签: {label}")
    print(f"  帧数: {len(frames)}")
    print(f"  时长: {len(frames) * FRAME_SIZE / SAMPLE_RATE:.1f}s")
    duration = meta.get("duration_s", "?")

    energies = compute_energies(frames)

    # ----- 噪声直接分段导出 -----
    if label == "noise":
        print("\n这是噪音数据，直接分段导出...")
        count = export_noise_chunks(frames)
        print(f"  ✓ 已导出 {count} 个 WAV → data/zaoyin/")
        return

    # ----- 好/坏: 阈值检测 -----
    # 自动阈值: 均值 + N*σ (N=4 兼顾灵敏度和抗噪)
    threshold = float(np.mean(energies) + 4 * np.std(energies))
    # 保底值，防止全静音时阈值太低
    threshold = max(threshold, 0.01)
    # 上限值，防止个别极大峰值推高阈值
    threshold = min(threshold, float(np.percentile(energies, 99)))

    # 交互阈值调整
    while True:
        segments = detect_segments(energies, threshold)

        # 绘制波形
        plt.figure(figsize=(14, 5))
        time_axis = np.arange(len(energies)) * FRAME_SIZE / SAMPLE_RATE
        plt.plot(time_axis, energies, "b-", alpha=0.7, label="能量")

        # 标记检测到的段
        for idx, (s, e) in enumerate(segments):
            t_start = s * FRAME_SIZE / SAMPLE_RATE
            t_end = e * FRAME_SIZE / SAMPLE_RATE
            plt.axvspan(t_start, t_end, alpha=0.2, color="orange")
            plt.text(t_start, max(energies) * 0.9, f"#{idx + 1}",
                     fontsize=9, color="red")

        plt.axhline(threshold, color="r", linestyle="--", label=f"阈值={threshold:.4f}")
        plt.xlabel("时间 (秒)")
        plt.ylabel("RMS 能量")
        plt.title(f"{os.path.basename(path)} — {label}  检测到 {len(segments)} 个敲击段")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show(block=False)

        print(f"\n当前阈值: {threshold:.5f}")
        print(f"检测到: {len(segments)} 个敲击段")
        if segments:
            total_knock_s = (segments[-1][1] - segments[0][0]) * FRAME_SIZE / SAMPLE_RATE
            print(f"覆盖时长: {total_knock_s:.1f}s (含延展窗口)")

        inp = input("\n输入新阈值 (直接回车接受并导出, q 取消): ").strip().lower()
        plt.close()

        if inp == "q":
            print("取消导出")
            return
        if inp == "":
            break
        try:
            threshold = float(inp)
        except ValueError:
            print("无效输入，请输数字")

    if not segments:
        print("未检测到任何敲击段，请降低阈值后重试")
        return

    # ----- 导出 -----
    out_dir = OUTPUT_DIRS.get(label)
    if not out_dir:
        print(f"未知标签: {label}")
        return

    count = export_segments(frames, segments, label, out_dir)
    print(f"\n  ✓ 已导出 {count} 个 WAV → {out_dir}/")
    print(f"\n  现在可以运行: python train_augmented.py")


if __name__ == "__main__":
    main()
