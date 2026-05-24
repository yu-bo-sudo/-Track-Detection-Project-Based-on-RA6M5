"""
串口数据采集工具 v2 - 持续采集模式

用法:
  1. hal_entry.c 中设置 DATA_CAPTURE_MODE 1，编译烧录
  2. 运行 python capture_data.py
  3. 选择串口号
  4. 输入命令切换模式:
     g → 好管道 (持续录音保存)
     b → 坏管道 (持续录音保存)
     n → 噪音 (持续录音保存)
     x → 空闲/监听 (不保存)
     q → 退出
  5. 收集足够后运行 python train_augmented.py

特点:
  - 持续采集: 设置模式后自动每~2秒保存一段，无需敲击事件触发
  - 环形缓冲区: 保存触发前后的帧，避免数据被切分
  - 兼容所有终端: 使用 input() 输入命令

依赖: pip install pyserial soundfile numpy
"""

import serial
import serial.tools.list_ports
import os
import threading
import sys
import time
import queue
import numpy as np
import soundfile as sf
from collections import deque

# ---------- 配置 ----------
DATA_DIR = "data"
GOOD_DIR = os.path.join(DATA_DIR, "good")
BAD_DIR = os.path.join(DATA_DIR, "bad")
NOISE_DIR = os.path.join(DATA_DIR, "zaoyin")

SAMPLE_RATE = 8000
FRAME_SIZE = 256
CIRCULAR_BUF_SIZE = 128       # ~4秒环形缓冲
CHUNK_FRAMES = int(SAMPLE_RATE * 2.0 / FRAME_SIZE)  # ~62帧 ≈ 2秒/段

# 模式
IDLE, MODE_GOOD, MODE_BAD, MODE_NOISE = "IDLE", "GOOD", "BAD", "NOISE"
MODE_DISP = {MODE_GOOD: "好管道", MODE_BAD: "坏管道", MODE_NOISE: "噪音", IDLE: "空闲"}
LABEL_MAP = {MODE_GOOD: "good", MODE_BAD: "bad", MODE_NOISE: "noise"}


# ---------- 音频转换 ----------

def adc_line_to_pcm(data_line):
    """[DATA],v1,...,v256 → 16-bit PCM; 格式不符返回 None"""
    raw = data_line
    if raw.startswith("[DATA]"):
        raw = raw[6:]
    if raw.startswith(","):
        raw = raw[1:]
    values = [int(x) for x in raw.split(",") if x.strip()]
    if len(values) != FRAME_SIZE:
        return None
    floats = (np.array(values, dtype=np.float32) - 2048.0) / 2048.0
    return (floats * 32767).astype(np.int16)


def frames_to_audio(frame_lines):
    """多行 [DATA] → 拼接 PCM (int16 ndarray)"""
    chunks = []
    for line in frame_lines:
        pcm = adc_line_to_pcm(line)
        if pcm is not None:
            chunks.append(pcm)
    if not chunks:
        return None
    return np.concatenate(chunks)


# ---------- 串口采集 ----------

class SerialCapture:
    def __init__(self, port, baud=115200):
        self.ser = serial.Serial(port, baud, timeout=0.05)
        self.buf = deque(maxlen=CIRCULAR_BUF_SIZE)
        self.running = True
        self.frame_count = 0      # 总帧数 (持续递增)
        self.saved = {"good": 0, "bad": 0, "noise": 0}
        self.file_idx = {"good": 1, "bad": 1, "noise": 1}

    def read_loop(self):
        """后台线程: 持续读串口, 写入环形缓冲"""
        while self.running:
            try:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception:
                continue
            if not line:
                continue
            if line.startswith("[DATA]"):
                self.buf.append(line)
                self.frame_count += 1

    def save_chunk(self, label, num_frames):
        """
        从环形缓冲中提取最近 num_frames 帧保存为 WAV。
        返回 (路径, PCM时长秒数) 或 None。
        """
        frames = list(self.buf)
        audio = frames_to_audio(frames[-num_frames:])
        if audio is None:
            return None

        folder = {"good": GOOD_DIR, "bad": BAD_DIR, "noise": NOISE_DIR}[label]
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{label}_{self.file_idx[label]:03d}.wav")
        sf.write(path, audio, SAMPLE_RATE)
        self.saved[label] += 1
        self.file_idx[label] += 1
        return path, len(audio) / SAMPLE_RATE


# ---------- 键盘输入 ----------

def keyboard_listener(cmd_queue):
    """后台线程: 读 stdin 命令, 兼容所有终端"""
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            cmd = line.strip().lower()
            if cmd:
                cmd_queue.put(cmd)
        except EOFError:
            break
        except Exception:
            break


# ---------- 串口选择 ----------

def list_com_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("没有检测到串口设备")
        return []
    for i, p in enumerate(ports):
        print(f"  [{i}] {p.device} - {p.description}")
    return ports


def select_com_port():
    ports = list_com_ports()
    if not ports:
        sys.exit(1)
    while True:
        try:
            idx = int(input("\n请选择串口编号: "))
            if 0 <= idx < len(ports):
                return ports[idx].device
        except (ValueError, IndexError):
            print("无效输入")


# ---------- 主程序 ----------

def main():
    print("=" * 60)
    print("  管道敲击音 - 数据采集工具 v2 (持续采集模式)")
    print("  DATA_CAPTURE_MODE=1 编译烧录后运行")
    print("=" * 60)

    port = select_com_port()
    if not port:
        return

    print(f"\n连接 {port} ...")
    cap = SerialCapture(port)
    reader = threading.Thread(target=cap.read_loop, daemon=True)
    reader.start()
    time.sleep(1)

    for d in (GOOD_DIR, BAD_DIR, NOISE_DIR):
        os.makedirs(d, exist_ok=True)

    # 键盘监听线程
    cmd_queue = queue.Queue()
    kb_thread = threading.Thread(target=keyboard_listener, args=(cmd_queue,), daemon=True)
    kb_thread.start()

    # 命令说明
    print("\n" + "-" * 50)
    print("  命令 (输入字母 + 回车)")
    print("    g → 好管道模式     b → 坏管道模式")
    print("    n → 噪音模式       x → 空闲模式")
    print("    q → 退出")
    print("  " + "=" * 23)
    print("  模式切换后自动持续保存，无需额外操作")
    print("-" * 50 + "\n")

    mode = IDLE
    frame_base = cap.frame_count  # 当前段的起始帧号
    last_status = time.time()

    print(f">>> 模式: {MODE_DISP[mode]} | 输入 g/b/n/x/q <<<\n")

    try:
        while cap.running:
            # ---------- 处理命令 ----------
            try:
                cmd = cmd_queue.get_nowait()
            except queue.Empty:
                cmd = None

            if cmd == "q":
                break
            elif cmd == "g" and mode != MODE_GOOD:
                mode = MODE_GOOD
                frame_base = cap.frame_count
                print(f"\n>>> 好管道模式 — 持续保存中 <<<\n")
            elif cmd == "b" and mode != MODE_BAD:
                mode = MODE_BAD
                frame_base = cap.frame_count
                print(f"\n>>> 坏管道模式 — 持续保存中 <<<\n")
            elif cmd == "n" and mode != MODE_NOISE:
                mode = MODE_NOISE
                frame_base = cap.frame_count
                print(f"\n>>> 噪音模式 — 持续保存中 <<<\n")
            elif cmd == "x" and mode != IDLE:
                mode = IDLE
                print(f"\n>>> 空闲模式 — 不保存 <<<\n")

            # ---------- 持续保存 (所有非空闲模式) ----------
            if mode != IDLE:
                elapsed = cap.frame_count - frame_base
                if elapsed >= CHUNK_FRAMES:
                    label = LABEL_MAP[mode]
                    result = cap.save_chunk(label, CHUNK_FRAMES)
                    if result is not None:
                        path, dur = result
                        s = cap.saved
                        print(f"  [{label} #{cap.file_idx[label]-1:03d}] "
                              f"{dur:.2f}s"
                              f" | {os.path.basename(path)}"
                              f"  (好={s['good']:d} 坏={s['bad']:d} 噪音={s['noise']:d})")
                    frame_base = cap.frame_count

            # ---------- 定期状态 ----------
            now = time.time()
            if now - last_status >= 5.0:
                last_status = now
                s = cap.saved
                print(f"  [状态] 帧={cap.frame_count:5d}"
                      f" | 模式={MODE_DISP[mode]:4s}"
                      f" | 已保存 好={s['good']:d}"
                      f" 坏={s['bad']:d}"
                      f" 噪音={s['noise']:d}")

            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\n用户中断")
    finally:
        cap.ser.close()
        total = sum(cap.saved.values())
        print(f"\n{'=' * 60}")
        print(f"  采集结束! 共 {total} 个文件")
        for lbl in ("good", "bad", "noise"):
            print(f"    {MODE_DISP[lbl.upper()]}: {cap.saved[lbl]}")
        if total > 0:
            print(f"\n  重新训练: python train_augmented.py")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
