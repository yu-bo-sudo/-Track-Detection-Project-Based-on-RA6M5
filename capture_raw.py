"""
原始ADC数据采集工具 v2 — 二进制流式录制

MCU 以 460800 波特率连续发送二进制帧:
  0xAA 0x55 + 256×uint16 LE (514 字节/帧)

用法:
  1. hal_entry.c 中 DATA_CAPTURE_MODE=1，编译烧录
  2. python capture_raw.py
  3. 选串口 → 输入 g/b/n 开始录制 → 敲击 → 回车停止 → 下一个
  4. 全部录完后: python analyze_raw.py

输出: data_raw/raw_{label}_{timestamp}.csv
      (格式与之前相同，兼容 analyze_raw.py)

依赖: pip install pyserial
"""

import serial
import serial.tools.list_ports
import os
import threading
import sys
import time
import queue
import struct
from datetime import datetime

SAMPLE_RATE = 8000
FRAME_SIZE = 256
DATA_DIR = "data_raw"
BAUD = 230400
LABEL_MAP = {"g": "good", "b": "bad", "n": "noise"}
BINARY_FRAME_BYTES = 2 + FRAME_SIZE * 2  # sync(2) + 256*uint16(512)


# ========== 串口 ==========

def list_ports():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("没有检测到串口设备")
        return []
    for i, p in enumerate(ports):
        print(f"  [{i}] {p.device} - {p.description}")
    return ports


def select_port():
    ports = list_ports()
    if not ports:
        sys.exit(1)
    while True:
        try:
            idx = int(input("\n请选择串口编号: "))
            if 0 <= idx < len(ports):
                return ports[idx].device
        except (ValueError, IndexError):
            print("无效输入")


# ========== 二进制帧解析 ==========

def parse_binary_frames(data, buf):
    """
    从字节串中提取所有完整二进制帧。
    返回 (values_list, remaining_buffer)
    values_list: [(counter, [256 ADC values]), ...]
    """
    buf += data
    frames = []

    while True:
        # 找同步头 0xAA 0x55
        idx = buf.find(b'\xaa\x55')
        if idx < 0:
            # 没有同步头，裁剪缓冲区防止无限增长
            if len(buf) > BINARY_FRAME_BYTES * 4:
                buf = buf[-BINARY_FRAME_BYTES:]
            break

        # 检查是否有完整的一帧
        end = idx + BINARY_FRAME_BYTES
        if len(buf) < end:
            break

        # 提取帧
        frame_bytes = buf[idx:end]
        buf = buf[end:]

        # 解析: 2 sync + 256*uint16 LE
        values = struct.unpack('<' + 'H' * FRAME_SIZE, frame_bytes[2:])
        frames.append(values)

    return frames, buf


# ========== 录制器 ==========

class RawRecorder:
    def __init__(self, port):
        self.ser = serial.Serial(port, BAUD, timeout=0.01)
        self.running = True

        # 二进制解析
        self.buf = b""
        self.byte_count = 0
        self.frame_count = 0

        # 录制状态
        self.recording = False
        self.label = None
        self.recorded_frames = []  # 当前录制累积的帧
        self.files_saved = {"good": 0, "bad": 0, "noise": 0}

    def read_loop(self):
        """后台线程: 持续读串口 + 解析二进制帧"""
        while self.running:
            try:
                data = self.ser.read(4096)
            except Exception:
                continue
            if not data:
                time.sleep(0.005)
                continue

            self.byte_count += len(data)
            frames, self.buf = parse_binary_frames(data, self.buf)
            for vals in frames:
                self.frame_count += 1
                if self.recording:
                    self.recorded_frames.append(vals)

    def start(self, label):
        """开始录制"""
        self.recorded_frames = []
        self.label = label
        self.recording = True
        print(f"\n  ▶ 录制 {label} ... (敲完按回车停止)")

    def stop(self):
        """停止录制并保存 CSV"""
        if not self.recording:
            return None
        self.recording = False
        n = len(self.recorded_frames)
        if n == 0:
            print("  ⚠ 没有数据，未保存")
            return None

        os.makedirs(DATA_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"raw_{self.label}_{ts}.csv"
        path = os.path.join(DATA_DIR, name)
        dur_s = n * FRAME_SIZE / SAMPLE_RATE

        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# label={self.label}\n")
            f.write(f"# sample_rate={SAMPLE_RATE}\n")
            f.write(f"# frame_size={FRAME_SIZE}\n")
            f.write(f"# frames={n}\n")
            f.write(f"# duration_s={dur_s:.2f}\n")
            f.write(f"# recorded={datetime.now().isoformat()}\n")
            for vals in self.recorded_frames:
                line = "[DATA]" + ",".join(str(v) for v in vals)
                f.write(line + "\n")

        self.files_saved[self.label] += 1
        print(f"\n  ✓ 已保存 {name}  ({n}帧, {dur_s:.1f}s)")
        return path


# ========== 键盘监听 ==========

def keyboard_listener(cmd_queue):
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            cmd = line.strip().lower()
            if cmd or cmd == "":
                cmd_queue.put(cmd)
        except EOFError:
            break
        except Exception:
            break


# ========== 主程序 ==========

def main():
    print("=" * 60)
    print("  原始ADC数据采集工具 v2 (二进制流式)")
    print(f"  波特率 {BAUD}, 连续采集, 每帧 {FRAME_SIZE} 采样点")
    print("  DATA_CAPTURE_MODE=1 编译烧录后运行")
    print("=" * 60)

    port = select_port()
    if not port:
        return

    print(f"\n连接 {port} @ {BAUD} baud ...")
    rec = RawRecorder(port)
    reader = threading.Thread(target=rec.read_loop, daemon=True)
    reader.start()

    print("  等待 MCU 启动并切换波特率...")
    time.sleep(3)  # 等 MCU 完成波特率切换

    cmd_queue = queue.Queue()
    kb = threading.Thread(target=keyboard_listener, args=(cmd_queue,), daemon=True)
    kb.start()

    print("\n" + "-" * 50)
    print("  命令 (输入字母 + 回车):")
    print("    g → 录制好管道    b → 录制坏管道")
    print("    n → 录制噪音      回车 → 停止当前录制")
    print("    q → 退出")
    print("-" * 50 + "\n")

    last_status = time.time()

    try:
        while rec.running:
            # --- 处理命令 ---
            try:
                cmd = cmd_queue.get_nowait()
            except queue.Empty:
                cmd = None

            if cmd == "q":
                if rec.recording:
                    rec.stop()
                break

            if cmd == "" and rec.recording:
                rec.stop()
                print("  (输入 g/b/n 开始下一次录制)")
                continue

            if cmd in ("g", "b", "n") and not rec.recording:
                rec.start(LABEL_MAP[cmd])

            # --- 状态输出 ---
            now = time.time()
            if now - last_status >= 2.0:
                last_status = now
                if rec.recording:
                    n = len(rec.recorded_frames)
                    dur = n * FRAME_SIZE / SAMPLE_RATE
                    print(f"  [{rec.label}] 已录制 {n}帧 ({dur:.1f}s)  — 回车停止")
                else:
                    print(f"  [待命] 接收={rec.byte_count:6d}字节 帧={rec.frame_count:4d}  | 输入 g/b/n 开始 | q 退出")

            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n")
    finally:
        rec.ser.close()
        s = rec.files_saved
        total = sum(s.values())
        print(f"\n{'=' * 60}")
        print(f"  录制结束, 共 {total} 个文件")
        for label in ("good", "bad", "noise"):
            if s[label]:
                print(f"    {label}: {s[label]} 个")
        if total:
            print(f"\n  后续分析: python analyze_raw.py")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
