"""
特征可视化分析脚本
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import *
from src.feature_extractor import extract_all_features, get_feature_names, compute_fft_magnitude, preprocess_audio


def visualize_audio_and_features(audio_path, title=""):
    """
    可视化音频和特征
    """
    # 加载音频
    audio, sr = sf.read(audio_path)
    if len(audio.shape) > 1:
        audio = audio[:, 0]

    # 取一帧进行分析
    frame = audio[:AUDIO_FRAME_LEN]

    # 预处理
    processed = preprocess_audio(frame)

    # FFT
    fft_mag = compute_fft_magnitude(processed)

    # 提取特征
    features = extract_all_features(frame)
    feature_names = get_feature_names()

    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. 原始音频波形
    ax1 = axes[0, 0]
    ax1.plot(frame)
    ax1.set_title(f'{title} - 原始音频波形')
    ax1.set_xlabel('采样点')
    ax1.set_ylabel('幅度')
    ax1.grid(True)

    # 2. 预处理后波形
    ax2 = axes[0, 1]
    ax2.plot(processed)
    ax2.set_title('预处理后波形 (高通滤波+放大)')
    ax2.set_xlabel('采样点')
    ax2.set_ylabel('幅度')
    ax2.grid(True)

    # 3. FFT频谱
    ax3 = axes[1, 0]
    freq = np.arange(len(fft_mag)) * sr / AUDIO_FRAME_LEN
    ax3.plot(freq, fft_mag)
    ax3.set_title('FFT频谱')
    ax3.set_xlabel('频率 (Hz)')
    ax3.set_ylabel('幅度')
    ax3.grid(True)

    # 4. 特征值柱状图
    ax4 = axes[1, 1]
    colors = ['blue'] * TIME_FEAT_DIM + ['green'] * FREQ_FEAT_DIM
    ax4.bar(range(len(features)), features, color=colors)
    ax4.set_title('28维特征值')
    ax4.set_xlabel('特征索引')
    ax4.set_ylabel('特征值')
    ax4.set_xticks(range(len(features)))
    ax4.set_xticklabels([f'{i}' for i in range(len(features))], rotation=45)
    ax4.legend(['时域特征', '频域特征'])
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig(f'output/{title}_analysis.png', dpi=150)
    plt.show()


def compare_good_and_bad():
    """
    对比好管道和坏管道的特征差异
    """
    # 加载一个好管道和一个坏管道样本
    good_files = sorted(os.listdir(GOOD_DIR))
    bad_files = sorted(os.listdir(BAD_DIR))

    if good_files and bad_files:
        good_audio, _ = sf.read(os.path.join(GOOD_DIR, good_files[0]))
        bad_audio, _ = sf.read(os.path.join(BAD_DIR, bad_files[0]))

        if len(good_audio.shape) > 1:
            good_audio = good_audio[:, 0]
        if len(bad_audio.shape) > 1:
            bad_audio = bad_audio[:, 0]

        # 提取特征
        good_features = extract_all_features(good_audio[:AUDIO_FRAME_LEN])
        bad_features = extract_all_features(bad_audio[:AUDIO_FRAME_LEN])

        feature_names = get_feature_names()

        # 创建对比图
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 特征对比
        ax1 = axes[0]
        x = np.arange(len(feature_names))
        width = 0.35
        ax1.bar(x - width/2, good_features, width, label='好管道', color='green')
        ax1.bar(x + width/2, bad_features, width, label='坏管道', color='red')
        ax1.set_xlabel('特征')
        ax1.set_ylabel('特征值')
        ax1.set_title('好管道 vs 坏管道 特征对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(feature_names, rotation=45, ha='right')
        ax1.legend()
        ax1.grid(True)

        # 归一化后的特征对比
        ax2 = axes[1]
        good_norm = good_features / (np.max(np.abs(good_features)) + 1e-10)
        bad_norm = bad_features / (np.max(np.abs(bad_features)) + 1e-10)
        ax2.bar(x - width/2, good_norm, width, label='好管道', color='green')
        ax2.bar(x + width/2, bad_norm, width, label='坏管道', color='red')
        ax2.set_xlabel('特征')
        ax2.set_ylabel('归一化特征值')
        ax2.set_title('归一化特征对比')
        ax2.set_xticks(x)
        ax2.set_xticklabels(feature_names, rotation=45, ha='right')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig('output/feature_comparison.png', dpi=150)
        plt.show()


def visualize_feature_distribution(X, y):
    """
    可视化特征分布
    """
    feature_names = get_feature_names()

    # 选择几个重要特征进行可视化
    important_features = [2, 8, 12, 20]  # 示例：频段能量、总能量、频域能量、频谱质心

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for i, feat_idx in enumerate(important_features):
        ax = axes[i // 2, i % 2]

        good_feat = X[y == 0, feat_idx]
        bad_feat = X[y == 1, feat_idx]

        ax.hist(good_feat, bins=30, alpha=0.5, label='好管道', color='green')
        ax.hist(bad_feat, bins=30, alpha=0.5, label='坏管道', color='red')
        ax.set_xlabel('特征值')
        ax.set_ylabel('频数')
        ax.set_title(f'{feature_names[feat_idx]} 分布')
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.savefig('output/feature_distribution.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 可视化单个音频
    print("可视化分析...")

    good_files = sorted(os.listdir(GOOD_DIR))
    bad_files = sorted(os.listdir(BAD_DIR))

    if good_files:
        visualize_audio_and_features(
            os.path.join(GOOD_DIR, good_files[0]),
            "好管道"
        )

    if bad_files:
        visualize_audio_and_features(
            os.path.join(BAD_DIR, bad_files[0]),
            "坏管道"
        )

    # 对比分析
    compare_good_and_bad()