"""
带数据增强的训练脚本
通过在敲击音频中添加不同强度的噪音来增强模型鲁棒性
"""

import os
import sys
import numpy as np
import soundfile as sf

# 添加src目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import *
from src.feature_extractor import extract_all_features, get_feature_names
from src.model_trainer import ModelTrainer
from src.model_exporter import ModelExporter


def load_audio_files(directory):
    """加载目录下的所有音频文件"""
    audio_list = []

    if not os.path.exists(directory):
        print(f"警告: 目录不存在 {directory}")
        return audio_list

    files = sorted(os.listdir(directory))

    for filename in files:
        if filename.endswith('.wav') or filename.endswith('.pcm'):
            filepath = os.path.join(directory, filename)
            try:
                audio, sr = sf.read(filepath)

                if len(audio.shape) > 1:
                    audio = audio[:, 0]

                if sr != AUDIO_SAMPLE_RATE:
                    print(f"警告: {filename} 采样率 {sr} != 目标 {AUDIO_SAMPLE_RATE}")

                audio_list.append(audio)
                print(f"加载: {filename} ({len(audio)} 样本)")

            except Exception as e:
                print(f"错误: 无法读取 {filename}: {e}")

    return audio_list


def load_noise_samples(directory, max_samples=10):
    """加载噪音样本用于数据增强"""
    noise_list = load_audio_files(directory)
    if len(noise_list) > max_samples:
        noise_list = noise_list[:max_samples]
    return noise_list


def add_noise(audio, noise, snr_db):
    """
    在音频中添加噪音

    Args:
        audio: 原始音频
        noise: 噪音样本
        snr_db: 信噪比(dB)，值越小噪音越强

    Returns:
        带噪音的音频
    """
    # 如果噪音比音频短，循环拼接
    if len(noise) < len(audio):
        repeat_count = (len(audio) // len(noise)) + 1
        noise = np.tile(noise, repeat_count)

    # 截取与音频等长的噪音
    noise = noise[:len(audio)]

    # 计算信号和噪音的功率
    signal_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)

    # 防止除零
    if noise_power < 1e-10:
        return audio.copy()

    # 根据SNR计算噪音缩放因子
    snr_linear = 10 ** (snr_db / 10)
    noise_scale = np.sqrt(signal_power / (noise_power * snr_linear))

    # 添加噪音
    noisy_audio = audio + noise_scale * noise

    # 归一化防止削波
    max_val = np.max(np.abs(noisy_audio))
    if max_val > 0.99:
        noisy_audio = noisy_audio / max_val * 0.95

    return noisy_audio


def extract_features_with_augmentation(audio_list, noise_list, label,
                                        snr_levels=[20, 15, 10, 5, 0]):
    """
    提取特征并进行数据增强

    Args:
        audio_list: 音频数据列表
        noise_list: 噪音样本列表
        label: 标签
        snr_levels: 信噪比列表(dB)，值越小噪音越强

    Returns:
        X: 特征矩阵
        y: 标签数组
    """
    X = []
    y = []

    for audio in audio_list:
        if len(audio) < AUDIO_FRAME_LEN:
            print(f"警告: 音频长度不足 {AUDIO_FRAME_LEN}")
            continue

        # 1. 原始音频（无增强）
        num_frames = (len(audio) - AUDIO_FRAME_LEN) // FRAME_HOP + 1
        if num_frames > MAX_FRAMES_PER_FILE:
            indices = np.random.choice(num_frames, MAX_FRAMES_PER_FILE, replace=False)
            indices = sorted(indices)
        else:
            indices = range(num_frames)

        for idx in indices:
            start = idx * FRAME_HOP
            end = start + AUDIO_FRAME_LEN
            frame = audio[start:end]

            features = extract_all_features(frame)
            X.append(features)
            y.append(label)

        # 2. 数据增强：添加不同强度的噪音
        if noise_list and len(noise_list) > 0:
            for snr in snr_levels:
                # 随机选择一个噪音样本
                noise_idx = np.random.randint(0, len(noise_list))
                noise = noise_list[noise_idx]

                # 添加噪音
                augmented_audio = add_noise(audio, noise, snr)

                # 提取增强后的特征
                for idx in indices:
                    start = idx * FRAME_HOP
                    end = start + AUDIO_FRAME_LEN
                    frame = augmented_audio[start:end]

                    features = extract_all_features(frame)
                    X.append(features)
                    y.append(label)

    return np.array(X), np.array(y)


def extract_features_no_augment(audio_list, label):
    """提取特征（不增强）"""
    X = []
    y = []

    for audio in audio_list:
        if len(audio) < AUDIO_FRAME_LEN:
            continue

        num_frames = (len(audio) - AUDIO_FRAME_LEN) // FRAME_HOP + 1
        if num_frames > MAX_FRAMES_PER_FILE:
            indices = np.random.choice(num_frames, MAX_FRAMES_PER_FILE, replace=False)
            indices = sorted(indices)
        else:
            indices = range(num_frames)

        for idx in indices:
            start = idx * FRAME_HOP
            end = start + AUDIO_FRAME_LEN
            frame = audio[start:end]

            features = extract_all_features(frame)
            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)


def main():
    """
    主训练流程 - 带数据增强的三分类
    """
    print("=" * 60)
    print("管道敲击音识别模型训练 (三分类 + 数据增强)")
    print("=" * 60)

    # ===== 1. 加载数据 =====
    print("\n[步骤1] 加载音频数据...")

    good_audio = load_audio_files(GOOD_DIR)
    bad_audio = load_audio_files(BAD_DIR)
    noise_audio = load_audio_files(NOISE_DIR)

    print(f"\n好管道音频数: {len(good_audio)}")
    print(f"坏管道音频数: {len(bad_audio)}")
    print(f"噪音音频数: {len(noise_audio)}")

    # ===== 2. 数据增强 =====
    print("\n[步骤2] 数据增强...")

    # 信噪比设置：20dB(轻微噪音) -> 0dB(强噪音)
    snr_levels = [20, 15, 10, 5, 0]
    print(f"增强信噪比: {snr_levels} dB")
    print(f"每个样本增强 {len(snr_levels)} 个变体")

    # 好管道 + 噪音增强
    print("\n处理好管道音频...")
    X_good, y_good = extract_features_with_augmentation(
        good_audio, noise_audio, 0, snr_levels
    )

    # 坏管道 + 噪音增强
    print("处理坏管道音频...")
    X_bad, y_bad = extract_features_with_augmentation(
        bad_audio, noise_audio, 1, snr_levels
    )

    # 噪音（不增强）
    print("处理噪音音频...")
    X_noise, y_noise = extract_features_no_augment(noise_audio, 2)

    print(f"\n好管道特征样本数: {len(X_good)} (原始 + 增强)")
    print(f"坏管道特征样本数: {len(X_bad)} (原始 + 增强)")
    print(f"噪音特征样本数: {len(X_noise)}")

    # 合并数据
    X = np.concatenate([X_good, X_bad, X_noise])
    y = np.concatenate([y_good, y_bad, y_noise])

    print(f"总样本数: {len(X)}")

    # 打乱数据
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    # ===== 3. 训练模型 =====
    print("\n[步骤3] 训练模型...")

    trainer = ModelTrainer()
    trainer.prepare_data(X, y)
    trainer.train()

    # ===== 4. 交叉验证 =====
    print("\n[步骤4] 交叉验证...")
    trainer.cross_validate()

    # ===== 5. 评估模型 =====
    print("\n[步骤5] 评估模型...")
    accuracy, cm = trainer.evaluate()

    # ===== 6. 特征重要性 =====
    print("\n[步骤6] 分析特征重要性...")
    feature_names = get_feature_names()
    importance = trainer.get_feature_importance(feature_names)

    # ===== 7. 导出模型 =====
    print("\n[步骤7] 导出模型...")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    exporter = ModelExporter(
        trainer.model,
        trainer.feature_mean,
        trainer.feature_std
    )

    # 导出C代码
    exporter.export_to_c(MODEL_FILE)

    # 导出训练报告
    exporter.export_training_report(
        REPORT_FILE,
        accuracy,
        cm,
        importance,
        feature_names
    )

    # 保存Python模型
    trainer.save_model(os.path.join(OUTPUT_DIR, "rf_model_augmented.pkl"))

    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"模型文件: {MODEL_FILE}")
    print(f"报告文件: {REPORT_FILE}")
    print("=" * 60)

    return accuracy


if __name__ == "__main__":
    main()
