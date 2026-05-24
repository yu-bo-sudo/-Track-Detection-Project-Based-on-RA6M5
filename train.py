"""
主训练脚本
"""

import os
import sys
import numpy as np
import soundfile as sf

# 添加src目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import *
from src.feature_extractor import extract_all_features, extract_features_from_frames, get_feature_names
from src.model_trainer import ModelTrainer
from src.model_exporter import ModelExporter


def load_audio_files(directory):
    """
    加载目录下的所有音频文件

    Args:
        directory: 目录路径

    Returns:
        audio_list: 音频数据列表
    """
    audio_list = []

    if not os.path.exists(directory):
        print(f"警告: 目录不存在 {directory}")
        return audio_list

    files = sorted(os.listdir(directory))

    for filename in files:
        if filename.endswith('.wav') or filename.endswith('.pcm'):
            filepath = os.path.join(directory, filename)
            try:
                # 读取音频
                audio, sr = sf.read(filepath)

                # 如果是多声道，取单声道
                if len(audio.shape) > 1:
                    audio = audio[:, 0]

                # 重采样到目标采样率（如果需要）
                if sr != AUDIO_SAMPLE_RATE:
                    print(f"警告: {filename} 采样率 {sr} != 目标 {AUDIO_SAMPLE_RATE}")
                    # 这里可以添加重采样代码

                audio_list.append(audio)
                print(f"加载: {filename} ({len(audio)} 样本)")

            except Exception as e:
                print(f"错误: 无法读取 {filename}: {e}")

    return audio_list


def extract_features_from_audio_list(audio_list, label):
    """
    从音频列表提取特征

    Args:
        audio_list: 音频数据列表
        label: 标签 (0=好管道, 1=坏管道, 2=未知/噪音)

    Returns:
        X: 特征矩阵
        y: 标签数组
    """
    X = []
    y = []

    for audio in audio_list:
        # 如果音频长度大于一帧，提取多帧特征
        if len(audio) >= AUDIO_FRAME_LEN:
            # 使用帧间隔采样
            num_frames = (len(audio) - AUDIO_FRAME_LEN) // FRAME_HOP + 1

            # 限制每个文件的最大帧数
            if num_frames > MAX_FRAMES_PER_FILE:
                # 随机采样
                indices = np.random.choice(num_frames, MAX_FRAMES_PER_FILE, replace=False)
                indices = sorted(indices)
            else:
                indices = range(num_frames)

            for idx in indices:
                start = idx * FRAME_HOP
                end = start + AUDIO_FRAME_LEN
                frame = audio[start:end]

                # 提取特征
                features = extract_all_features(frame)
                X.append(features)
                y.append(label)
        else:
            # 如果音频长度不足一帧，跳过
            print(f"警告: 音频长度不足 {AUDIO_FRAME_LEN}")

    return np.array(X), np.array(y)


def main():
    """
    主训练流程 - 三分类（好管道、坏管道、未知/噪音）
    """
    print("=" * 50)
    print("管道敲击音识别模型训练 (三分类)")
    print("=" * 50)

    # ===== 1. 加载数据 =====
    print("\n[步骤1] 加载音频数据...")

    good_audio = load_audio_files(GOOD_DIR)
    bad_audio = load_audio_files(BAD_DIR)
    noise_audio = load_audio_files(NOISE_DIR)

    print(f"\n好管道音频数: {len(good_audio)}")
    print(f"坏管道音频数: {len(bad_audio)}")
    print(f"噪音/未知音频数: {len(noise_audio)}")

    # ===== 2. 提取特征 =====
    print("\n[步骤2] 提取特征...")

    X_good, y_good = extract_features_from_audio_list(good_audio, 0)
    X_bad, y_bad = extract_features_from_audio_list(bad_audio, 1)
    X_noise, y_noise = extract_features_from_audio_list(noise_audio, 2)

    print(f"好管道特征样本数: {len(X_good)}")
    print(f"坏管道特征样本数: {len(X_bad)}")
    print(f"噪音特征样本数: {len(X_noise)}")

    # 合并数据
    X = np.concatenate([X_good, X_bad, X_noise])
    y = np.concatenate([y_good, y_bad, y_noise])

    print(f"总样本数: {len(X)}")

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

    # 创建输出目录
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

    # 保存Python模型（用于后续分析）
    trainer.save_model(os.path.join(OUTPUT_DIR, "rf_model.pkl"))

    print("\n" + "=" * 50)
    print("训练完成!")
    print(f"模型文件: {MODEL_FILE}")
    print(f"报告文件: {REPORT_FILE}")
    print("=" * 50)

    return accuracy


if __name__ == "__main__":
    main()