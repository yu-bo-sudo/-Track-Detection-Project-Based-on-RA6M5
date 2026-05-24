"""
测试脚本 - 验证特征提取和模型推理
"""

import os
import sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.feature_extractor import extract_all_features, get_feature_names
from src.config import *


def test_feature_extraction():
    """测试特征提取"""
    print("=" * 50)
    print("测试特征提取")
    print("=" * 50)

    # 生成测试信号
    t = np.linspace(0, 1, AUDIO_FRAME_LEN)

    # 测试1: 正弦波
    print("\n[测试1] 正弦波信号")
    sine_wave = np.sin(2 * np.pi * 440 * t) * 10000
    features = extract_all_features(sine_wave.astype(np.int16))
    print(f"特征维度: {len(features)}")
    print(f"特征值范围: [{features.min():.2f}, {features.max():.2f}]")

    # 测试2: 脉冲信号
    print("\n[测试2] 脉冲信号")
    impulse = np.zeros(AUDIO_FRAME_LEN)
    impulse[64:80] = 30000  # 模拟敲击
    features = extract_all_features(impulse.astype(np.int16))
    print(f"特征维度: {len(features)}")
    print(f"特征值范围: [{features.min():.2f}, {features.max():.2f}]")

    # 测试3: 随机噪声
    print("\n[测试3] 随机噪声")
    noise = np.random.randn(AUDIO_FRAME_LEN) * 5000
    features = extract_all_features(noise.astype(np.int16))
    print(f"特征维度: {len(features)}")
    print(f"特征值范围: [{features.min():.2f}, {features.max():.2f}]")

    print("\n特征提取测试通过!")


def test_real_audio():
    """测试真实音频"""
    print("\n" + "=" * 50)
    print("测试真实音频")
    print("=" * 50)

    # 加载好管道音频
    good_files = sorted(os.listdir(GOOD_DIR))
    if good_files:
        filepath = os.path.join(GOOD_DIR, good_files[0])
        audio, sr = sf.read(filepath)
        if len(audio.shape) > 1:
            audio = audio[:, 0]

        print(f"\n好管道音频: {good_files[0]}")
        print(f"采样率: {sr}")
        print(f"长度: {len(audio)} 样本")

        # 提取特征
        frame = audio[:AUDIO_FRAME_LEN]
        features = extract_all_features(frame)

        print("\n28维特征值:")
        feature_names = get_feature_names()
        for i, (name, val) in enumerate(zip(feature_names, features)):
            print(f"  {i:2d}. {name}: {val:.4f}")

    # 加载坏管道音频
    bad_files = sorted(os.listdir(BAD_DIR))
    if bad_files:
        filepath = os.path.join(BAD_DIR, bad_files[0])
        audio, sr = sf.read(filepath)
        if len(audio.shape) > 1:
            audio = audio[:, 0]

        print(f"\n坏管道音频: {bad_files[0]}")
        print(f"采样率: {sr}")
        print(f"长度: {len(audio)} 样本")

        # 提取特征
        frame = audio[:AUDIO_FRAME_LEN]
        features = extract_all_features(frame)

        print("\n28维特征值:")
        for i, (name, val) in enumerate(zip(feature_names, features)):
            print(f"  {i:2d}. {name}: {val:.4f}")


def test_model_inference():
    """测试模型推理（如果模型已训练）"""
    print("\n" + "=" * 50)
    print("测试模型推理")
    print("=" * 50)

    model_path = os.path.join(OUTPUT_DIR, "rf_model.pkl")

    if not os.path.exists(model_path):
        print("模型文件不存在，请先运行 train.py 训练模型")
        return

    import joblib

    # 加载模型
    model_data = joblib.load(model_path)
    model = model_data['model']
    scaler = model_data['scaler']

    # 加载测试音频
    good_files = sorted(os.listdir(GOOD_DIR))
    if good_files:
        filepath = os.path.join(GOOD_DIR, good_files[0])
        audio, sr = sf.read(filepath)
        if len(audio.shape) > 1:
            audio = audio[:, 0]

        frame = audio[:AUDIO_FRAME_LEN]
        features = extract_all_features(frame)
        features_norm = scaler.transform([features])

        pred = model.predict(features_norm)[0]
        proba = model.predict_proba(features_norm)[0]

        print(f"\n好管道音频预测:")
        print(f"  预测类别: {'好管道' if pred == 0 else '坏管道'}")
        print(f"  置信度: 好管道={proba[0]:.2%}, 坏管道={proba[1]:.2%}")

    bad_files = sorted(os.listdir(BAD_DIR))
    if bad_files:
        filepath = os.path.join(BAD_DIR, bad_files[0])
        audio, sr = sf.read(filepath)
        if len(audio.shape) > 1:
            audio = audio[:, 0]

        frame = audio[:AUDIO_FRAME_LEN]
        features = extract_all_features(frame)
        features_norm = scaler.transform([features])

        pred = model.predict(features_norm)[0]
        proba = model.predict_proba(features_norm)[0]

        print(f"\n坏管道音频预测:")
        print(f"  预测类别: {'好管道' if pred == 0 else '坏管道'}")
        print(f"  置信度: 好管道={proba[0]:.2%}, 坏管道={proba[1]:.2%}")


if __name__ == "__main__":
    test_feature_extraction()
    test_real_audio()
    test_model_inference()

    print("\n" + "=" * 50)
    print("所有测试完成!")
    print("=" * 50)