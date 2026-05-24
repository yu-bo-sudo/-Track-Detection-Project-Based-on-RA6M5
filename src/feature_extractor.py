"""
特征提取模块 - FFT版（与嵌入式 hal_entry.c 一致）
提取时域12维 + 频域16维 = 28维特征
频域特征基于真实FFT幅度谱计算，与CMSIS-DSP版本对齐
"""

import numpy as np

# 导入配置
try:
    from .config import *
except ImportError:
    from config import *


def high_pass_filter(audio, alpha=0.95):
    """
    高通滤波器：去除低频稳态噪音
    y[n] = alpha * y[n-1] + alpha * (x[n] - x[n-1])
    """
    filtered = np.zeros_like(audio, dtype=np.float32)
    prev_out = 0.0
    prev_in = audio[0]

    for i in range(len(audio)):
        curr = audio[i]
        filtered[i] = alpha * prev_out + alpha * (curr - prev_in)
        prev_out = filtered[i]
        prev_in = curr

    return filtered


def amplify_signal(audio, gain=2):
    """信号放大"""
    return audio * gain


def compute_fft_magnitude(audio):
    """
    计算FFT幅度谱 - 使用汉宁窗，与嵌入式CMSIS-DSP版本对齐

    Args:
        audio: 输入音频数据 (256点)

    Returns:
        magnitude: FFT幅度谱 (128点, 对应0~4000Hz)
    """
    # 应用汉宁窗，减少频谱泄漏
    window = np.hanning(len(audio))
    windowed = audio * window

    fft_out = np.fft.rfft(windowed, n=FFT_LEN)
    # 取前128个bin（排除Nyquist bin，与arm_cmplx_mag_f32(FFT_SIZE/2)对齐）
    magnitude = np.abs(fft_out[:FFT_LEN // 2])
    return magnitude


def preprocess_audio(audio):
    """
    音频预处理：高通滤波 + 放大
    """
    filtered = high_pass_filter(audio, AUDIO_HPF_ALPHA)
    amplified = amplify_signal(filtered, AUDIO_AMPLIFY_GAIN)
    return amplified


def extract_time_features(audio):
    """
    提取时域特征 (12维) - 与嵌入式代码完全一致

    特征0-7: 8个分段能量
    特征8: 总能量
    特征9: 平均绝对值
    特征10: 差分和
    特征11: 高能计数点
    """
    features = []
    frame_len = len(audio)

    # 特征0-7: 8个分段能量
    segment_len = frame_len // 8
    for i in range(8):
        start = i * segment_len
        end = start + segment_len
        energy = np.sum(audio[start:end] ** 2)
        features.append(float(energy))

    # 特征8: 总能量
    total_energy = np.sum(audio ** 2)
    features.append(float(total_energy))

    # 特征9: 平均绝对值
    mean_abs = np.mean(np.abs(audio))
    features.append(float(mean_abs))

    # 特征10: 差分和
    diff_sum = np.sum(np.abs(np.diff(audio)))
    features.append(float(diff_sum))

    # 特征11: 高能计数点
    threshold = mean_abs * HIGH_ENERGY_RATIO
    high_cnt = np.sum(np.abs(audio) > threshold)
    features.append(float(high_cnt))

    return np.array(features)


def extract_freq_features(audio):
    """
    提取频域特征 (16维) - 使用真实FFT，与嵌入式hal_entry.c的CMSIS-DSP版本对齐

    特征0-7:  8个频段能量（FFT幅度谱分段）
    特征8:   频谱质心 (Spectral Centroid)
    特征9:   频谱带宽 (Spectral Bandwidth)
    特征10:  频谱滚降点 (Spectral Rolloff, 85%)
    特征11:  频谱平坦度 (Spectral Flatness)
    特征12:  低频/高频能量比
    特征13:  峰值频率索引
    特征14:  峰值幅度
    特征15:  频谱熵 (Spectral Entropy)
    """
    features = []

    # 计算FFT幅度谱
    magnitude = compute_fft_magnitude(audio)
    n_bins = len(magnitude)  # 128 bins
    mag_sum = np.sum(magnitude)

    # 特征0-7: 8个频段能量
    bin_len = n_bins // 8  # 16 bins per band
    for i in range(8):
        start = i * bin_len
        end = start + bin_len
        energy = np.sum(magnitude[start:end] ** 2)
        features.append(float(energy))

    if mag_sum < 1e-10:
        # 无有效信号，填充0
        features.extend([0.0] * 8)
        return np.array(features)

    # 特征8: 频谱质心
    bin_indices = np.arange(n_bins)
    centroid = np.sum(bin_indices * magnitude) / mag_sum
    features.append(float(centroid))

    # 特征9: 频谱带宽
    variance = np.sum(magnitude * (bin_indices - centroid) ** 2)
    bandwidth = np.sqrt(variance / mag_sum)
    features.append(float(bandwidth))

    # 特征10: 频谱滚降点 (85%能量)
    cumsum = np.cumsum(magnitude)
    threshold = 0.85 * mag_sum
    rolloff = np.searchsorted(cumsum, threshold)
    features.append(float(rolloff))

    # 特征11: 频谱平坦度 (几何平均 / 算术平均)
    arith_mean = mag_sum / n_bins
    # 只对非零值计算对数
    nonzero_mag = magnitude[magnitude > 1e-10]
    if len(nonzero_mag) > 0:
        log_sum = np.sum(np.log(nonzero_mag))
        geo_mean = np.exp(log_sum / n_bins)
        flatness = geo_mean / arith_mean
    else:
        flatness = 0.0
    features.append(float(flatness))

    # 特征12: 低频/高频能量比
    low_end = n_bins // 8          # 前16个bin (0~500Hz)
    high_start = 3 * n_bins // 8   # 从第48个bin开始 (1500~4000Hz)
    low_energy = np.sum(magnitude[:low_end])
    high_energy = np.sum(magnitude[high_start:])
    features.append(float(low_energy / (high_energy + 1e-10)))

    # 特征13: 峰值频率索引
    peak_idx = np.argmax(magnitude)
    features.append(float(peak_idx))

    # 特征14: 峰值幅度
    features.append(float(magnitude[peak_idx]))

    # 特征15: 频谱熵
    prob = magnitude / mag_sum
    prob = prob[prob > 1e-10]
    entropy = -np.sum(prob * np.log(prob))
    features.append(float(entropy))

    return np.array(features)


def extract_all_features(audio):
    """
    提取完整28维特征（时域 + 频域）

    Args:
        audio: 原始音频数据 (256点)

    Returns:
        features: 28维特征数组
    """
    # 预处理
    processed = preprocess_audio(audio)

    # 时域特征 (12维)
    time_features = extract_time_features(processed)

    # 频域特征 (16维) - 简化版
    freq_features = extract_freq_features(processed)

    # 合并
    all_features = np.concatenate([time_features, freq_features])

    return all_features


def extract_features_from_frames(audio, frame_len=256):
    """
    从长音频中提取多帧特征

    Args:
        audio: 长音频数据
        frame_len: 帧长度

    Returns:
        features_list: 特征列表
    """
    features_list = []

    num_frames = len(audio) // frame_len

    for i in range(num_frames):
        start = i * frame_len
        end = start + frame_len
        frame = audio[start:end]

        features = extract_all_features(frame)
        features_list.append(features)

    return np.array(features_list)


def get_feature_names():
    """
    获取特征名称列表
    """
    time_names = [
        "时域能量0", "时域能量1", "时域能量2", "时域能量3",
        "时域能量4", "时域能量5", "时域能量6", "时域能量7",
        "总能量", "平均幅度", "差分和", "高能计数"
    ]

    freq_names = [
        "频段能量0", "频段能量1", "频段能量2", "频段能量3",
        "频段能量4", "频段能量5", "频段能量6", "频段能量7",
        "频谱质心", "频谱带宽", "滚降点", "平坦度",
        "低高频比", "峰值频率", "峰值高度", "频谱熵"
    ]

    return time_names + freq_names