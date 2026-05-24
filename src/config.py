"""
配置参数
"""

# ===== 音频参数 =====
AUDIO_SAMPLE_RATE = 8000     # 采样率（根据实际数据调整）
AUDIO_FRAME_LEN = 256        # 帧长度（与嵌入式一致）
AUDIO_HPF_ALPHA = 0.95       # 高通滤波系数
AUDIO_AMPLIFY_GAIN = 2       # 信号放大倍数

# ===== 特征参数 =====
TIME_FEAT_DIM = 12           # 时域特征维度
FREQ_FEAT_DIM = 16           # 频域特征维度
TOTAL_FEAT_DIM = 28          # 总特征维度

# FFT参数
FFT_LEN = 256                # FFT长度
FFT_FREQ_BINS = 8            # 频段数量

# 高能计数参数
HIGH_ENERGY_RATIO = 10.0     # 高能阈值倍数

# ===== 模型参数 =====
RF_N_TREES = 30              # 随机森林树数量 (平衡准确率与Flash占用)
RF_MAX_DEPTH = 12            # 最大深度
RF_MIN_SAMPLES_LEAF = 2      # 叶节点最小样本数
RF_MIN_SAMPLES_SPLIT = 4     # 分裂最小样本数

# ===== 数据路径 =====
DATA_DIR = "data"
GOOD_DIR = "data/good"
BAD_DIR = "data/bad"
NOISE_DIR = "data/zaoyin"

OUTPUT_DIR = "output"
MODEL_FILE = "output/rf_model_v2.h"
REPORT_FILE = "output/training_report.txt"

# ===== 训练参数 =====
TEST_SIZE = 0.2              # 测试集比例
CV_FOLDS = 5                 # 交叉验证折数
RANDOM_STATE = 42            # 随机种子

# ===== 帧采样参数 =====
FRAME_HOP = 256              # 帧间隔（256=不重叠，128=50%重叠）
MAX_FRAMES_PER_FILE = 500    # 每个文件最大帧数（防止数据不平衡）