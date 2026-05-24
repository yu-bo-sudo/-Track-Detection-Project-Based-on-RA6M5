"""
模型导出模块
将训练好的随机森林导出为C代码
"""

import numpy as np
import os

# 导入配置
try:
    from .config import *
except ImportError:
    from config import *


class ModelExporter:
    """模型导出器"""

    def __init__(self, model, feature_mean, feature_std):
        self.model = model
        self.feature_mean = feature_mean
        self.feature_std = feature_std

    def export_to_c(self, filepath):
        """
        导出为C代码头文件

        Args:
            filepath: 输出文件路径
        """
        # 确保输出目录存在
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'w', encoding='utf-8') as f:
            self._write_header(f)
            self._write_config(f)
            self._write_normalization_params(f)
            self._write_node_struct(f)
            self._write_tree_nodes(f)
            self._write_tree_offsets(f)
            self._write_functions(f)
            self._write_footer(f)

        print(f"模型已导出: {filepath}")

    def _write_header(self, f):
        """写入文件头"""
        f.write("/*\n")
        f.write(" * 管道敲击音识别模型 - 随机森林\n")
        f.write(" * 特征维度: 28维 (时域12维 + 频域16维)\n")
        f.write(" * 自动生成，请勿手动修改\n")
        f.write(" */\n\n")
        f.write("#ifndef RF_MODEL_V2_H\n")
        f.write("#define RF_MODEL_V2_H\n\n")

    def _write_config(self, f):
        """写入配置参数"""
        n_classes = len(self.model.classes_)
        f.write("#include <stdint.h>\n\n")
        f.write("/* ===== 模型配置 ===== */\n")
        f.write(f"#define FEAT_DIM_V2    {TOTAL_FEAT_DIM}\n")
        f.write(f"#define N_TREES_V2     {self.model.n_estimators}\n")
        f.write(f"#define N_CLASSES      {n_classes}\n\n")

    def _write_normalization_params(self, f):
        """写入归一化参数"""
        f.write("/* ===== 归一化参数 ===== */\n")
        f.write("/* 特征均值 */\n")
        f.write("const float feature_mean_v2[FEAT_DIM_V2] = {\n")

        # 格式化输出
        for i in range(len(self.feature_mean)):
            if i % 4 == 0:
                f.write("    ")
            f.write(f"{self.feature_mean[i]:.6f}f")
            if i < len(self.feature_mean) - 1:
                f.write(", ")
            if i % 4 == 3 or i == len(self.feature_mean) - 1:
                f.write("\n")
        f.write("};\n\n")

        f.write("/* 特征标准差 */\n")
        f.write("const float feature_std_v2[FEAT_DIM_V2] = {\n")

        for i in range(len(self.feature_std)):
            if i % 4 == 0:
                f.write("    ")
            f.write(f"{self.feature_std[i]:.6f}f")
            if i < len(self.feature_std) - 1:
                f.write(", ")
            if i % 4 == 3 or i == len(self.feature_std) - 1:
                f.write("\n")
        f.write("};\n\n")

    def _write_node_struct(self, f):
        """写入节点结构体"""
        n_classes = len(self.model.classes_)
        f.write("/* ===== 决策树节点结构 ===== */\n")
        f.write("typedef struct {\n")
        f.write("    int feature;       /* 特征索引 (0-27), -2表示叶节点 */\n")
        f.write("    float threshold;   /* 分裂阈值 */\n")
        f.write("    int left;          /* 左子节点偏移 */\n")
        f.write("    int right;         /* 右子节点偏移 */\n")
        if n_classes == 3:
            f.write("    int class;         /* 叶节点类别 (0=好, 1=坏, 2=未知), -1表示非叶节点 */\n")
        else:
            f.write("    int class;         /* 叶节点类别 (0=好, 1=坏), -1表示非叶节点 */\n")
        f.write("} NodeV2;\n\n")

    def _write_tree_nodes(self, f):
        """写入决策树节点数据"""
        f.write("/* ===== 决策树节点数据 ===== */\n")
        f.write("const NodeV2 model_nodes_v2[] = {\n")

        node_idx = 0

        for tree_idx, tree in enumerate(self.model.estimators_):
            tree_ = tree.tree_
            n_nodes = tree_.node_count

            f.write(f"    /* 树{tree_idx} */\n")

            for i in range(n_nodes):
                if tree_.children_left[i] == -1:  # 叶节点
                    # 获取类别
                    value = tree_.value[i][0]
                    class_label = np.argmax(value)
                    f.write(f"    {{-2, -2.0f, -1, -1, {class_label}}},  /* 叶节点: 类别{class_label} */\n")
                else:  # 内部节点
                    feature = tree_.feature[i]
                    threshold = tree_.threshold[i]
                    # 左右子节点使用相对偏移
                    left_offset = tree_.children_left[i] - i
                    right_offset = tree_.children_right[i] - i
                    f.write(f"    {{{feature}, {threshold:.6f}f, {left_offset}, {right_offset}, -1}},\n")

                node_idx += 1

        f.write("};\n\n")

    def _write_tree_offsets(self, f):
        """写入树的起始偏移"""
        f.write("/* ===== 各树的起始节点索引 ===== */\n")
        f.write(f"const int tree_offsets_v2[N_TREES_V2] = {{\n")

        offset = 0
        offsets = []

        for tree in self.model.estimators_:
            offsets.append(offset)
            offset += tree.tree_.node_count

        f.write("    " + ", ".join(map(str, offsets)) + "\n")
        f.write("};\n\n")

    def _write_functions(self, f):
        """写入推理函数"""
        n_classes = len(self.model.classes_)
        f.write("/* ===== 推理函数 ===== */\n\n")

        # 归一化函数
        f.write("/**\n")
        f.write(" * @brief 特征归一化\n")
        f.write(" * @param feat 原始特征数组\n")
        f.write(" * @param normalized 归一化后的特征数组\n")
        f.write(" */\n")
        f.write("static void normalize_features_v2(const float *feat, float *normalized) {\n")
        f.write("    for (int i = 0; i < FEAT_DIM_V2; i++) {\n")
        f.write("        float std = feature_std_v2[i];\n")
        f.write("        if (std < 1e-10f) std = 1e-10f;\n")
        f.write("        normalized[i] = (feat[i] - feature_mean_v2[i]) / std;\n")
        f.write("    }\n")
        f.write("}\n\n")

        # 预测函数
        f.write("/**\n")
        f.write(" * @brief 随机森林预测\n")
        f.write(" * @param feat 归一化后的特征数组\n")
        if n_classes == 3:
            f.write(" * @return 0=好管道, 1=坏管道, 2=未知\n")
        else:
            f.write(" * @return 0=好管道, 1=坏管道\n")
        f.write(" */\n")
        f.write(f"static int rf_predict_v2(const float *feat) {{\n")
        f.write(f"    int votes[{n_classes}] = {{0}};\n\n")
        f.write("    for (int t = 0; t < N_TREES_V2; t++) {\n")
        f.write("        int node_idx = tree_offsets_v2[t];\n\n")
        f.write("        /* 遍历决策树 */\n")
        f.write("        while (model_nodes_v2[node_idx].feature >= 0) {\n")
        f.write("            int f = model_nodes_v2[node_idx].feature;\n")
        f.write("            float val = feat[f];\n")
        f.write("            float th = model_nodes_v2[node_idx].threshold;\n\n")
        f.write("            if (val <= th) {\n")
        f.write("                node_idx += model_nodes_v2[node_idx].left;\n")
        f.write("            } else {\n")
        f.write("                node_idx += model_nodes_v2[node_idx].right;\n")
        f.write("            }\n")
        f.write("        }\n\n")
        f.write("        /* 叶节点投票 */\n")
        f.write("        int cls = model_nodes_v2[node_idx].class;\n")
        f.write(f"        if (cls >= 0 && cls < {n_classes}) {{\n")
        f.write("            votes[cls]++; \n")
        f.write("        }\n")
        f.write("    }\n\n")
        f.write("    /* 返回投票数最多的类别 */\n")
        f.write("    int max_votes = 0, result = 0;\n")
        f.write(f"    for (int i = 0; i < {n_classes}; i++) {{\n")
        f.write("        if (votes[i] > max_votes) {\n")
        f.write("            max_votes = votes[i];\n")
        f.write("            result = i;\n")
        f.write("        }\n")
        f.write("    }\n")
        f.write("    return result;\n")
        f.write("}\n\n")

        # 置信度函数
        f.write("/**\n")
        f.write(" * @brief 获取预测置信度\n")
        f.write(" * @param feat 归一化后的特征数组\n")
        f.write(" * @return 最高类别投票百分比 (0-100)\n")
        f.write(" */\n")
        f.write("static int rf_predict_confidence_v2(const float *feat) {\n")
        f.write(f"    int votes[{n_classes}] = {{0}};\n\n")
        f.write("    for (int t = 0; t < N_TREES_V2; t++) {\n")
        f.write("        int node_idx = tree_offsets_v2[t];\n\n")
        f.write("        while (model_nodes_v2[node_idx].feature >= 0) {\n")
        f.write("            int f = model_nodes_v2[node_idx].feature;\n")
        f.write("            float val = feat[f];\n")
        f.write("            float th = model_nodes_v2[node_idx].threshold;\n\n")
        f.write("            if (val <= th) {\n")
        f.write("                node_idx += model_nodes_v2[node_idx].left;\n")
        f.write("            } else {\n")
        f.write("                node_idx += model_nodes_v2[node_idx].right;\n")
        f.write("            }\n")
        f.write("        }\n\n")
        f.write("        int cls = model_nodes_v2[node_idx].class;\n")
        f.write(f"        if (cls >= 0 && cls < {n_classes}) {{\n")
        f.write("            votes[cls]++;\n")
        f.write("        }\n")
        f.write("    }\n\n")
        f.write("    /* 返回最高投票百分比 */\n")
        f.write("    int max_votes = 0;\n")
        f.write(f"    for (int i = 0; i < {n_classes}; i++) {{\n")
        f.write("        if (votes[i] > max_votes) max_votes = votes[i];\n")
        f.write("    }\n")
        f.write("    return (max_votes * 100) / N_TREES_V2;\n")
        f.write("}\n\n")

    def _write_footer(self, f):
        """写入文件尾"""
        f.write("#endif /* RF_MODEL_V2_H */\n")

    def export_training_report(self, filepath, accuracy, cm, feature_importance, feature_names):
        """
        导出训练报告
        """
        n_classes = len(self.model.classes_)
        class_names = ["好管道", "坏管道", "未知/噪音"] if n_classes == 3 else ["好管道", "坏管道"]

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("管道敲击音识别模型训练报告\n")
            if n_classes == 3:
                f.write("分类: 三分类 (好管道、坏管道、未知)\n")
            else:
                f.write("分类: 二分类 (好管道、坏管道)\n")
            f.write("=" * 50 + "\n\n")

            f.write("1. 模型配置\n")
            f.write("-" * 30 + "\n")
            f.write(f"   特征维度: {TOTAL_FEAT_DIM}\n")
            f.write(f"   时域特征: {TIME_FEAT_DIM}维\n")
            f.write(f"   频域特征: {FREQ_FEAT_DIM}维\n")
            f.write(f"   随机森林树数: {self.model.n_estimators}\n")
            f.write(f"   最大深度: {self.model.max_depth}\n")
            f.write(f"   类别数: {n_classes}\n\n")

            f.write("2. 模型性能\n")
            f.write("-" * 30 + "\n")
            f.write(f"   测试集准确率: {accuracy:.4f}\n\n")

            f.write("3. 混淆矩阵\n")
            f.write("-" * 30 + "\n")
            for i in range(n_classes):
                row_sum = np.sum(cm[i])
                if row_sum > 0:
                    correct_rate = cm[i, i] / row_sum
                else:
                    correct_rate = 0
                f.write(f"   {class_names[i]}: 正确={cm[i,i]}, 正确率={correct_rate:.4f}\n")
                for j in range(n_classes):
                    if i != j and cm[i, j] > 0:
                        f.write(f"      误判为{class_names[j]}: {cm[i,j]}\n")
            f.write("\n")

            f.write("4. 特征重要性 (前10)\n")
            f.write("-" * 30 + "\n")
            indices = np.argsort(feature_importance)[::-1]
            for i in range(min(10, len(feature_names))):
                idx = indices[i]
                f.write(f"   {i+1}. {feature_names[idx]}: {feature_importance[idx]:.4f}\n")

            f.write("\n5. 归一化参数\n")
            f.write("-" * 30 + "\n")
            f.write("   特征均值:\n")
            for i in range(len(self.feature_mean)):
                f.write(f"      特征{i}: {self.feature_mean[i]:.6f}\n")
            f.write("\n   特征标准差:\n")
            for i in range(len(self.feature_std)):
                f.write(f"      特征{i}: {self.feature_std[i]:.6f}\n")

        print(f"训练报告已导出: {filepath}")