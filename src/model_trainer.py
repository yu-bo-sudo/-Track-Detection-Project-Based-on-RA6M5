"""
模型训练模块
使用随机森林进行分类
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

# 导入配置
try:
    from .config import *
except ImportError:
    from config import *


class ModelTrainer:
    """模型训练器"""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_mean = None
        self.feature_std = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def prepare_data(self, X, y):
        """
        准备训练数据

        Args:
            X: 特征矩阵
            y: 标签 (0=好管道, 1=坏管道, 2=未知/噪音)
        """
        # 分割训练集和测试集
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y
        )

        # 计算归一化参数
        self.feature_mean = np.mean(self.X_train, axis=0)
        self.feature_std = np.std(self.X_train, axis=0)

        # 防止除零
        self.feature_std[self.feature_std < 1e-10] = 1e-10

        # 归一化
        self.scaler = StandardScaler()
        self.scaler.fit(self.X_train)
        self.X_train = self.scaler.transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        n_classes = len(np.unique(y))
        print(f"训练集大小: {len(self.X_train)}")
        print(f"测试集大小: {len(self.X_test)}")
        print(f"好管道样本: {np.sum(y == 0)}")
        print(f"坏管道样本: {np.sum(y == 1)}")
        if n_classes == 3:
            print(f"噪音样本: {np.sum(y == 2)}")

    def train(self):
        """
        训练随机森林模型
        """
        print("\n===== 开始训练 =====")

        # 创建随机森林
        self.model = RandomForestClassifier(
            n_estimators=RF_N_TREES,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            min_samples_split=RF_MIN_SAMPLES_SPLIT,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        # 训练
        self.model.fit(self.X_train, self.y_train)

        print(f"模型参数:")
        print(f"  - 树数量: {RF_N_TREES}")
        print(f"  - 最大深度: {RF_MAX_DEPTH}")
        print(f"  - 叶节点最小样本: {RF_MIN_SAMPLES_LEAF}")

    def cross_validate(self):
        """
        交叉验证
        """
        print("\n===== 交叉验证 =====")

        scores = cross_val_score(
            self.model,
            self.X_train,
            self.y_train,
            cv=CV_FOLDS
        )

        print(f"交叉验证准确率: {scores.mean():.4f} ± {scores.std():.4f}")
        print(f"各折准确率: {scores}")

        return scores

    def evaluate(self):
        """
        评估模型
        """
        print("\n===== 模型评估 =====")

        # 预测
        y_pred = self.model.predict(self.X_test)

        # 准确率
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"测试集准确率: {accuracy:.4f}")

        # 获取类别数
        n_classes = len(np.unique(self.y_test))
        if n_classes == 3:
            target_names = ['好管道', '坏管道', '未知/噪音']
        else:
            target_names = ['好管道', '坏管道']

        # 分类报告
        print("\n分类报告:")
        print(classification_report(self.y_test, y_pred,
                                     target_names=target_names))

        # 混淆矩阵
        print("\n混淆矩阵:")
        cm = confusion_matrix(self.y_test, y_pred)
        for i in range(n_classes):
            row_sum = np.sum(cm[i])
            if row_sum > 0:
                correct = cm[i, i]
                print(f"  {target_names[i]}: 正确={correct}/{row_sum}")

        return accuracy, cm

    def get_feature_importance(self, feature_names):
        """
        获取特征重要性
        """
        print("\n===== 特征重要性 =====")

        importance = self.model.feature_importances_

        # 排序
        indices = np.argsort(importance)[::-1]

        print("特征重要性排名 (前10):")
        for i in range(min(10, len(feature_names))):
            idx = indices[i]
            print(f"  {i+1}. {feature_names[idx]}: {importance[idx]:.4f}")

        return importance

    def grid_search(self):
        """
        网格搜索优化参数
        """
        print("\n===== 网格搜索 =====")

        param_grid = {
            'n_estimators': [10, 15, 20],
            'max_depth': [8, 10, 12, 15],
            'min_samples_leaf': [2, 3, 5],
            'min_samples_split': [4, 5, 8]
        }

        rf = RandomForestClassifier(random_state=RANDOM_STATE)

        grid_search = GridSearchCV(
            rf,
            param_grid,
            cv=3,
            scoring='accuracy',
            n_jobs=-1
        )

        grid_search.fit(self.X_train, self.y_train)

        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳准确率: {grid_search.best_score_:.4f}")

        # 使用最佳参数
        self.model = grid_search.best_estimator_

        return grid_search.best_params_

    def save_model(self, filepath):
        """
        保存模型
        """
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_mean': self.feature_mean,
            'feature_std': self.feature_std
        }
        joblib.dump(model_data, filepath)
        print(f"模型已保存: {filepath}")

    def load_model(self, filepath):
        """
        加载模型
        """
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_mean = model_data['feature_mean']
        self.feature_std = model_data['feature_std']
        print(f"模型已加载: {filepath}")