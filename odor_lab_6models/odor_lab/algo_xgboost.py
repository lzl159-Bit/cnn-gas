"""XGBoost 逐轮增加树来减小损失，支持多类气体识别与浓度回归。"""
from xgboost import XGBClassifier, XGBRegressor


def build(classify, n):
    """classify 为 True 时建立分类器，否则建立回归器。n 是本次训练样本数。"""
    # 树深为 3，学习率控制每轮更新幅度。较低的子节点权重阈值用于小样本。
    params = dict(n_estimators=100,
                  max_depth=3,
                  learning_rate=0.08,
                  min_child_weight=0.1,
                  random_state=42,
                  n_jobs=1)
    model = XGBClassifier(**params) if classify else XGBRegressor(**params)
    return model
