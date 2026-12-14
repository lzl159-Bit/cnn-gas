"""决策树根据各特征的阈值逐层划分，叶节点输出类别分布或平均浓度。"""
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def build(classify, n):
    """classify 为 True 时建立分类器，否则建立回归器。n 是本次训练样本数。"""
    # 限制树深以降低过拟合风险。允许单样本叶节点以兼容小样本。
    params = dict(max_depth=6,
                  min_samples_leaf=1,
                  random_state=42)
    model = DecisionTreeClassifier(**params) if classify else DecisionTreeRegressor(**params)
    return model
