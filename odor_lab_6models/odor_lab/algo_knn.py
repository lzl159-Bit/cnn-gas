"""K 近邻用相似曲线投票分类，并对邻居浓度加权平均。"""
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(classify, n):
    """classify 为 True 时建立分类器，否则建立回归器。n 是本次训练样本数。"""
    # 邻居数上限为 5，小样本时自动缩小。距离越近权重越高。
    params = dict(n_neighbors=min(5, n),
                  weights='distance')
    model = KNeighborsClassifier(**params) if classify else KNeighborsRegressor(**params)
    # 标准化各特征，使不同量纲的读数能共同参与训练。预测时复用训练参数。
    model = make_pipeline(StandardScaler(), model)
    return model
