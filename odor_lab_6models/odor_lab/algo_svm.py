"""支持向量机用径向基核拟合非线性边界，SVR 用于浓度回归。"""
from sklearn.svm import SVC, SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build(classify, n):
    """classify 为 True 时建立分类器，否则建立回归器。n 是本次训练样本数。"""
    # C 越大越强调拟合训练数据。分类开启概率输出，回归容差为 0.1 ppm。
    params = dict(kernel='rbf',
                  C=10,
                  gamma='scale')
    model = SVC(probability=True, random_state=42, **params) if classify else SVR(epsilon=0.1, **params)
    # 标准化各特征，使不同量纲的读数能共同参与训练。预测时复用训练参数。
    model = make_pipeline(StandardScaler(), model)
    return model
