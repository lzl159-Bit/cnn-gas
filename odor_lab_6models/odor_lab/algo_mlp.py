"""多层感知机通过两层隐藏层学习传感器之间的非线性关系。"""
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

def build(classify, n):
    """classify 为 True 时建立分类器，否则建立回归器。n 是本次训练样本数。"""
    # 两层分别为 32、16 个神经元。小样本使用 L-BFGS 优化，alpha 控制正则化。
    params = dict(hidden_layer_sizes=(32, 16),
                  solver='lbfgs',
                  alpha=0.01,
                  max_iter=1500,
                  random_state=42)
    model = MLPClassifier(**params) if classify else MLPRegressor(**params)
    # 标准化各特征，使不同量纲的读数能共同参与训练。预测时复用训练参数。
    model = make_pipeline(StandardScaler(), model)
    if not classify:
        # 同时缩放目标浓度，预测后自动还原为 ppm。
        model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())
    return model
