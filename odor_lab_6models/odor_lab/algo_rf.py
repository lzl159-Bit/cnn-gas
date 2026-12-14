"""随机森林训练多棵树，对分类概率或回归结果取平均。"""
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def build(classify, n):
    """classify 为 True 时建立分类器，否则建立回归器。n 是本次训练样本数。"""
    # 使用 150 棵树，限制深度。单线程可减少树莓派的资源占用。
    params = dict(n_estimators=150,
                  max_depth=10,
                  random_state=42,
                  n_jobs=1)
    model = RandomForestClassifier(**params) if classify else RandomForestRegressor(**params)
    return model
