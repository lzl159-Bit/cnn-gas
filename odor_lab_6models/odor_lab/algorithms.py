"""六种算法共用的数据处理、训练及预测接口。"""
import importlib
import numpy as np

NAMES = ('KNN', 'SVM', 'MLP', 'DT', 'RF', 'XGBoost')


def features(x):
    """输入形状为（样本数，传感器通道数，60 个时间点）。"""
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[-1] != 60 or not np.isfinite(x).all():
        raise ValueError('请检查曲线形状、缺失值及无穷值')
    # 每 5 点求平均以降低噪声。保留绝对读数，同时加入首尾变化量和波动幅度。
    blocks = x.reshape(len(x), x.shape[1], 12, 5).mean(axis=-1)
    delta = blocks[:, :, -1] - blocks[:, :, 0]
    return np.column_stack((blocks.reshape(len(x), -1), delta, x.std(axis=2)))


def fit_algorithm(name, x, labels, ppm, batches, held):
    if name not in NAMES:
        raise ValueError('未知算法')
    build = importlib.import_module('algo_' + name.lower()).build
    classes, y = np.unique(labels, return_inverse=True)
    ppm = np.asarray(ppm, dtype=float)
    test = np.asarray(batches) == held
    train = ~test
    if len(classes) < 2 or not np.isfinite(ppm).all() or (ppm < 0).any():
        raise ValueError('需要至少两种气体，浓度必须为非负有限数值')
    for i, gas in enumerate(classes):
        if not (test & (y == i)).any() or len(np.unique(ppm[train & (y == i)])) < 2:
            raise ValueError(f'{gas} 需要至少两个训练浓度，且必须出现在留出批次中')

    # 按整批划分。所有标准化器均在各自的训练子集上拟合。
    X = features(x)
    clf = build(True, int(train.sum()))
    clf.fit(X[train], y[train])
    regs = []
    for i in range(len(classes)):
        # 各种气体的响应和浓度关系可能不同，因此分别建立回归器。
        mask = train & (y == i)
        reg = build(False, int(mask.sum()))
        reg.fit(X[mask], ppm[mask])
        regs.append(reg)
    m = dict(algorithm=name, classes=classes, sensors=x.shape[1],
             classifier=clf, regressors=regs)
    # 评估时使用预测气体对应的回归器，分类错误也会影响浓度误差。
    pred, _, estimate = infer_algorithm(m, x[test])
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(cm, (y[test], pred), 1)
    errors = np.abs(estimate - ppm[test])
    mae = [float(errors[y[test] == i].mean()) for i in range(len(classes))]
    return m, cm, mae


def infer_algorithm(m, x):
    X = features(x)
    if x.shape[1] != m['sensors']:
        raise ValueError('传感器通道数与训练时不一致')
    prob = m['classifier'].predict_proba(X)
    ids = prob.argmax(axis=1)
    ppm = np.zeros(len(ids))
    for i in np.unique(ids):
        mask = ids == i
        # 浓度不能为负值。超出训练范围的结果仍需实验复核。
        ppm[mask] = np.maximum(0, m['regressors'][i].predict(X[mask]))
    return ids, prob, ppm
