"""运行 python test_demo.py，检查六种模型在模拟数据上的训练和存取。"""
from tempfile import TemporaryDirectory
from pathlib import Path
import joblib
import numpy as np
from workstation import synthetic
from algorithms import NAMES, fit_algorithm, infer_algorithm


def main():
    rng = np.random.default_rng(173)
    rows = [(b, g, p) for b in ('D1', 'D2', 'D3') for g in ('H2', 'CH4')
            for p in (25, 50, 100) for _ in range(2)]
    x = np.array([[synthetic(g, p, t, rng) for t in range(60)]
                  for b, g, p in rows]).transpose(0, 2, 1)
    batches, labels, ppm = zip(*rows)
    for name in NAMES:
        m, cm, mae = fit_algorithm(name, x, labels, ppm, batches, 'D3')
        assert cm.sum() == 12 and np.isfinite(mae).all()
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'demo.joblib'
            joblib.dump(m, path)
            restored = joblib.load(path)
            for a, b in zip(infer_algorithm(m, x), infer_algorithm(restored, x)):
                np.testing.assert_allclose(a, b)
        print(name, '准确率', cm.trace()/cm.sum(), '各类 MAE (ppm)', dict(zip(m['classes'].tolist(), mae)))


if __name__ == '__main__':
    main()
