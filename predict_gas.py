"""在 Thonny 点 Run，选择训练得到的模型，再选择一次暴露实验的曲线。"""
from pathlib import Path
from tkinter import Tk, filedialog, messagebox

import numpy as np


def load_curve(path, sensors):
    """返回 (1, 传感器数, 60)。CSV 每行一个时间点，每列一个传感器。"""
    if path.suffix.lower() == ".csv":
        data = np.loadtxt(path, delimiter=",", encoding="utf-8-sig", ndmin=2)
        if data.shape != (60, sensors):
            raise ValueError(f"CSV 需要 60 行、{sensors} 列纯数值，请移除表头和时间列。实际为 {data.shape}。")
        curve = data.T
    else:
        with np.load(path, allow_pickle=False) as file:
            data = file["X"]
        if data.shape == (1, sensors, 60):
            curve = data[0]
        elif data.shape == (60,) and sensors == 1:
            curve = data[None, :]
        elif data.shape == (sensors, 60):
            curve = data
        else:
            raise ValueError(f"NPZ 中 X 应包含一条 {sensors} 通道、60 点的曲线。实际为 {data.shape}。")
    curve = np.ascontiguousarray(curve[None, :, :], dtype=np.float32)
    if not np.isfinite(curve).all():
        raise ValueError("曲线含有缺失值或无穷值，请检查原始数据。")
    return curve


def load_predictor(path):
    import torch
    from torch import nn

    saved = torch.load(path, map_location="cpu", weights_only=True)
    sensors = saved["sensors"]
    model = nn.ModuleDict({
        "features": nn.Sequential(nn.Conv1d(sensors, 32, 3), nn.ReLU(),
                                  nn.AvgPool1d(2), nn.Flatten()),
        "classifier": nn.Sequential(nn.Linear(928, 128), nn.ReLU(), nn.Linear(128, 2)),
    })
    model.load_state_dict(saved["weights"])
    model.eval()

    @torch.inference_mode()
    def predict(curve):
        inputs = (torch.from_numpy(curve) - saved["mean"]) / saved["scale"]
        logits = model["classifier"](model["features"](inputs))
        return logits.softmax(dim=1)[0].tolist()

    return sensors, saved["classes"], predict


def main():
    root = Tk()
    root.withdraw()
    try:
        selected = filedialog.askopenfilename(parent=root, title="选择已训练的气体模型",
                                               filetypes=[("模型", "*.pt")])
        if not selected:
            return
        sensors, classes, predict = load_predictor(selected)
        while True:
            curve_file = filedialog.askopenfilename(parent=root, title="选择一条实测曲线",
                                                    filetypes=[("曲线", "*.csv *.npz")])
            if not curve_file:
                break
            try:
                curve = load_curve(Path(curve_file), sensors)
            except (ValueError, KeyError, OSError) as error:
                messagebox.showerror("曲线读取失败", str(error), parent=root)
                continue
            probs = predict(curve)
            label = classes[int(np.argmax(probs))]
            lines = [f"模型：{Path(selected).name}", f"曲线：{Path(curve_file).name}",
                     f"预测类别：{label}"]
            lines.extend(f"{name}：{prob:.2%}" for name, prob in zip(classes, probs))
            result = "\n".join(lines)
            print(result, flush=True)
            if not messagebox.askyesno("识别结果", result + "\n\n继续识别下一条曲线？", parent=root):
                break
    except Exception as error:
        messagebox.showerror("预测失败", str(error), parent=root)
        raise
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
