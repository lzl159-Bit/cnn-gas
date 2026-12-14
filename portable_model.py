"""CPU inference using weights exported from gas_cnn_60s.py."""
from pathlib import Path
import numpy as np


def parameters(path):
    if Path(path).suffix.lower() == ".pt":
        import torch
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        data = {name: tensor.numpy() for name, tensor in checkpoint["weights"].items()}
        data.update(mean=checkpoint["mean"].numpy(), scale=checkpoint["scale"].numpy(),
                    classes=np.asarray(checkpoint["classes"]), sensors=np.asarray(checkpoint["sensors"]))
    else:
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
    channels = int(data["sensors"])
    shapes = {"features.0.weight": (32, channels, 3), "features.0.bias": (32,),
              "classifier.0.weight": (128, 928), "classifier.0.bias": (128,),
              "classifier.2.weight": (2, 128), "classifier.2.bias": (2,),
              "mean": (1, channels, 1), "scale": (1, channels, 1)}
    for name, shape in shapes.items():
        value = data[name]
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"模型参数无效：{name}")
    if channels < 1 or data["classes"].shape != (2,) or not (data["scale"] > 0).all():
        raise ValueError("模型的通道、类别或标准差无效")
    return data


def predict(data, x):
    x = (x - data["mean"]) / data["scale"]
    windows = np.lib.stride_tricks.sliding_window_view(x[0], 3, axis=-1)
    conv = np.einsum("ctk,ock->ot", windows, data["features.0.weight"])
    activated = np.maximum(conv + data["features.0.bias"][:, None], 0)
    pooled = activated.reshape(32, 29, 2).mean(axis=2).ravel()
    hidden = np.maximum(data["classifier.0.weight"] @ pooled + data["classifier.0.bias"], 0)
    logits = data["classifier.2.weight"] @ hidden + data["classifier.2.bias"]
    probs = np.exp(logits - logits.max())
    return probs / probs.sum()


if __name__ == "__main__":
    from tkinter import Tk, filedialog, messagebox
    root = Tk()
    root.withdraw()
    try:
        src = filedialog.askopenfilename(title="选择训练好的模型", filetypes=[("模型", "*.pt")])
        if src:
            values = parameters(src)
            dest = filedialog.asksaveasfilename(title="保存便携模型", defaultextension=".npz")
            if dest:
                np.savez_compressed(dest, **values)
                messagebox.showinfo("完成", dest)
    except Exception as error:
        messagebox.showerror("转换失败", str(error))
    finally:
        root.destroy()
