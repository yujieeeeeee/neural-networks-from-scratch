"""不開視窗，比較單層感知機與多層感知機，並輸出決策區域圖。

執行：python compare.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import DIGITS_NAME, PLANAR_NAMES, load_datasets, train_dataset

HERE = Path(__file__).resolve().parent
COLORS = ["#286c91", "#cf7535", "#6b8f50"]
SEED = 42


def train_both(dataset):
    return {kind: train_dataset(dataset, kind, rate=0.02, max_epochs=500, target=1.0, seed=SEED)
            for kind in ("linear", "mlp")}


def draw(ax, result, title):
    x = result.dataset.x
    low, high = x.min(0) - 0.4, x.max(0) + 0.4
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], 220), np.linspace(low[1], high[1], 220))
    region = result.model.predict(result.normalize(np.c_[gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contourf(gx, gy, region, levels=np.arange(len(result.labels) + 1) - 0.5,
                colors=COLORS[:len(result.labels)], alpha=0.22)
    test = result.test_indices
    ax.scatter(*x[test].T, s=9, c=[COLORS[i] for i in np.searchsorted(result.labels, result.dataset.y[test])])
    ax.set_title(f"{title}\ntest {result.test_accuracy:.1%}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    datasets = load_datasets(HERE / "data")
    results = {name: train_both(d) for name, d in datasets.items() if name != DIGITS_NAME}
    print("| 資料集 | 維度 | 類別 | 單層感知機 | 多層感知機 |\n| --- | ---: | ---: | ---: | ---: |")
    for name, pair in results.items():
        d = datasets[name]
        print(f"| {name[:-4]} | {d.x.shape[1]} | {len(pair['mlp'].labels)} "
              f"| {pair['linear'].test_accuracy:.1%} | {pair['mlp'].test_accuracy:.1%} |")

    fig, axes = plt.subplots(2, len(PLANAR_NAMES), figsize=(14, 4.6))
    for column, name in enumerate(PLANAR_NAMES):
        draw(axes[0, column], results[name]["linear"], f"{name[:-4]} / linear")
        draw(axes[1, column], results[name]["mlp"], f"{name[:-4]} / MLP")
    fig.tight_layout()
    fig.savefig(HERE.parent / "docs" / "perceptron_regions.png", dpi=130)


if __name__ == "__main__":
    main()
