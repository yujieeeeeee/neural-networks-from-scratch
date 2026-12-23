"""感知機與多層感知機的資料處理、模型與訓練流程。

這個檔案使用 NumPy 做陣列和矩陣運算、scikit-learn 切分資料；
感知機更新、反向傳播及 Adam 權重更新皆自行實作，沒有呼叫現成的神經網路模型。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.model_selection import train_test_split


# 二維資料集，可直接畫出決策邊界；其餘資料集歸在「多維資料」。
PLANAR_NAMES = (
    "linear.txt", "blobs3.txt", "xor.txt", "circle.txt",
    "ring.txt", "moons.txt", "spirals.txt",
)
DIGITS_NAME = "digits5x5.txt"


@dataclass
class Dataset:
    name: str
    x: np.ndarray                 # 每列是一筆資料，欄數是輸入維度
    y: np.ndarray                 # 每筆資料的正確類別
    planar: bool                  # 是否為二維資料


def load_datasets(folder: Path) -> dict[str, Dataset]:
    """讀取資料夾內的 .txt；最後一欄是答案，其餘欄是輸入。"""
    datasets = {}
    for path in sorted(folder.glob("*.txt")):
        matrix = np.loadtxt(path, ndmin=2)
        if matrix.shape[1] < 2:
            raise ValueError(f"{path.name} 的資料格式不正確")
        # 類別都是整數；即使來源寫成 1.0，也統一顯示為 1。
        labels = matrix[:, -1].astype(int)
        datasets[path.name] = Dataset(path.name, matrix[:, :-1], labels, path.name in PLANAR_NAMES)
    if not datasets:
        raise FileNotFoundError(f"{folder} 沒有資料集，請先執行 make_datasets.py")
    return datasets


def split_dataset(dataset: Dataset, seed: int = 42):
    """用sklearn隨機分成約 2/3 訓練、1/3 測試。

    digits5x5.txt 每類僅有一筆，若切開就有類別完全無法學習，因此四筆
    都作訓練原型；自訂 5×5 方格是它的測試輸入。其餘資料在筆數允許時
    依類別比例分層；四筆資料的測試集只有一筆，無法分層。
    """
    if dataset.name == DIGITS_NAME:
        return np.arange(len(dataset.y)), np.array([], dtype=int)

    indices = np.arange(len(dataset.y))
    test_count = max(1, round(len(indices) / 3))
    _, counts = np.unique(dataset.y, return_counts=True)
    can_stratify = (counts.min() >= 2 and test_count >= len(counts)
                    and len(indices) - test_count >= len(counts))
    return train_test_split(
        indices, test_size=test_count, random_state=seed, shuffle=True,
        stratify=dataset.y if can_stratify else None,
    )


class LinearPerceptron:
    """單層、多類感知機。分類錯誤時調整正確類及誤判類的權重。"""

    def __init__(self, dimensions: int, classes: int, random: np.random.Generator):
        self.weights = random.uniform(-0.01, 0.01, (classes, dimensions + 1))

    def scores(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return x @ self.weights[:, 1:].T + self.weights[:, 0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.scores(x).argmax(axis=1)

    def train_epoch(self, x: np.ndarray, y: np.ndarray, rate: float, random: np.random.Generator):
        for i in random.permutation(len(x)):
            predicted = int(self.predict(x[i])[0])
            correct = int(y[i])
            if predicted != correct:
                change = rate * np.r_[1.0, x[i]]  # 第一個權重是 bias（偏差值）
                self.weights[correct] += change
                self.weights[predicted] -= change


class MultilayerPerceptron:
    """一層隱藏層的感知機；用 tanh、softmax、反向傳播與 Adam 訓練。"""

    def __init__(self, dimensions: int, classes: int, hidden: int, random: np.random.Generator):
        self.w1 = random.uniform(-np.sqrt(6 / (dimensions + hidden)), np.sqrt(6 / (dimensions + hidden)), (dimensions, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = random.uniform(-np.sqrt(6 / (hidden + classes)), np.sqrt(6 / (hidden + classes)), (hidden, classes))
        self.b2 = np.zeros(classes)
        self.m = {key: np.zeros_like(getattr(self, key)) for key in ("w1", "b1", "w2", "b2")}
        self.v = {key: np.zeros_like(getattr(self, key)) for key in ("w1", "b1", "w2", "b2")}
        self.step = 0

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        hidden = np.tanh(x @ self.w1 + self.b1)
        logits = hidden @ self.w2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)  # 避免 exp 數值溢位
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.probabilities(x).argmax(axis=1)

    def train_epoch(self, x: np.ndarray, y: np.ndarray, rate: float, random: np.random.Generator):
        for indices in np.array_split(random.permutation(len(x)), max(1, (len(x) + 31) // 32)):
            batch_x, batch_y = x[indices], y[indices]
            hidden = np.tanh(batch_x @ self.w1 + self.b1)
            logits = hidden @ self.w2 + self.b2
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            output = exp / exp.sum(axis=1, keepdims=True)

            # 反向傳播：從輸出誤差往回計算每一層權重的梯度。
            delta_out = output.copy()
            delta_out[np.arange(len(indices)), batch_y] -= 1
            delta_out /= len(indices)
            gradients = {
                "w2": hidden.T @ delta_out,
                "b2": delta_out.sum(axis=0),
            }
            delta_hidden = (delta_out @ self.w2.T) * (1 - hidden**2)
            gradients["w1"] = batch_x.T @ delta_hidden
            gradients["b1"] = delta_hidden.sum(axis=0)

            # Adam：用梯度的一階、二階動量調整每個權重的步伐。
            self.step += 1
            for key, gradient in gradients.items():
                self.m[key] = 0.9 * self.m[key] + 0.1 * gradient
                self.v[key] = 0.999 * self.v[key] + 0.001 * gradient**2
                corrected_m = self.m[key] / (1 - 0.9**self.step)
                corrected_v = self.v[key] / (1 - 0.999**self.step)
                setattr(self, key, getattr(self, key) - rate * corrected_m / (np.sqrt(corrected_v) + 1e-8))


@dataclass
class TrainingResult:
    dataset: Dataset
    labels: np.ndarray
    train_indices: np.ndarray
    test_indices: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    model: LinearPerceptron | MultilayerPerceptron
    epochs: int
    train_accuracy: float
    test_accuracy: float | None
    stop_reason: str
    rate: float
    seed: int

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(x) - self.mean) / self.scale

    def predict_labels(self, x: np.ndarray) -> np.ndarray:
        return self.labels[self.model.predict(self.normalize(x))]


def train_dataset(
    dataset: Dataset, kind: str, rate: float, max_epochs: int, target: float,
    hidden: int = 24, seed: int = 42, progress: Callable[[int], None] | None = None,
) -> TrainingResult:
    """完整訓練流程：切分、用訓練集正規化、訓練、最後才評估測試集。"""
    train_indices, test_indices = split_dataset(dataset, seed)
    labels = np.unique(dataset.y)
    label_to_index = {int(label): i for i, label in enumerate(labels)}
    train_x = dataset.x[train_indices]
    train_y = np.array([label_to_index[int(y)] for y in dataset.y[train_indices]])

    # 平均值和標準差只由訓練資料計算，避免測試資料洩漏到訓練過程。
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1
    normalized = (train_x - mean) / scale

    random = np.random.default_rng(seed + 997)
    if kind == "linear":
        model = LinearPerceptron(dataset.x.shape[1], len(labels), random)
    elif kind == "mlp":
        model = MultilayerPerceptron(dataset.x.shape[1], len(labels), hidden, random)
    else:
        raise ValueError("未知的模型類型")

    train_accuracy = 0.0
    for epoch in range(1, max_epochs + 1):
        model.train_epoch(normalized, train_y, rate, random)
        # 大資料集每 5 回合檢查一次；測試集不參與提早停止判斷。
        if epoch == 1 or epoch % (5 if len(train_x) > 2000 else 1) == 0 or epoch == max_epochs:
            train_accuracy = float(np.mean(model.predict(normalized) == train_y))
            if train_accuracy >= target:
                break
        if progress and epoch % 20 == 0:
            progress(epoch)

    test_accuracy = None
    if len(test_indices):
        test_x = (dataset.x[test_indices] - mean) / scale
        test_y = np.array([label_to_index[int(y)] for y in dataset.y[test_indices]])
        test_accuracy = float(np.mean(model.predict(test_x) == test_y))
    reason = "達到目標訓練正確率" if train_accuracy >= target else "達到 epoch 上限"
    return TrainingResult(dataset, labels, train_indices, test_indices, mean, scale,
                          model, epoch, train_accuracy, test_accuracy, reason, rate, seed)
