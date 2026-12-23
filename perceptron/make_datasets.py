"""產生示範用的資料集，寫到 data/*.txt。執行：python make_datasets.py

每列一筆資料，最後一欄是類別。二維資料由下方公式產生；
iris 與 wine 取自 scikit-learn 內建的 UCI 公開資料集。
"""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris, load_wine

DATA_DIR = Path(__file__).resolve().parent / "data"

DIGITS = {
    0: "01110 10001 10001 10001 01110",
    1: "00100 01100 00100 00100 01110",
    2: "11110 00001 01110 10000 11111",
    3: "11110 00001 00110 00001 11110",
}


def polar(radius, angle):
    return np.c_[radius * np.cos(angle), radius * np.sin(angle)]


def build(rng):
    """回傳 {檔名: (輸入, 類別)}。"""
    half = np.repeat([0, 1], 150)
    data = {}

    points = rng.uniform(-3, 3, (600, 2))
    margin = points[:, 0] + 0.6 * points[:, 1]
    keep = np.abs(margin) > 0.35                      # 留出間隔，確保線性可分
    data["linear"] = points[keep][:300], (margin[keep][:300] > 0).astype(int)

    centers = np.array([[0, 2.4], [-2.2, -1.4], [2.2, -1.4]])
    label = np.repeat([0, 1, 2], 100)
    data["blobs3"] = centers[label] + rng.normal(0, 0.6, (300, 2)), label

    corner = rng.integers(0, 2, (300, 2))
    data["xor"] = corner * 2.0 - 1 + rng.normal(0, 0.28, (300, 2)), corner[:, 0] ^ corner[:, 1]

    angle = rng.uniform(0, 2 * np.pi, 300)
    data["circle"] = polar(np.where(half == 0, rng.uniform(0, 1, 300), rng.uniform(1.4, 2.4, 300)), angle), half
    data["ring"] = polar(np.where(half == 0, 1.0, 2.0) + rng.normal(0, 0.12, 300), angle), half

    t = rng.uniform(0, np.pi, 300)
    moon = np.where(half[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    data["moons"] = moon + rng.normal(0, 0.1, (300, 2)), half

    t = rng.uniform(0.5, 3 * np.pi, 600)
    arm = np.repeat([0, 1], 300)
    data["spirals"] = polar(t / 3, t + arm * np.pi) + rng.normal(0, 0.06, (600, 2)), arm

    t = rng.uniform(0, 4 * np.pi, 300)
    data["helix3d"] = np.c_[polar(1.0, t + half * np.pi), t / 4] + rng.normal(0, 0.08, (300, 3)), half

    data["iris"] = load_iris(return_X_y=True)
    data["wine"] = load_wine(return_X_y=True)
    data["digits5x5"] = (np.array([[int(bit) for bit in rows.replace(" ", "")] for rows in DIGITS.values()]),
                         np.array(list(DIGITS)))
    return data


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for name, (x, y) in build(np.random.default_rng(7)).items():
        np.savetxt(DATA_DIR / f"{name}.txt", np.c_[x, y], fmt="%.5g")
        print(f"{name}.txt: {len(y)} 筆，{np.shape(x)[1]} 維，{len(np.unique(y))} 類")


if __name__ == "__main__":
    main()
