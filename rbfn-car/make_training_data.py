"""用規則式駕駛在軌道上開車，記錄「感測器距離 → 方向盤角度」當作訓練資料。

執行：python make_training_data.py

每趟從稍微偏移的位置與角度出發，並在實際轉向加入雜訊，讓資料涵蓋
「開歪之後如何修正」的情況；記錄的答案仍是規則算出的角度。只保留抵達終點的趟次。
"""
from pathlib import Path

import numpy as np

from car_sim import MAX_STEPS, Car, Track

DATA_DIR = Path(__file__).resolve().parent / 'data'
RUNS = 25


def expert(front, right, left):
    """哪一側比較空就往哪一側轉（右轉為正），前方越近轉得越多。"""
    gain = 1.2 + 14.0 / max(front, 4.0)
    return float(np.clip(gain * (right - left), -40, 40))


def drive(track, rng):
    car = Car(track)
    car.x += rng.uniform(-2, 2)
    car.phi += rng.uniform(-15, 15)
    rows = []
    for _ in range(MAX_STEPS):
        f, r, l = car.sensors()
        theta = expert(f, r, l)
        rows.append([car.x, car.y, f, r, l, theta])
        car.step(theta + rng.normal(0, 6))
        if car.crashed():
            return None
        if car.arrived():
            return rows
    return None


def main():
    track = Track.load(DATA_DIR / 's_track.txt')
    rng = np.random.default_rng(3)
    runs = [drive(track, rng) for _ in range(RUNS)]
    rows = np.array([row for run in runs if run for row in run])
    np.savetxt(DATA_DIR / 'train6d.txt', rows, fmt='%.4f')
    np.savetxt(DATA_DIR / 'train4d.txt', rows[:, 2:], fmt='%.4f')
    print(f'{sum(run is not None for run in runs)}/{RUNS} 趟抵達終點，共 {len(rows)} 筆資料')


if __name__ == '__main__':
    main()
