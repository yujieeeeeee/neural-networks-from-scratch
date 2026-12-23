"""不開視窗，訓練兩個 RBFN 並在兩條軌道上測試，輸出模型、移動紀錄與軌跡圖。

執行：python train.py（先執行 make_training_data.py 產生訓練資料）
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from car_sim import CAR_RADIUS, Track, load_record_file, replay, save_track_file, simulate
from rbfn import RBFN, load_dataset

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'output'
SETTINGS = dict(n_centers=20, sigma_scale=1.5, seed=0)     # 與圖形介面的預設值相同
# 訓練資料只來自 S 軌道；U 軌道用來看模型遇到沒看過的彎道會怎樣。
TRACKS = {'S track (trained)': 's_track.txt', 'U track (unseen)': 'u_track.txt'}


def draw(ax, track, records, title):
    xs, ys = zip(*track.points)
    ax.plot(xs, ys, color='#2b5c8a', lw=2)
    x0, x1, y0, y1 = track.goal
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='#f28e2b', alpha=0.6))
    ax.plot(*track.start_line(), color='black', lw=1)
    ax.plot([r[0] for r in records], [r[1] for r in records], color='#7b4fa0', lw=1.5)
    ax.add_patch(Circle(records[-1][:2], CAR_RADIUS, fill=False, color='red', lw=2))
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.set_title(title, fontsize=9)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, len(TRACKS), figsize=(8, 9))
    for row, d in zip(axes, (4, 6)):
        model = RBFN(**SETTINGS).fit(*load_dataset(HERE / 'data' / f'train{d}d.txt'))
        model.save(OUT_DIR / f'rbfn_{d}d.npz')
        for ax, (label, filename) in zip(row, TRACKS.items()):
            track = Track.load(HERE / 'data' / filename)
            records, status = simulate(track, model.predict_one, use_xy=(d == 6))
            steps = len(records) - 1
            print(f'{d}D | {label}: {status}, {steps} steps')
            draw(ax, track, records, f'{d}D | {label}\n{status}, {steps} steps')
            path = OUT_DIR / f'track{d}D_{Path(filename).stem}.txt'
            save_track_file(records, path, d)
            rows, dims = load_record_file(path)
            assert replay(track, rows, dims)[1] == status, '重播結果應與模擬一致'
    fig.tight_layout()
    fig.savefig(HERE.parent / 'docs' / 'rbfn_car.png', dpi=130)


if __name__ == '__main__':
    main()
