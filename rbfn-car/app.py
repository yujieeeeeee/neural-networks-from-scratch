"""RBFN 自走車圖形介面。執行：python app.py"""
import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from car_sim import CAR_RADIUS, Track, load_record_file, replay, save_track_file, simulate
from rbfn import RBFN, load_dataset

matplotlib.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(APP_DIR, 'data')
DEFAULT_TRAIN = {4: os.path.join(DATA_DIR, 'train4d.txt'),
                 6: os.path.join(DATA_DIR, 'train6d.txt')}
DEFAULT_TRACK = os.path.join(DATA_DIR, 's_track.txt')


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('RBFN 自走車')
        self.geometry('1180x800')
        try:
            self.state('zoomed')
        except tk.TclError:
            pass
        self.track = Track.load(DEFAULT_TRACK)
        self.models = {4: None, 6: None}
        self.records, self.status, self.frame_i = [], '', 0
        self.anim_job = None
        self.dims = tk.IntVar(value=4)
        self.train_path = {4: DEFAULT_TRAIN[4], 6: DEFAULT_TRAIN[6]}
        self._build_controls()
        self._build_plot()
        self.draw_track()
        self.log('已載入預設軌道。請先「訓練模型」，再「開始模擬」。')

    # ---------------- 介面 ----------------
    def _build_controls(self):
        panel = ttk.Frame(self, padding=8)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        box = ttk.LabelFrame(panel, text='1. 軌道', padding=6)
        box.pack(fill=tk.X, pady=4)
        self.track_lbl = ttk.Label(box, text=os.path.basename(DEFAULT_TRACK))
        self.track_lbl.pack(anchor=tk.W)
        ttk.Button(box, text='載入軌道檔…', command=self.on_load_track).pack(fill=tk.X)

        box = ttk.LabelFrame(panel, text='2. 模型（RBFN）', padding=6)
        box.pack(fill=tk.X, pady=4)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        ttk.Radiobutton(row, text='4D（前右左）', variable=self.dims, value=4,
                        command=self.on_dims_change).pack(side=tk.LEFT)
        ttk.Radiobutton(row, text='6D（x y 前右左）', variable=self.dims, value=6,
                        command=self.on_dims_change).pack(side=tk.LEFT)
        self.train_lbl = ttk.Label(box, text=os.path.basename(self.train_path[4]))
        self.train_lbl.pack(anchor=tk.W)
        ttk.Button(box, text='選擇訓練資料…', command=self.on_pick_train).pack(fill=tk.X)

        self.params = {}
        grid = ttk.Frame(box)
        grid.pack(fill=tk.X, pady=4)
        for i, (key, label, default) in enumerate([
                ('n_centers', '中心數 K', '20'),
                ('sigma_scale', 'σ 倍率', '1.5'),
                ('ridge', 'Ridge λ', '0.001'),
                ('gd_epochs', 'GD 微調 epochs', '0'),
                ('lr', '學習率', '0.005'),
                ('seed', '亂數種子', '0')]):
            ttk.Label(grid, text=label).grid(row=i, column=0, sticky=tk.W)
            var = tk.StringVar(value=default)
            ttk.Entry(grid, textvariable=var, width=10).grid(row=i, column=1, sticky=tk.E)
            self.params[key] = var
        ttk.Button(box, text='訓練模型', command=self.on_train).pack(fill=tk.X)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        ttk.Button(row, text='儲存模型', command=self.on_save_model).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(row, text='載入模型', command=self.on_load_model).pack(side=tk.LEFT, expand=True, fill=tk.X)

        box = ttk.LabelFrame(panel, text='3. 模擬', padding=6)
        box.pack(fill=tk.X, pady=4)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        ttk.Button(row, text='開始模擬', command=self.on_run).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(row, text='停止', command=self.stop_anim).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(row, text='重設', command=self.on_reset).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Label(box, text='動畫速度（毫秒/步）').pack(anchor=tk.W)
        self.speed = tk.IntVar(value=60)
        ttk.Scale(box, from_=5, to=300, variable=self.speed, orient=tk.HORIZONTAL).pack(fill=tk.X)
        ttk.Button(box, text='儲存移動紀錄（track4D / track6D）', command=self.on_save_track).pack(fill=tk.X, pady=(4, 0))
        ttk.Button(box, text='讀取移動紀錄並重播…', command=self.on_replay).pack(fill=tk.X)

        box = ttk.LabelFrame(panel, text='即時數值', padding=6)
        box.pack(fill=tk.X, pady=4)
        self.info = {}
        for i, (key, label) in enumerate([('step', '時間步'), ('pos', '位置 (x, y)'),
                                          ('phi', '車身角度 φ'), ('theta', '方向盤 θ'),
                                          ('front', '前方距離'), ('right', '右方距離'),
                                          ('left', '左方距離'), ('status', '狀態')]):
            ttk.Label(box, text=label).grid(row=i, column=0, sticky=tk.W)
            var = tk.StringVar(value='-')
            ttk.Label(box, textvariable=var, font=('Consolas', 10, 'bold')).grid(row=i, column=1, sticky=tk.W, padx=6)
            self.info[key] = var

        self.log_box = tk.Text(panel, height=8, width=42, font=('Microsoft JhengHei', 9))
        self.log_box.pack(fill=tk.BOTH, expand=True, pady=4)

    def _build_plot(self):
        self.fig = Figure(figsize=(5, 5), layout='constrained')
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def log(self, msg):
        self.log_box.insert(tk.END, msg + '\n')
        self.log_box.see(tk.END)
        self.update_idletasks()

    # ---------------- 繪圖 ----------------
    def draw_track(self):
        ax = self.ax
        ax.clear()
        xs, ys = zip(*self.track.points)
        ax.plot(xs, ys, color='#2b5c8a', lw=2)
        x0, x1, y0, y1 = self.track.goal
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color='#f28e2b', alpha=0.6))
        ax.plot(*self.track.start_line(), color='black', lw=1)
        ax.set_aspect('equal')
        ax.set_xlim(min(xs) - 4, max(xs) + 4)
        ax.set_ylim(min(ys) - 4, max(ys) + 4)
        ax.grid(alpha=0.3)
        mode = '4D' if self.dims.get() == 4 else '6D'
        ax.set_title(f'RBFN 自走車（{mode}）')
        self.path_line, = ax.plot([], [], color='#7b4fa0', lw=1.5)
        self.car_patch = Circle(self.track.start[:2], CAR_RADIUS, fill=False, color='red', lw=2)
        ax.add_patch(self.car_patch)
        self.heading, = ax.plot([], [], color='red', lw=2)
        self.rays = [ax.plot([], [], ls='--', lw=1, color=c, label=lb)[0]
                     for c, lb in (('#d62728', '前方感測器'), ('#2ca02c', '右方感測器'), ('#1f77b4', '左方感測器'))]
        ax.legend(loc='lower right', fontsize=8)
        x, y, phi = self.track.start
        self._draw_car(x, y, phi, None)
        self.canvas.draw_idle()

    def _draw_car(self, x, y, phi, dists):
        self.car_patch.center = (x, y)
        r = math.radians(phi)
        self.heading.set_data([x, x + CAR_RADIUS * math.cos(r)], [y, y + CAR_RADIUS * math.sin(r)])
        for ray, off, d in zip(self.rays, (0, -45, 45), dists or (0, 0, 0)):
            a = math.radians(phi + off)
            d = 0 if not math.isfinite(d) else d
            ray.set_data([x, x + d * math.cos(a)], [y, y + d * math.sin(a)])

    def show_frame(self, i):
        x, y, f, r, l, th, phi = self.records[i]
        self.path_line.set_data([p[0] for p in self.records[:i + 1]], [p[1] for p in self.records[:i + 1]])
        self._draw_car(x, y, phi, (f, r, l))
        last = i == len(self.records) - 1
        self.info['step'].set(str(i))
        self.info['pos'].set(f'({x:.2f}, {y:.2f})')
        self.info['phi'].set(f'{phi:.2f}°')
        self.info['theta'].set(f'{th:.2f}°')
        self.info['front'].set(f'{f:.3f}')
        self.info['right'].set(f'{r:.3f}')
        self.info['left'].set(f'{l:.3f}')
        self.info['status'].set({'goal': '抵達終點 ✔', 'crash': '撞牆 ✘', 'timeout': '超過步數',
                                 'end': '紀錄結束'}.get(self.status, '') if last else '行駛中…')
        self.canvas.draw_idle()

    def animate(self):
        if self.frame_i >= len(self.records):
            self.anim_job = None
            return
        self.show_frame(self.frame_i)
        self.frame_i += 1
        self.anim_job = self.after(int(self.speed.get()), self.animate)

    def stop_anim(self):
        if self.anim_job:
            self.after_cancel(self.anim_job)
            self.anim_job = None

    def start_anim(self):
        self.stop_anim()
        self.draw_track()
        self.frame_i = 0
        self.animate()

    # ---------------- 事件 ----------------
    def on_dims_change(self):
        d = self.dims.get()
        self.train_lbl.config(text=os.path.basename(self.train_path[d]))
        self.stop_anim()
        self.records = []
        self.draw_track()

    def on_load_track(self):
        path = filedialog.askopenfilename(title='選擇軌道座標檔', filetypes=[('Text', '*.txt'), ('All', '*.*')])
        if not path:
            return
        try:
            self.track = Track.load(path)
        except Exception as e:
            messagebox.showerror('錯誤', f'無法讀取軌道檔：{e}')
            return
        self.track_lbl.config(text=os.path.basename(path))
        self.on_reset()
        self.log(f'已載入軌道：{path}')

    def on_pick_train(self):
        path = filedialog.askopenfilename(title='選擇訓練資料', filetypes=[('Text', '*.txt'), ('All', '*.*')])
        if path:
            self.train_path[self.dims.get()] = path
            self.train_lbl.config(text=os.path.basename(path))

    def on_train(self):
        d = self.dims.get()
        try:
            p = {k: float(v.get()) for k, v in self.params.items()}
            X, y = load_dataset(self.train_path[d])
        except Exception as e:
            messagebox.showerror('錯誤', str(e))
            return
        if X.shape[1] != d - 1:
            messagebox.showerror('錯誤', f'訓練資料欄位數為 {X.shape[1] + 1}，與 {d}D 模式不符')
            return
        self.log(f'--- 訓練 {d}D RBFN（{len(X)} 筆資料）---')
        model = RBFN(n_centers=int(p['n_centers']), sigma_scale=p['sigma_scale'], ridge=p['ridge'],
                     gd_epochs=int(p['gd_epochs']), lr=p['lr'], seed=int(p['seed']))
        self.config(cursor='watch')
        try:
            model.fit(X, y, log=self.log)
        finally:
            self.config(cursor='')
        self.models[d] = model
        self.log(f'{d}D 模型訓練完成。')

    def on_save_model(self):
        d = self.dims.get()
        if self.models[d] is None:
            messagebox.showinfo('提示', '請先訓練模型')
            return
        path = filedialog.asksaveasfilename(initialdir=APP_DIR, initialfile=f'rbfn_{d}d.npz',
                                            defaultextension='.npz')
        if path:
            self.models[d].save(path)
            self.log(f'模型已儲存：{path}')

    def on_load_model(self):
        path = filedialog.askopenfilename(initialdir=APP_DIR, filetypes=[('RBFN model', '*.npz')])
        if not path:
            return
        model = RBFN.load(path)
        d = len(model.x_mean) + 1
        self.models[d] = model
        self.dims.set(d)
        self.on_dims_change()
        self.log(f'已載入 {d}D 模型：{path}')

    def on_run(self):
        d = self.dims.get()
        if self.models[d] is None:
            messagebox.showinfo('提示', f'請先訓練 {d}D 模型')
            return
        self.records, self.status = simulate(self.track, self.models[d].predict_one, use_xy=(d == 6))
        self.records_dims = d
        self.log(f'{d}D 模擬結果：{self.status}，共 {len(self.records)} 步')
        self.start_anim()

    def on_reset(self):
        self.stop_anim()
        self.records = []
        self.draw_track()
        for v in self.info.values():
            v.set('-')

    def on_save_track(self):
        if not self.records or not hasattr(self, 'records_dims'):
            messagebox.showinfo('提示', '請先執行一次模擬')
            return
        d = self.records_dims
        if self.status != 'goal' and not messagebox.askyesno('確認', '這次沒有抵達終點，仍要儲存嗎？'):
            return
        path = filedialog.asksaveasfilename(initialdir=APP_DIR, initialfile=f'track{d}D.txt',
                                            defaultextension='.txt', filetypes=[('Text', '*.txt')])
        if path:
            save_track_file(self.records, path, d)
            self.log(f'已儲存 track{d}D：{path}')

    def on_replay(self):
        path = filedialog.askopenfilename(initialdir=APP_DIR, title='選擇移動紀錄檔（4D 或 6D）',
                                          filetypes=[('Text', '*.txt'), ('All', '*.*')])
        if not path:
            return
        try:
            rows, dims = load_record_file(path)
        except Exception as e:
            messagebox.showerror('錯誤', f'無法讀取紀錄檔：{e}')
            return
        self.records, self.status = replay(self.track, rows, dims)
        self.records_dims = dims
        self.log(f'重播 {os.path.basename(path)}（{dims}D，{len(rows)} 行）：{self.status}')
        self.start_anim()


if __name__ == '__main__':
    App().mainloop()
