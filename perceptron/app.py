"""感知機／多層感知機的圖形介面。執行：python app.py

介面刻意保持簡單：設定、訓練圖、測試圖、正確率與鍵結值。
"""

from __future__ import annotations

import math
import queue
import secrets
import threading
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

import numpy as np

from model import DIGITS_NAME, PLANAR_NAMES, LinearPerceptron, load_datasets, train_dataset


COLORS = ("#286c91", "#cf7535", "#6b8f50", "#a85f82", "#7564a8", "#b79a36")
BACKGROUND = "#f1f1f1"


DATA_DIR = Path(__file__).resolve().parent / "data"


def percent(value: float | None) -> str:
    return "不適用" if value is None else f"{value * 100:.1f}%"


def pale(color: str) -> str:
    """將類別顏色變淡，用作多層模型的分類區域底色。"""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(0.88 * 255 + 0.12 * channel):02x}" for channel in rgb)


class PerceptronApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("感知機視覺化工具")
        self.root.geometry("1150x830")
        self.root.minsize(890, 620)
        self.root.configure(bg=BACKGROUND)
        self.datasets = load_datasets(DATA_DIR)
        self.result = None
        self.messages = queue.Queue()
        self.training = False
        self.angle = 0.7
        self.tilt = 0.45
        self.drag_start = None
        self.digit_bits = [0] * 25

        # 內容高度可能超過螢幕；右側捲軸與滑鼠滾輪都能查看下方結果。
        outer = ttk.Frame(root)
        outer.pack(fill="both", expand=True)
        outer.pack_propagate(False)
        self.scroll_canvas = tk.Canvas(outer, width=1100, height=780,
                                       bg=BACKGROUND, highlightthickness=0)
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=self.scroll_canvas.yview)
        self.scroll_canvas.configure(yscrollcommand=scrollbar.set)
        self.scroll_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.body = ttk.Frame(self.scroll_canvas, padding=18)
        self.body_window = self.scroll_canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self.update_scroll_region)
        self.scroll_canvas.bind("<Configure>", self.resize_scroll_content)
        self.scroll_canvas.bind_all("<MouseWheel>", self.scroll_with_wheel)

        ttk.Label(self.body, text="感知機視覺化工具", font=("Microsoft JhengHei", 17, "bold")).pack(anchor="w", pady=(0, 14))
        self._build_settings()
        self._build_plots()
        self._build_results()
        self._build_number_panel()
        self.on_dataset_change()
        self.root.after(100, self.check_messages)

    def update_scroll_region(self, _event=None):
        """內容增減時更新可捲動範圍；相同範圍不重複設定。"""
        bounds = self.scroll_canvas.bbox(self.body_window)
        region = self.scroll_canvas.cget("scrollregion")
        current = tuple(int(float(number)) for number in region.split()) if region else None
        if bounds and bounds != current:
            self.scroll_canvas.configure(scrollregion=bounds)

    def resize_scroll_content(self, event):
        """最大寬度固定，視窗放大時圖形不會被拉得過寬。"""
        width = min(event.width, 1200)
        offset = max(0, (event.width - width) // 2)
        current = int(float(self.scroll_canvas.itemcget(self.body_window, "width")))
        if current != width:
            self.scroll_canvas.itemconfigure(self.body_window, width=width)
        if int(self.scroll_canvas.coords(self.body_window)[0]) != offset:
            self.scroll_canvas.coords(self.body_window, offset, 0)

    def scroll_with_wheel(self, event):
        if event.delta:
            steps = int(event.delta / 120) or (1 if event.delta > 0 else -1)
            self.scroll_canvas.yview_scroll(-steps, "units")

    def _field(self, parent, text, widget_class, row, column, span=1, **options):
        """建立一個標籤與輸入框，讓設定區排版一致。"""
        box = ttk.Frame(parent)
        box.grid(row=row, column=column, columnspan=span, sticky="ew", padx=7, pady=5)
        ttk.Label(box, text=text).pack(anchor="w", pady=(0, 3))
        widget = widget_class(box, **options)
        widget.pack(fill="x")
        return box, widget

    def _build_settings(self):
        frame = ttk.LabelFrame(self.body, text="訓練設定", padding=10)
        frame.pack(fill="x")
        for column in range(3):
            frame.columnconfigure(column, weight=1)

        self.dataset_groups = {
            "二維資料": [name for name in PLANAR_NAMES if name in self.datasets],
            "多維資料": sorted(name for name in self.datasets if name not in PLANAR_NAMES),
        }
        self.category_var = tk.StringVar(value="二維資料")
        _, category = self._field(frame, "資料類別", ttk.Combobox, 0, 0,
                                  textvariable=self.category_var, values=tuple(self.dataset_groups), state="readonly")
        category.bind("<<ComboboxSelected>>", lambda _event: self.on_category_change())
        names = self.dataset_groups[self.category_var.get()]
        self.dataset_var = tk.StringVar(value=names[0])
        _, self.dataset_box = self._field(frame, "資料集", ttk.Combobox, 0, 1,
                                          textvariable=self.dataset_var, values=names, state="readonly")
        self.dataset_box.bind("<<ComboboxSelected>>", lambda _event: self.on_dataset_change())

        self.model_var = tk.StringVar(value="單層感知機")
        _, model = self._field(frame, "模型", ttk.Combobox, 0, 2,
                               textvariable=self.model_var, values=("單層感知機", "多層感知機"), state="readonly")
        model.bind("<<ComboboxSelected>>", lambda _event: self.on_model_change())

        self.rate_var = tk.StringVar(value="0.02")
        self.epoch_var = tk.StringVar(value="500")
        self.target_var = tk.StringVar(value="100")
        self.hidden_var = tk.StringVar(value="24")
        self.seed_var = tk.StringVar(value="")
        self._field(frame, "學習率", ttk.Entry, 1, 0, textvariable=self.rate_var)
        self._field(frame, "最多訓練次數（epoch）", ttk.Entry, 1, 1, textvariable=self.epoch_var)
        self._field(frame, "目標訓練正確率（%）", ttk.Entry, 1, 2, textvariable=self.target_var)
        self.hidden_field, _ = self._field(frame, "隱藏層神經元", ttk.Entry, 2, 0, textvariable=self.hidden_var)
        self._field(frame, "隨機種子（留空＝每次重新切分）", ttk.Entry, 2, 1, textvariable=self.seed_var)
        self.train_button = ttk.Button(frame, text="開始訓練", command=self.start_training)
        self.train_button.grid(row=2, column=2, sticky="e", padx=7, pady=8)
        self.status_var = tk.StringVar(value="選擇資料集後，按「開始訓練」。")
        ttk.Label(self.body, textvariable=self.status_var, wraplength=980).pack(anchor="w", pady=(9, 13))

    def _build_plots(self):
        # 只有至少三維的資料才顯示二維／三維切換；二維資料維持原介面。
        self.view_frame = ttk.Frame(self.body)
        self.view_frame.pack(fill="x", pady=(0, 5))
        self.view_mode = tk.StringVar(value="二維")
        ttk.Label(self.view_frame, text="圖形顯示").pack(side="left")
        for mode in ("二維", "三維"):
            ttk.Radiobutton(self.view_frame, text=mode, value=mode,
                            variable=self.view_mode, command=self.on_view_change).pack(side="left", padx=(10, 0))

        self.axes_frame = ttk.Frame(self.body)
        self.axes_frame.pack(fill="x", pady=(0, 7))
        self.x_axis = tk.StringVar(value="第 1 維")
        self.y_axis = tk.StringVar(value="第 2 維")
        self.z_axis = tk.StringVar(value="第 3 維")
        ttk.Label(self.axes_frame, text="橫軸").pack(side="left")
        self.x_select = ttk.Combobox(self.axes_frame, textvariable=self.x_axis, width=9, state="readonly")
        self.x_select.pack(side="left", padx=(5, 16))
        ttk.Label(self.axes_frame, text="縱軸").pack(side="left")
        self.y_select = ttk.Combobox(self.axes_frame, textvariable=self.y_axis, width=9, state="readonly")
        self.y_select.pack(side="left", padx=5)
        self.z_label = ttk.Label(self.axes_frame, text="深度軸")
        self.z_select = ttk.Combobox(self.axes_frame, textvariable=self.z_axis, width=9, state="readonly")
        for box in (self.x_select, self.y_select, self.z_select):
            box.bind("<<ComboboxSelected>>", lambda _event: self.draw_plots())

        plots = ttk.Frame(self.body)
        self.plots_frame = plots
        plots.pack(fill="x")
        for column in range(2):
            plots.columnconfigure(column, weight=1)
        self.plot_canvases = []
        for column, title in enumerate(("訓練資料", "測試資料")):
            group = ttk.Frame(plots)
            group.grid(row=0, column=column, sticky="nsew", padx=(0, 9) if column == 0 else (9, 0))
            ttk.Label(group, text=title, font=("Microsoft JhengHei", 11, "bold")).pack(anchor="w", pady=(0, 5))
            canvas = tk.Canvas(group, width=520, height=350, bg="white", highlightbackground="#aaa", highlightthickness=1)
            canvas.pack(fill="x")
            canvas.bind("<ButtonPress-1>", self.begin_rotation)
            canvas.bind("<B1-Motion>", self.rotate_plot)
            canvas.bind("<Configure>", lambda _event: self.draw_plots())
            self.plot_canvases.append(canvas)
        self.legend_frame = ttk.Frame(self.body)
        self.legend_frame.pack(anchor="w", pady=(8, 1))
        self.plot_note_var = tk.StringVar(value="")
        self.plot_note_label = ttk.Label(self.body, textvariable=self.plot_note_var)
        self.plot_note_label.pack(anchor="w", pady=(0, 5))

    def _build_results(self):
        frame = ttk.LabelFrame(self.body, text="訓練結果", padding=10)
        self.results_frame = frame
        frame.pack(fill="x", pady=(8, 0))
        self.train_accuracy_var = tk.StringVar(value="—")
        self.test_accuracy_var = tk.StringVar(value="—")
        self.used_epochs_var = tk.StringVar(value="—")
        self.count_var = tk.StringVar(value="—")
        fields = (("訓練正確率", self.train_accuracy_var), ("測試正確率", self.test_accuracy_var),
                  ("實際訓練次數", self.used_epochs_var), ("訓練／測試筆數", self.count_var))
        for index, (label, value) in enumerate(fields):
            row, pair = divmod(index, 2)
            ttk.Label(frame, text=label).grid(row=row, column=pair * 2, sticky="w", padx=(5, 10), pady=4)
            ttk.Label(frame, textvariable=value, font=("Microsoft JhengHei", 10, "bold")).grid(row=row, column=pair * 2 + 1, sticky="w", padx=(0, 35), pady=4)
        self.detail_var = tk.StringVar(value="訓練後顯示模型、停止原因與鍵結值。")
        ttk.Label(frame, textvariable=self.detail_var, wraplength=980).grid(row=2, column=0, columnspan=4, sticky="w", padx=5, pady=(8, 5))
        ttk.Label(frame, text="鍵結值（第一個值是偏差值 bias）").grid(row=3, column=0, columnspan=4, sticky="w", padx=5)
        self.weights_text = scrolledtext.ScrolledText(frame, width=110, height=6, wrap="word", font=("Consolas", 9))
        self.weights_text.grid(row=4, column=0, columnspan=4, sticky="ew", padx=5, pady=(4, 0))
        self.weights_text.configure(state="disabled")
        frame.columnconfigure(3, weight=1)

    def _build_number_panel(self):
        self.number_frame = ttk.LabelFrame(self.body, text="數字辨識", padding=10)
        ttk.Label(self.number_frame, text="點選 5×5 方格可自訂測試圖案。", anchor="w").pack(anchor="w", pady=(0, 8))
        controls = ttk.Frame(self.number_frame)
        controls.pack(anchor="w", pady=(0, 8))
        self.template_var = tk.StringVar(value="範例 0")
        templates = ["自訂圖案"] + [f"範例 {i}" for i in range(4)]
        template = ttk.Combobox(controls, values=templates, textvariable=self.template_var, width=12, state="readonly")
        template.pack(side="left", padx=(0, 7))
        template.bind("<<ComboboxSelected>>", lambda _event: self.load_digit_template())
        ttk.Button(controls, text="清空方格", command=self.clear_digit).pack(side="left", padx=(0, 7))
        ttk.Button(controls, text="辨識數字", command=self.recognize_digit).pack(side="left")
        row = ttk.Frame(self.number_frame)
        row.pack(anchor="w")
        grid = ttk.Frame(row)
        grid.pack(side="left")
        self.digit_buttons = []
        for index in range(25):
            button = tk.Button(grid, width=2, height=1, relief="solid", bd=1,
                               command=lambda i=index: self.toggle_digit(i))
            button.grid(row=index // 5, column=index % 5, padx=1, pady=1)
            self.digit_buttons.append(button)
        self.digit_answer_var = tk.StringVar(value="先訓練 digits5x5.txt，再辨識數字。")
        ttk.Label(row, textvariable=self.digit_answer_var, font=("Microsoft JhengHei", 12)).pack(side="left", padx=20)
        ttk.Label(self.number_frame, text="digits5x5.txt 每個數字只有一筆原型，四筆都用於訓練，因此沒有獨立測試正確率。",
                  wraplength=1000).pack(anchor="w", pady=(9, 0))
        self.load_digit_template()

    def on_category_change(self):
        """切換資料類別時，只列出該類別的資料集。"""
        names = self.dataset_groups[self.category_var.get()]
        self.dataset_box.configure(values=names)
        self.dataset_var.set(names[0])
        self.on_dataset_change()

    def on_dataset_change(self):
        dataset = self.datasets[self.dataset_var.get()]
        nonlinear = dataset.name in {"xor.txt", "circle.txt", "ring.txt", "moons.txt", "spirals.txt", DIGITS_NAME}
        self.model_var.set("多層感知機" if nonlinear or dataset.x.shape[1] > 2 or len(np.unique(dataset.y)) > 2 else "單層感知機")
        self.on_model_change()
        self.result = None
        self.train_accuracy_var.set("—")
        self.test_accuracy_var.set("—")
        self.used_epochs_var.set("—")
        self.count_var.set("—")
        self.detail_var.set("訓練後顯示模型、停止原因與鍵結值。")
        self.set_weights("")
        for canvas in self.plot_canvases:
            canvas.delete("all")
        for child in self.legend_frame.winfo_children():
            child.destroy()
        self.plot_note_var.set("")
        self.status_var.set(f"已選擇 {dataset.name}（{self.category_var.get()}）；按「開始訓練」。")
        self.scroll_canvas.yview_moveto(0)
        if dataset.name == DIGITS_NAME:
            self.plots_frame.pack_forget()
            self.legend_frame.pack_forget()
            self.plot_note_label.pack_forget()
            self.number_frame.pack(fill="x", pady=(12, 0))
        else:
            self.number_frame.pack_forget()
            self.plots_frame.pack(fill="x", before=self.results_frame)
            self.legend_frame.pack(anchor="w", pady=(8, 1), before=self.results_frame)
            self.plot_note_label.pack(anchor="w", pady=(0, 5), before=self.results_frame)
        dimensions = dataset.x.shape[1]
        bonus_3d = self.category_var.get() == "多維資料" and dimensions >= 3 and dataset.name != DIGITS_NAME
        self.view_mode.set("三維" if bonus_3d and dimensions == 3 else "二維")
        if bonus_3d:
            self.view_frame.pack(fill="x", pady=(0, 5), before=self.plots_frame)
        else:
            self.view_frame.pack_forget()
        if (dimensions > 3 or bonus_3d) and dataset.name != DIGITS_NAME:
            labels = [f"第 {i + 1} 維" for i in range(dataset.x.shape[1])]
            self.x_select.configure(values=labels)
            self.y_select.configure(values=labels)
            self.z_select.configure(values=labels)
            self.x_axis.set(labels[0])
            self.y_axis.set(labels[1])
            self.z_axis.set(labels[2])
            self.axes_frame.pack(fill="x", pady=(0, 7), before=self.plot_canvases[0].master.master)
        else:
            self.axes_frame.pack_forget()
        self.on_view_change()

    def on_view_change(self):
        """切換多維資料的投影方式，不重新訓練模型。"""
        dataset = self.datasets[self.dataset_var.get()]
        self.drag_start = None
        if (self.category_var.get() == "多維資料" and dataset.x.shape[1] >= 3
                and dataset.name != DIGITS_NAME and self.view_mode.get() == "三維"):
            self.z_label.pack(side="left", padx=(16, 0))
            self.z_select.pack(side="left", padx=5)
        else:
            self.z_label.pack_forget()
            self.z_select.pack_forget()
        self.draw_plots()

    def on_model_change(self):
        if self.model_var.get().startswith("多層"):
            self.hidden_field.grid()
        else:
            self.hidden_field.grid_remove()

    def start_training(self):
        if self.training:
            return
        try:
            rate = float(self.rate_var.get())
            epochs = int(self.epoch_var.get())
            target = float(self.target_var.get())
            hidden = int(self.hidden_var.get())
            seed_text = self.seed_var.get().strip()
            if seed_text and (not seed_text.isascii() or not seed_text.isdigit()):
                raise ValueError("隨機種子須為 0 到 4294967295 的整數，或留空。")
            seed = int(seed_text) if seed_text else secrets.randbits(32)
            if not 0 < rate <= 1:
                raise ValueError("學習率須介於 0 與 1 之間。")
            if not 1 <= epochs <= 5000:
                raise ValueError("epoch 須為 1 到 5000 的整數。")
            if not 0 < target <= 100:
                raise ValueError("目標正確率須介於 0% 與 100% 之間。")
            if self.model_var.get().startswith("多層") and not 2 <= hidden <= 128:
                raise ValueError("隱藏層神經元須為 2 到 128 的整數。")
            if not 0 <= seed < 2**32:
                raise ValueError("隨機種子須為 0 到 4294967295 的整數，或留空。")
        except ValueError as error:
            messagebox.showerror("設定錯誤", str(error))
            return
        dataset = self.datasets[self.dataset_var.get()]
        kind = "mlp" if self.model_var.get().startswith("多層") else "linear"
        self.training = True
        self.train_button.configure(state="disabled")
        self.status_var.set(f"正在訓練 {dataset.name}…")

        # 訓練放到背景執行，避免視窗在較大的資料集上暫時無法操作。
        def worker():
            try:
                result = train_dataset(dataset, kind, rate, epochs, target / 100, hidden, seed,
                                       progress=lambda n: self.messages.put(("progress", n)))
                self.messages.put(("done", result))
            except Exception as error:
                self.messages.put(("error", str(error)))
        threading.Thread(target=worker, daemon=True).start()

    def check_messages(self):
        """Tkinter 元件只能在主執行緒更新，因此用佇列接收訓練結果。"""
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "progress":
                    self.status_var.set(f"正在訓練：epoch {value}…")
                elif kind == "done":
                    self.training = False
                    self.train_button.configure(state="normal")
                    self.show_result(value)
                elif kind == "error":
                    self.training = False
                    self.train_button.configure(state="normal")
                    self.status_var.set("訓練失敗")
                    messagebox.showerror("訓練失敗", value)
        except queue.Empty:
            pass
        self.root.after(100, self.check_messages)

    def show_result(self, result):
        self.result = result
        self.train_accuracy_var.set(percent(result.train_accuracy))
        self.test_accuracy_var.set(percent(result.test_accuracy))
        self.used_epochs_var.set(str(result.epochs))
        self.count_var.set(f"{len(result.train_indices)}／{len(result.test_indices)}")
        model_name = "單層感知機" if isinstance(result.model, LinearPerceptron) else "多層感知機"
        self.detail_var.set(f"模型：{model_name}；輸入維度：{result.dataset.x.shape[1]}；類別：{', '.join(map(str, result.labels))}；隨機種子：{result.seed}；停止原因：{result.stop_reason}")
        self.set_weights(self.format_weights(result))
        if len(result.test_indices) == 1:
            index = result.test_indices[0]
            actual = result.dataset.y[index]
            predicted = result.predict_labels(result.dataset.x[index])[0]
            detail = f"測試只有 1 筆：正確類別 {actual}、辨識類別 {predicted}，所以正確率為 {percent(result.test_accuracy)}。"
            self.status_var.set(f"{result.dataset.name} 訓練完成；{detail}")
        else:
            self.status_var.set(f"{result.dataset.name} 訓練完成。")
        self.draw_plots()

    def set_weights(self, text):
        self.weights_text.configure(state="normal")
        self.weights_text.delete("1.0", "end")
        self.weights_text.insert("1.0", text)
        self.weights_text.configure(state="disabled")

    def format_weights(self, result) -> str:
        """列出模型實際學到的鍵結值，供記錄與分析。"""
        model = result.model
        if isinstance(model, LinearPerceptron):
            return "\n".join(
                f"類別 {label}：bias={row[0]:.5f}；" + ", ".join(f"w{i}={value:.5f}" for i, value in enumerate(row[1:], 1))
                for label, row in zip(result.labels, model.weights)
            )
        lines = ["輸入 → 隱藏層（每列一個神經元）："]
        for j in range(model.b1.size):
            values = np.r_[model.b1[j], model.w1[:, j]]
            lines.append(f"h{j + 1}: " + ", ".join(f"{value:.4f}" for value in values))
        lines.append("隱藏層 → 輸出層（每列一個類別）：")
        for j, label in enumerate(result.labels):
            values = np.r_[model.b2[j], model.w2[:, j]]
            lines.append(f"類別 {label}: " + ", ".join(f"{value:.4f}" for value in values))
        return "\n".join(lines)

    def draw_plots(self):
        if self.result is None:
            return
        dataset = self.result.dataset
        if dataset.name == DIGITS_NAME:
            return
        # Canvas 改變大小時會重新繪圖；先清掉舊圖例，避免文字一直重複新增。
        for child in self.legend_frame.winfo_children():
            child.destroy()
        dimensions = dataset.x.shape[1]
        show_3d = (self.category_var.get() == "多維資料" and dimensions >= 3
                   and self.view_mode.get() == "三維")
        if show_3d:
            columns = tuple(int(axis.get().split()[1]) - 1 for axis in
                            (self.x_axis, self.y_axis, self.z_axis))
            if len(set(columns)) != 3:
                for canvas in self.plot_canvases:
                    canvas.delete("all")
                    canvas.create_text(260, 175, text="請為三個座標軸選擇不同的維度。", fill="#555")
                self.plot_note_var.set("三維圖需要三個不同的維度。")
            else:
                self.plot_3d(self.plot_canvases[0], self.result.train_indices, False, columns)
                self.plot_3d(self.plot_canvases[1], self.result.test_indices, True, columns)
                note = f"三維圖顯示第 {columns[0] + 1}、{columns[1] + 1}、{columns[2] + 1} 維，可用滑鼠拖曳旋轉。"
                if dimensions > 3:
                    note += f" 模型訓練與辨識仍使用全部 {dimensions} 維資料。"
                self.plot_note_var.set(note)
        else:
            use_axes = self.category_var.get() == "多維資料" and dimensions >= 3
            x_col = int(self.x_axis.get().split()[1]) - 1 if use_axes else 0
            y_col = int(self.y_axis.get().split()[1]) - 1 if use_axes else 1
            self.plot_2d(self.plot_canvases[0], self.result.train_indices, False, x_col, y_col)
            self.plot_2d(self.plot_canvases[1], self.result.test_indices, True, x_col, y_col)
            if dimensions > 2:
                self.plot_note_var.set(f"二維圖顯示第 {x_col + 1}、{y_col + 1} 維；模型訓練與辨識仍使用全部 {dimensions} 維資料。")
            elif isinstance(self.result.model, LinearPerceptron):
                self.plot_note_var.set("黑色線是感知機學到的分類直線。")
            else:
                self.plot_note_var.set("淡色區域與邊界線是多層感知機的分類結果。")
        for i, label in enumerate(self.result.labels):
            tk.Label(self.legend_frame, text=f"● 類別 {label}", fg=COLORS[i % len(COLORS)],
                     bg=BACKGROUND).pack(side="left", padx=(0, 12))
        ttk.Label(self.legend_frame, text="訓練圖：實際類別　測試圖：辨識類別　紅叉：辨識錯誤", wraplength=650).pack(side="left")

    def plot_2d(self, canvas, indices, is_test, x_col, y_col):
        """訓練圖畫實際類別；測試圖畫辨識類別並標出錯誤點。"""
        canvas.delete("all")
        result = self.result
        w, h = max(canvas.winfo_width(), 520), max(canvas.winfo_height(), 350)
        pad = 42
        points = result.dataset.x
        xmin, xmax = points[:, x_col].min(), points[:, x_col].max()
        ymin, ymax = points[:, y_col].min(), points[:, y_col].max()
        dx, dy = (xmax - xmin or 1) * .12, (ymax - ymin or 1) * .12
        xmin, xmax, ymin, ymax = xmin - dx, xmax + dx, ymin - dy, ymax + dy
        px = lambda x: pad + (x - xmin) / (xmax - xmin) * (w - 2 * pad)
        py = lambda y: h - pad - (y - ymin) / (ymax - ymin) * (h - 2 * pad)

        # 二維資料需要顯示分類線；多層模型則顯示非直線的分類區域。
        if points.shape[1] == 2 and x_col != y_col:
            if isinstance(result.model, LinearPerceptron) and len(result.labels) == 2:
                self.draw_line_boundary(canvas, px, py, xmin, xmax, ymin, ymax)
            elif not isinstance(result.model, LinearPerceptron):
                self.draw_regions(canvas, px, py, xmin, xmax, ymin, ymax)

        canvas.create_rectangle(pad, pad, w - pad, h - pad, outline="#888")
        for i in range(5):
            x = pad + i * (w - 2 * pad) / 4
            y = pad + i * (h - 2 * pad) / 4
            canvas.create_line(x, pad, x, h - pad, fill="#e6e6e6")
            canvas.create_line(pad, y, w - pad, y, fill="#e6e6e6")
            canvas.create_text(x, h - 20, text=f"{xmin + i * (xmax - xmin) / 4:.1f}", fill="#666", font=("Arial", 9))
            canvas.create_text(20, y, text=f"{ymax - i * (ymax - ymin) / 4:.1f}", fill="#666", font=("Arial", 9))

        if len(indices):
            predicted = result.predict_labels(points[indices])
            for index, answer in zip(indices, predicted):
                actual = result.dataset.y[index]
                label = answer if is_test else actual
                color = COLORS[int(np.where(result.labels == label)[0][0]) % len(COLORS)]
                x, y = px(points[index, x_col]), py(points[index, y_col])
                radius = 2.5 if len(indices) > 1000 else 4
                canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                   fill="white" if is_test else color, outline=color, width=2 if is_test else 1)
                if answer != actual:
                    canvas.create_line(x - 5, y - 5, x + 5, y + 5, fill="#b32626", width=2)
                    canvas.create_line(x + 5, y - 5, x - 5, y + 5, fill="#b32626", width=2)
        else:
            canvas.create_text(w / 2, h / 2, text="無獨立測試資料", fill="#555")

    def draw_line_boundary(self, canvas, px, py, xmin, xmax, ymin, ymax):
        """將權重轉回原始座標，只畫分類線落在座標框內的部分。"""
        result = self.result
        difference = result.model.weights[1] - result.model.weights[0]
        bias = difference[0] - np.sum(difference[1:] * result.mean / result.scale)
        slope_x = difference[1] / result.scale[0]
        slope_y = difference[2] / result.scale[1]
        intersections = []
        # 分別求直線與座標框四個邊的交點，排除框外的點。
        if abs(slope_y) > 1e-10:
            for x in (xmin, xmax):
                y = (-bias - slope_x * x) / slope_y
                if ymin <= y <= ymax:
                    intersections.append((x, y))
        if abs(slope_x) > 1e-10:
            for y in (ymin, ymax):
                x = (-bias - slope_y * y) / slope_x
                if xmin <= x <= xmax:
                    intersections.append((x, y))
        unique = []
        for point in intersections:
            if not any(np.allclose(point, previous) for previous in unique):
                unique.append(point)
        if len(unique) >= 2:
            (x1, y1), (x2, y2) = max(
                ((a, b) for a in unique for b in unique),
                key=lambda pair: (pair[0][0] - pair[1][0]) ** 2 + (pair[0][1] - pair[1][1]) ** 2,
            )
            canvas.create_line(px(x1), py(y1), px(x2), py(y2), fill="black", width=2)

    def draw_regions(self, canvas, px, py, xmin, xmax, ymin, ymax):
        """用網格取樣多層模型，畫出分類背景及分界。"""
        result = self.result
        nx, ny = 46, 30
        xs = xmin + (np.arange(nx) + .5) / nx * (xmax - xmin)
        ys = ymax - (np.arange(ny) + .5) / ny * (ymax - ymin)
        xx, yy = np.meshgrid(xs, ys)
        samples = np.column_stack((xx.ravel(), yy.ravel()))
        classified = result.model.predict(result.normalize(samples)).reshape(ny, nx)
        cell_w = (px(xmax) - px(xmin)) / nx
        cell_h = (py(ymin) - py(ymax)) / ny
        for row in range(ny):
            for col in range(nx):
                x1 = px(xmin) + col * cell_w
                y1 = py(ymax) + row * cell_h
                color = pale(COLORS[int(classified[row, col]) % len(COLORS)])
                canvas.create_rectangle(x1, y1, x1 + cell_w + 1, y1 + cell_h + 1, fill=color, outline=color)
                if col and classified[row, col] != classified[row, col - 1]:
                    canvas.create_line(x1, y1, x1, y1 + cell_h, fill="#333")
                if row and classified[row, col] != classified[row - 1, col]:
                    canvas.create_line(x1, y1, x1 + cell_w, y1, fill="#333")

    def plot_3d(self, canvas, indices, is_test, columns):
        """選三個輸入維度投影到螢幕；分類預測仍使用完整輸入。"""
        canvas.delete("all")
        result = self.result
        all_points = result.dataset.x
        points = all_points[:, columns]
        w, h = max(canvas.winfo_width(), 520), max(canvas.winfo_height(), 350)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        radius = (points.max(axis=0) - points.min(axis=0)) / 2
        radius[radius == 0] = 1
        ca, sa = math.cos(self.angle), math.sin(self.angle)
        ct, st = math.cos(self.tilt), math.sin(self.tilt)

        def project(point):
            x, y, z = (point - center) / radius
            rx, rz = x * ca - z * sa, x * sa + z * ca
            ry = y * ct - rz * st
            return w / 2 + rx * w * .29, h / 2 - ry * h * .33, y * st + rz * ct

        origin = project(center)
        for axis, name, color in ((0, "X", "#6d8393"), (1, "Y", "#739276"), (2, "Z", "#aa8b70")):
            end = center.copy()
            end[axis] += radius[axis]
            x, y, _ = project(end)
            canvas.create_line(origin[0], origin[1], x, y, fill=color, width=2)
            canvas.create_text(x + 9, y - 9, text=f"{name}（第 {columns[axis] + 1} 維）", fill=color)
        if not len(indices):
            canvas.create_text(w / 2, h / 2, text="無獨立測試資料", fill="#555")
            return
        predictions = result.predict_labels(all_points[indices])
        ordered = sorted(((project(points[index]), index, answer) for index, answer in zip(indices, predictions)), key=lambda item: item[0][2])
        for (x, y, _depth), index, answer in ordered:
            actual = result.dataset.y[index]
            label = answer if is_test else actual
            color = COLORS[int(np.where(result.labels == label)[0][0]) % len(COLORS)]
            canvas.create_oval(x - 4, y - 4, x + 4, y + 4,
                               fill="white" if is_test else color, outline=color, width=2 if is_test else 1)
            if answer != actual:
                canvas.create_line(x - 5, y - 5, x + 5, y + 5, fill="#b32626", width=2)
                canvas.create_line(x + 5, y - 5, x - 5, y + 5, fill="#b32626", width=2)

    def begin_rotation(self, event):
        if (self.result and self.category_var.get() == "多維資料"
                and self.result.dataset.x.shape[1] >= 3 and self.view_mode.get() == "三維"):
            self.drag_start = (event.x, event.y)

    def rotate_plot(self, event):
        if self.drag_start is None:
            return
        last_x, last_y = self.drag_start
        self.angle += (event.x - last_x) * .01
        self.tilt = max(-1.4, min(1.4, self.tilt + (event.y - last_y) * .01))
        self.drag_start = (event.x, event.y)
        self.draw_plots()

    def load_digit_template(self):
        value = self.template_var.get()
        if value.startswith("範例 "):
            label = int(value.split()[1])
            dataset = self.datasets[DIGITS_NAME]
            self.digit_bits = dataset.x[np.flatnonzero(dataset.y == label)[0]].astype(int).tolist()
        self.refresh_digit_grid()

    def refresh_digit_grid(self):
        for bit, button in zip(self.digit_bits, self.digit_buttons):
            button.configure(bg="#3a6685" if bit else "white", activebackground="#3a6685" if bit else "white")

    def toggle_digit(self, index):
        self.digit_bits[index] = 1 - self.digit_bits[index]
        self.template_var.set("自訂圖案")
        self.refresh_digit_grid()

    def clear_digit(self):
        self.digit_bits = [0] * 25
        self.template_var.set("自訂圖案")
        self.refresh_digit_grid()

    def recognize_digit(self):
        if not self.result or self.result.dataset.name != DIGITS_NAME:
            self.digit_answer_var.set("請先訓練 digits5x5.txt。")
            return
        x = np.array(self.digit_bits, dtype=float)
        answer = int(self.result.predict_labels(x)[0])
        self.digit_answer_var.set(f"辨識結果：{answer}")


def main():
    root = tk.Tk()
    try:
        PerceptronApp(root)
    except Exception as error:
        messagebox.showerror("啟動失敗", str(error))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
