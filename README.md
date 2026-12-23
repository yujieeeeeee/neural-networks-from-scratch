# neural-networks-from-scratch

用 NumPy 從頭實作的類神經網路，附圖形介面。感知機更新、反向傳播、Adam、K-means 和 RBFN 都是自己寫的，沒有使用深度學習框架；scikit-learn 只用來切分資料和提供公開資料集。

## 1. 感知機視覺化工具

比較單層感知機和多層感知機（tanh、softmax、Adam）能學會哪些資料。上排是單層感知機，只能畫直線；下排是多層感知機。

![決策區域](docs/perceptron_regions.png)

```bash
cd perceptron
python app.py       # 圖形介面：調參數、看決策邊界與權重、旋轉三維資料、辨識 5×5 手繪數字
python compare.py   # 不開視窗，重新產生上圖和下表
```

測試集正確率（學習率 0.02、最多 500 epochs、24 個隱藏神經元、seed 42，約 1/3 資料作測試）：

| 資料集 | 維度 | 類別 | 單層感知機 | 多層感知機 |
| --- | ---: | ---: | ---: | ---: |
| linear | 2 | 2 | 100.0% | 100.0% |
| blobs3 | 2 | 3 | 100.0% | 100.0% |
| xor | 2 | 2 | 71.0% | 99.0% |
| circle | 2 | 2 | 66.0% | 100.0% |
| ring | 2 | 2 | 55.0% | 100.0% |
| moons | 2 | 2 | 80.0% | 100.0% |
| spirals | 2 | 2 | 49.5% | 99.0% |
| helix3d | 3 | 2 | 40.0% | 100.0% |
| iris | 4 | 3 | 90.0% | 92.0% |
| wine | 13 | 3 | 94.9% | 98.3% |

## 2. RBFN 自走車

車子只靠前、右前、左前三個距離感測器，由 RBFN 決定方向盤角度。模型模仿一個規則式駕駛在 S 形軌道上的 1,541 筆操作紀錄，之後在沒看過的 U 形軌道上也能抵達終點。

![自走車軌跡](docs/rbfn_car.png)

```bash
cd rbfn-car
python app.py                  # 圖形介面：訓練、模擬動畫、儲存與重播紀錄
python train.py                # 不開視窗，訓練並重新產生上圖
python make_training_data.py   # 重新產生訓練資料
```

- **4D**：輸入 3 個距離。**6D**：再加上車子的 x、y 座標。
- 中心點由 K-means 決定，輸出層權重用 ridge 最小平方求解，也可以再用梯度下降微調。
- 只測試了這兩條軌道，走道寬度也相同，不代表任何軌道都能通過。

## 安裝與測試

需要 Python 3.9 以上。

```bash
pip install -r requirements.txt
pip install pytest && python -m pytest
```

`perceptron/data` 的二維和螺旋資料由 `make_datasets.py` 產生；iris 和 wine 是 scikit-learn 內建的 UCI 公開資料集。
