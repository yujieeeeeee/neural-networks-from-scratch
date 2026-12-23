"""RBFN（Radial Basis Function Network），只使用 numpy 自行實作。

F(x) = sum_j w_j * exp(-||x - m_j||^2 / (2 sigma_j^2)) + w_0

訓練分兩階段：
  1. K-means 決定高斯基底中心 m_j，sigma_j 取該中心到最近 P 個中心的平均距離
  2. 輸出層權重 w：以虛擬反矩陣（加上 ridge 正則化）解最小平方，
     之後可選擇再用梯度下降同時微調 w、m、sigma
"""
import numpy as np


def load_dataset(path):
    data = np.loadtxt(path)
    return data[:, :-1], data[:, -1]


def kmeans(X, k, rng, iters=100):
    # k-means++ 初始化
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    centers = np.array(centers)
    for _ in range(iters):
        labels = ((X[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
        new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centers[j]
                        for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return centers


class RBFN:
    def __init__(self, n_centers=20, sigma_scale=1.0, ridge=1e-3, p_neighbors=2,
                 gd_epochs=0, lr=0.01, seed=0):
        self.n_centers = n_centers
        self.sigma_scale = sigma_scale
        self.ridge = ridge
        self.p_neighbors = p_neighbors
        self.gd_epochs = gd_epochs
        self.lr = lr
        self.seed = seed

    # ----- 前處理：輸入 z-score 標準化，輸出縮放到 [-1, 1] -----
    def _norm(self, X):
        return (np.asarray(X, dtype=float) - self.x_mean) / self.x_std

    def _phi(self, Xn):
        d2 = ((Xn[:, None, :] - self.centers[None]) ** 2).sum(-1)
        return np.exp(-d2 / (2 * self.sigmas[None] ** 2))

    def fit(self, X, y, log=print):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        self.x_mean, self.x_std = X.mean(0), X.std(0) + 1e-8
        self.y_scale = 40.0
        Xn, yn = self._norm(X), np.asarray(y, dtype=float) / self.y_scale

        self.centers = kmeans(Xn, self.n_centers, rng)
        cd = np.sqrt(((self.centers[:, None] - self.centers[None]) ** 2).sum(-1))
        cd.sort(axis=1)
        p = min(self.p_neighbors, self.n_centers - 1)
        self.sigmas = np.maximum(cd[:, 1:p + 1].mean(1) * self.sigma_scale, 1e-3)

        self._solve_weights(Xn, yn)
        log(f'[最小平方] 訓練 RMSE = {self.rmse(X, y):.4f} 度')

        for ep in range(1, self.gd_epochs + 1):
            self._gd_epoch(Xn, yn, rng)
            if ep % max(1, self.gd_epochs // 5) == 0 or ep == self.gd_epochs:
                log(f'[梯度下降] epoch {ep}: RMSE = {self.rmse(X, y):.4f} 度')
        return self

    def _solve_weights(self, Xn, yn):
        G = np.hstack([self._phi(Xn), np.ones((len(Xn), 1))])
        A = G.T @ G + self.ridge * np.eye(G.shape[1])
        w = np.linalg.solve(A, G.T @ yn)
        self.weights, self.bias = w[:-1], w[-1]

    def _gd_epoch(self, Xn, yn, rng):
        """逐筆（線上）梯度下降，同時更新 w、m、sigma。"""
        for i in rng.permutation(len(Xn)):
            x = Xn[i]
            diff = x - self.centers
            d2 = (diff ** 2).sum(1)
            g = np.exp(-d2 / (2 * self.sigmas ** 2))
            err = yn[i] - (g @ self.weights + self.bias)
            common = err * self.weights * g
            self.weights += self.lr * err * g
            self.bias += self.lr * err
            self.centers += self.lr * (common / self.sigmas ** 2)[:, None] * diff
            self.sigmas += self.lr * common * d2 / self.sigmas ** 3
            self.sigmas = np.maximum(self.sigmas, 1e-3)

    def predict(self, X):
        Xn = self._norm(np.atleast_2d(X))
        return (self._phi(Xn) @ self.weights + self.bias) * self.y_scale

    def predict_one(self, x):
        return float(self.predict(x)[0])

    def rmse(self, X, y):
        return float(np.sqrt(np.mean((self.predict(X) - y) ** 2)))

    def save(self, path):
        np.savez(path, centers=self.centers, sigmas=self.sigmas, weights=self.weights,
                 bias=self.bias, x_mean=self.x_mean, x_std=self.x_std, y_scale=self.y_scale)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        m = cls(n_centers=len(d['centers']))
        for k in d.files:
            setattr(m, k, d[k] if d[k].ndim else float(d[k]))
        return m
