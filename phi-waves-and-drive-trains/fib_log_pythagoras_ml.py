import math


class FibLogPythagoreanRegressor:
    def __init__(self, l2_reg=1e-6):
        self.l2_reg = l2_reg
        self.phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.weights = [0.0, 0.0, 0.0]

    def _features(self, pair):
        a, b = pair
        pyth = math.hypot(a, b)
        log_sq = math.log(a * a + b * b + 1.0)
        fib_scale = self.phi ** ((a + b) / 4.0)
        return [pyth, log_sq, fib_scale]

    def _solve_3x3(self, A, B):
        M = [row[:] + [B[i]] for i, row in enumerate(A)]
        for i in range(3):
            pivot = M[i][i]
            for j in range(i, 4):
                M[i][j] /= pivot
            for k in range(3):
                if k != i:
                    factor = M[k][i]
                    for j in range(i, 4):
                        M[k][j] -= factor * M[i][j]
        return [M[i][3] for i in range(3)]

    def fit(self, X_pairs, y):
        ATA = [[0.0] * 3 for _ in range(3)]
        ATy = [0.0] * 3
        for pair, target in zip(X_pairs, y):
            f = self._features(pair)
            for i in range(3):
                ATy[i] += f[i] * target
                for j in range(3):
                    ATA[i][j] += f[i] * f[j]
        for i in range(3):
            ATA[i][i] += self.l2_reg
        self.weights = self._solve_3x3(ATA, ATy)
        return self

    def predict(self, X_pairs):
        return [
            sum(w * feat for w, feat in zip(self.weights, self._features(pair)))
            for pair in X_pairs
        ]

    def score(self, X_pairs, y):
        preds = self.predict(X_pairs)
        mean_y = sum(y) / len(y)
        ss_res = sum((yt - yp) ** 2 for yt, yp in zip(y, preds))
        ss_tot = sum((yt - mean_y) ** 2 for yt in y)
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0


if __name__ == "__main__":
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    X_train = [(1, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 13)]
    y_train = [
        0.8 * math.hypot(a, b) + 1.5 * math.log(a * a + b * b + 1.0) + 0.4 * (phi ** ((a + b) / 4.0))
        for a, b in X_train
    ]

    model = FibLogPythagoreanRegressor().fit(X_train, y_train)
    preds = model.predict([(13, 21)])

    print(f"Page 27 Weights: {[round(w, 4) for w in model.weights]}")
    print(f"R^2 Score: {model.score(X_train, y_train):.6f} | Test (13, 21) Pred: {preds[0]:.4f}")
