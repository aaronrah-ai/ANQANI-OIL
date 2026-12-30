import math


class PythagoreanPhiRegressor:
    """
    Page 121 ML Model: Learns target mappings using Pythagorean-65/4
    hypotenuse scaling and Golden Ratio (0.5 + sqrt(1.25)) geometric features.
    """

    def __init__(self, reg=1e-4):
        self.reg = float(reg)
        self.phi = 0.5 + math.sqrt(1.25)
        self.base_65_4 = math.sqrt(65.0 / 4.0)
        self.quarter_65_16 = math.sqrt(65.0 / 16.0)
        self.weights = []

    def _features(self, x):
        x = float(x)
        # Pythagorean hypotenuse projections from Page 121
        hyp_half_leg = math.hypot(x, 0.5)
        hyp_quarter_leg = math.hypot(x * 0.5, 0.25)
        theta = math.atan2(hyp_half_leg, 2.0)
        return [
            1.0,
            x,
            hyp_half_leg,
            hyp_quarter_leg * (self.quarter_65_16 / self.base_65_4),
            theta * self.phi,
        ]

    def _solve(self, A, b):
        n = len(b)
        M = [row[:] + [b[i]] for i, row in enumerate(A)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            for r in range(col + 1, n):
                f = M[r][col] / M[col][col]
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
        w = [0.0] * n
        for i in range(n - 1, -1, -1):
            w[i] = (M[i][n] - sum(M[i][j] * w[j] for j in range(i + 1, n))) / M[i][i]
        return w

    def fit(self, X_train, y_train):
        Phi_mat = [self._features(x) for x in X_train]
        m = len(Phi_mat[0])
        ATA = [[0.0] * m for _ in range(m)]
        ATy = [0.0] * m
        for row, y in zip(Phi_mat, y_train):
            for i in range(m):
                ATy[i] += row[i] * float(y)
                for j in range(m):
                    ATA[i][j] += row[i] * row[j]
        for i in range(m):
            ATA[i][i] += self.reg
        self.weights = self._solve(ATA, ATy)
        return self

    def predict(self, X_test):
        return [sum(w * f for w, f in zip(self.weights, self._features(x))) for x in X_test]


if __name__ == "__main__":
    print("=== PAGE 121 ML: PYTHAGOREAN-PHI REGRESSOR ===")
    X = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [1.618, 2.016, 3.041, 4.031, 5.025]

    model = PythagoreanPhiRegressor().fit(X, y)
    preds = model.predict([2.5, 4.0, 6.0])
    for x_in, p in zip([2.5, 4.0, 6.0], preds):
        print(f"Input x = {x_in} -> Predicted Hypotenuse/Target = {p:.6f}")
