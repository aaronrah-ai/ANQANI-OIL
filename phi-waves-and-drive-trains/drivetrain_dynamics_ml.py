import math


class DrivetrainDynamicsRegressor:
    def __init__(self, l2_reg=1e-6):
        self.l2_reg = l2_reg
        self.weights = [0.0, 0.0, 0.0, 0.0]

    def _features(self, state):
        # state = (rpm, gear_ratio, velocity)
        rpm, gear_ratio, v = state
        drive_torque_proxy = rpm / max(gear_ratio, 1e-6)
        rolling_drag = -v
        aero_drag = -(v ** 2)
        cubic_load = -(v ** 3)
        return [drive_torque_proxy, rolling_drag, aero_drag, cubic_load]

    def _solve_linear(self, A, B):
        n = len(B)
        M = [row[:] + [B[i]] for i, row in enumerate(A)]
        for i in range(n):
            pivot_row = max(range(i, n), key=lambda r: abs(M[r][i]))
            M[i], M[pivot_row] = M[pivot_row], M[i]
            pivot = M[i][i]
            for j in range(i, n + 1):
                M[i][j] /= pivot
            for k in range(n):
                if k != i:
                    factor = M[k][i]
                    for j in range(i, n + 1):
                        M[k][j] -= factor * M[i][j]
        return [M[i][n] for i in range(n)]

    def fit(self, X_states, net_accelerations):
        ATA = [[0.0] * 4 for _ in range(4)]
        ATy = [0.0] * 4
        for state, acc in zip(X_states, net_accelerations):
            f = self._features(state)
            for i in range(4):
                ATy[i] += f[i] * acc
                for j in range(4):
                    ATA[i][j] += f[i] * f[j]
        for i in range(4):
            ATA[i][i] += self.l2_reg
        self.weights = self._solve_linear(ATA, ATy)
        return self

    def predict(self, X_states):
        return [
            sum(w * feat for w, feat in zip(self.weights, self._features(s)))
            for s in X_states
        ]

    def score(self, X_states, net_accelerations):
        preds = self.predict(X_states)
        mean_y = sum(net_accelerations) / len(net_accelerations)
        ss_res = sum((yt - yp) ** 2 for yt, yp in zip(net_accelerations, preds))
        ss_tot = sum((yt - mean_y) ** 2 for yt in net_accelerations)
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0


if __name__ == "__main__":
    # (RPM, total_gear_ratio, velocity_m_s)
    X_train = [
        (2500, 12.0, 5.0),
        (4000, 12.0, 10.0),
        (3500, 7.5, 18.0),
        (5000, 7.5, 26.0),
        (4200, 4.5, 35.0),
        (6000, 4.5, 48.0),
    ]
    y_acc = [
        0.015 * (rpm / gr) - 0.04 * v - 0.0018 * (v ** 2) - 0.00001 * (v ** 3)
        for rpm, gr, v in X_train
    ]

    drive_ml = DrivetrainDynamicsRegressor().fit(X_train, y_acc)
    test_state = [(5500, 6.0, 30.0)]
    print(f"Page 32 Weights (Drive, v, v^2, v^3): {[round(w, 6) for w in drive_ml.weights]}")
    print(f"R^2 Score: {drive_ml.score(X_train, y_acc):.6f} | Net Accel Pred: {drive_ml.predict(test_state)[0]:.4f} m/s^2")
