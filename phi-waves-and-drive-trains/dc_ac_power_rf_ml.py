import math


class DcAcRfPowerRegressor:
    def __init__(self, f0=100e6, q_factor=25.0, l2_reg=1e-6):
        self.f0 = f0
        self.q_factor = q_factor
        self.l2_reg = l2_reg
        self.weights = [0.0, 0.0, 0.0]

    def _features(self, sample):
        # sample = (v_dc, v_ac_rms, freq_hz)
        v_dc, v_ac, freq = sample
        dc_feedback = v_dc
        ac_power_term = (v_ac ** 2) / 2.0
        detune = (freq / self.f0) - (self.f0 / freq)
        rf_resonance = 1.0 / math.sqrt(1.0 + (self.q_factor * detune) ** 2)
        return [dc_feedback, ac_power_term, rf_resonance]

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

    def fit(self, X_samples, power_outputs):
        ATA = [[0.0] * 3 for _ in range(3)]
        ATy = [0.0] * 3
        for sample, target in zip(X_samples, power_outputs):
            f = self._features(sample)
            for i in range(3):
                ATy[i] += f[i] * target
                for j in range(3):
                    ATA[i][j] += f[i] * f[j]
        for i in range(3):
            ATA[i][i] += self.l2_reg
        self.weights = self._solve_3x3(ATA, ATy)
        return self

    def predict(self, X_samples):
        return [
            sum(w * feat for w, feat in zip(self.weights, self._features(s)))
            for s in X_samples
        ]

    def score(self, X_samples, power_outputs):
        preds = self.predict(X_samples)
        mean_y = sum(power_outputs) / len(power_outputs)
        ss_res = sum((yt - yp) ** 2 for yt, yp in zip(power_outputs, preds))
        ss_tot = sum((yt - mean_y) ** 2 for yt in power_outputs)
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0


if __name__ == "__main__":
    f0 = 100e6
    q = 25.0
    X_train = [
        (12.0, 5.0, 95e6),
        (12.0, 5.0, 99e6),
        (12.0, 5.0, 100e6),
        (15.0, 8.0, 101e6),
        (15.0, 8.0, 105e6),
        (24.0, 10.0, 100e6),
    ]
    y_train = [
        1.2 * v_dc + 0.05 * ((v_ac ** 2) / 2.0) + 50.0 / math.sqrt(1.0 + (q * ((f / f0) - (f0 / f))) ** 2)
        for v_dc, v_ac, f in X_train
    ]

    rf_ml = DcAcRfPowerRegressor(f0=f0, q_factor=q).fit(X_train, y_train)
    test_sample = [(18.0, 6.0, 100e6)]
    print(f"Page 30 Weights (DC, AC, RF_Peak): {[round(w, 4) for w in rf_ml.weights]}")
    print(f"R^2 Score: {rf_ml.score(X_train, y_train):.6f} | Resonant Power Pred: {rf_ml.predict(test_sample)[0]:.4f} W")
