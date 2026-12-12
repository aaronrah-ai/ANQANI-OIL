import math


class PhiAcousticWaveLearner:
    def __init__(self, omega=2.0 * math.pi, l2_reg=1e-6):
        self.omega = omega
        self.l2_reg = l2_reg
        self.phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.weights = [0.0, 0.0, 0.0]

    def _features(self, t):
        log_phi = math.log(t + 1.0) / math.log(self.phi)
        fund_wave = math.cos(self.omega * t)
        phi_harmonic = math.cos(self.phi * self.omega * t)
        return [log_phi, fund_wave, phi_harmonic]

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

    def fit(self, times, amplitudes):
        ATA = [[0.0] * 3 for _ in range(3)]
        ATy = [0.0] * 3
        for t, amp in zip(times, amplitudes):
            f = self._features(t)
            for i in range(3):
                ATy[i] += f[i] * amp
                for j in range(3):
                    ATA[i][j] += f[i] * f[j]
        for i in range(3):
            ATA[i][i] += self.l2_reg
        self.weights = self._solve_3x3(ATA, ATy)
        return self

    def predict(self, times):
        return [
            sum(w * feat for w, feat in zip(self.weights, self._features(t)))
            for t in times
        ]

    def score(self, times, amplitudes):
        preds = self.predict(times)
        mean_y = sum(amplitudes) / len(amplitudes)
        ss_res = sum((yt - yp) ** 2 for yt, yp in zip(amplitudes, preds))
        ss_tot = sum((yt - mean_y) ** 2 for yt in amplitudes)
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0


if __name__ == "__main__":
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    omega = 2.0 * math.pi
    X_t = [i * 0.1 for i in range(25)]
    y_amp = [
        0.5 * (math.log(t + 1.0) / math.log(phi)) + 2.0 * math.cos(omega * t) - 0.75 * math.cos(phi * omega * t)
        for t in X_t
    ]

    wave_ml = PhiAcousticWaveLearner(omega=omega).fit(X_t, y_amp)
    print(f"Page 29 Weights (log_phi, cos, phi_cos): {[round(w, 4) for w in wave_ml.weights]}")
    print(f"R^2 Score: {wave_ml.score(X_t, y_amp):.6f} | Pred at t=0.55: {wave_ml.predict([0.55])[0]:.4f}")
