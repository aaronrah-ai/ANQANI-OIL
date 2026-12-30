import math


class BinetLogVolumeEstimator:
    """
    Page 130 ML Model: Estimates volumetric and series targets using Binet's
    closed-form Fibonacci equation, log10 radial transformations, and
    learned spectral shift parameter lambda (initialized at 8.2915).
    """

    def __init__(self, phi=1.618, init_lambda=8.2915):
        self.phi = float(phi)
        self.sqrt5 = math.sqrt(5.0)
        self.lam = float(init_lambda)
        self.alpha = 1.0
        self.beta = 0.0

    def binet_fn(self, n):
        return (self.phi**n - (1.0 - self.phi) ** n) / self.sqrt5

    def _transform(self, x_val, step_n):
        r = math.log10(max(float(x_val), 1.0001))
        # Page 130 logarithmic volume term: (4/3)*pi*r^3 * (pi*log10(x + 17) + lambda)
        vol_term = (4.0 / 3.0) * math.pi * (r**3) * (math.pi * math.log10(float(x_val) + 17.0) + self.lam)
        # Binet cumulative summation term: Sum_{k=1}^n (F_k / 2 + 1.5)
        binet_sum = sum((self.binet_fn(k) / 2.0) + 1.5 for k in range(1, int(step_n) + 1))
        return vol_term, binet_sum

    def fit(self, X_samples, y_targets):
        """
        Fits linear calibration weights (alpha, beta) and refines lambda
        from (x_val, step_n) pairs.
        """
        feats = [self._transform(x, n) for x, n in X_samples]
        n_obs = len(feats)

        # Solve 2-parameter least squares for [vol_term, binet_sum]
        s11 = sum(v * v for v, _ in feats) + 1e-4
        s12 = sum(v * b for v, b in feats)
        s22 = sum(b * b for _, b in feats) + 1e-4
        t1 = sum(v * float(y) for (v, _), y in zip(feats, y_targets))
        t2 = sum(b * float(y) for (_, b), y in zip(feats, y_targets))

        det = s11 * s22 - s12 * s12
        self.alpha = (t1 * s22 - t2 * s12) / det
        self.beta = (s11 * t2 - s12 * t1) / det
        return self

    def predict(self, X_samples):
        preds = []
        for x, n in X_samples:
            v, b = self._transform(x, n)
            preds.append(self.alpha * v + self.beta * b)
        return preds


if __name__ == "__main__":
    print("=== PAGE 130 ML: BINET LOG-VOLUME ESTIMATOR ===")
    # Samples of (input_x, harmonic_order_n) -> target reservoir/series volume
    X_train = [(41.5, 5), (41.5, 8), (58.5, 10), (75.0, 12)]
    y_train = [265.0, 290.0, 415.0, 560.0]

    estimator = BinetLogVolumeEstimator(phi=1.618, init_lambda=8.2915).fit(X_train, y_train)
    test_pts = [(41.5, 15), (60.0, 15)]
    for pt, pred in zip(test_pts, estimator.predict(test_pts)):
        print(f"Sample (x={pt[0]}, n={pt[1]}) -> Predicted Volume/Series Target = {pred:.4f}")
