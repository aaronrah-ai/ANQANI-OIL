import math


class KeplerTriangleLearner:
    def __init__(self, lr=0.005, epochs=3000):
        self.lr = lr
        self.epochs = epochs
        self.learned_phi = 1.5  # Initial guess before convergence to 1.618034

    def fit(self, base_sides, hypotenuse_targets):
        phi = self.learned_phi
        n = len(base_sides)

        for _ in range(self.epochs):
            grad = 0.0
            for base, target in zip(base_sides, hypotenuse_targets):
                # Enforce Kepler right-triangle identity: base * sqrt(1 + phi)
                pred = base * math.sqrt(1.0 + phi)
                err = pred - target
                d_pred_d_phi = base / (2.0 * math.sqrt(1.0 + phi))
                grad += (2.0 / n) * err * d_pred_d_phi
            phi -= self.lr * grad

        self.learned_phi = phi
        return self

    def predict(self, base_sides):
        return [
            {
                "short_leg": b,
                "medium_leg": b * math.sqrt(self.learned_phi),
                "hypotenuse": b * self.learned_phi,
            }
            for b in base_sides
        ]

    def score(self, base_sides, hypotenuse_targets):
        preds = [row["hypotenuse"] for row in self.predict(base_sides)]
        mean_y = sum(hypotenuse_targets) / len(hypotenuse_targets)
        ss_res = sum((yt - yp) ** 2 for yt, yp in zip(hypotenuse_targets, preds))
        ss_tot = sum((yt - mean_y) ** 2 for yt in hypotenuse_targets)
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0


if __name__ == "__main__":
    true_phi = (1.0 + math.sqrt(5.0)) / 2.0
    X_bases = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_hyps = [b * true_phi for b in X_bases]

    kepler_ml = KeplerTriangleLearner(lr=0.01, epochs=4000).fit(X_bases, y_hyps)
    print(f"Page 128 Converged Phi: {kepler_ml.learned_phi:.6f} (Exact: {true_phi:.6f})")
    for row in kepler_ml.predict([1.0, 10.0]):
        print(
            f"Base={row['short_leg']:.1f} | "
            f"Mid(b*sqrt(phi))={row['medium_leg']:.4f} | "
            f"Hyp(b*phi)={row['hypotenuse']:.4f}"
        )
