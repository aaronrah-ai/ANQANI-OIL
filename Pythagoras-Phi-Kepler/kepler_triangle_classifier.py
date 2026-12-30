import math


class KeplerTriangleClassifier:
    """
    Page 128 ML Model: Classifies geometric/signal states by measuring
    alignment with the Kepler triangle identity (1 + Phi = Phi^2) and
    hypotenuse cosine ratios.
    """

    def __init__(self, n_scale=7.70):
        self.phi = 0.5 + math.sqrt(1.25)
        self.phi_sq = 1.0 + self.phi  # 2.618034...
        self.n_scale = float(n_scale)
        self.threshold = 0.5

    def kepler_resonance_score(self, leg_a, hyp_c):
        """Computes Kepler identity alignment score in [0, 1]."""
        leg_a = abs(float(leg_a))
        hyp_c = max(abs(float(hyp_c)), leg_a + 1e-9)

        # Ratio from Page 128: (a + sqrt(c^2 - a^2))^2 vs Phi^2 * a^2
        leg_b = math.sqrt(hyp_c**2 - leg_a**2)
        expanded_sq = (leg_a**2 + leg_b**2) + 2.0 * leg_a * leg_b
        ideal_kepler = self.phi_sq * (leg_a**2)

        # Normalized angular & Kepler residual
        rel_error = abs(expanded_sq - ideal_kepler) / max(ideal_kepler, 1e-9)
        return math.exp(-rel_error * (self.n_scale / 4.5))

    def fit(self, X_pairs, y_labels):
        """Learns optimal Kepler resonance decision boundary from (leg_a, hyp_c) pairs."""
        scores = [self.kepler_resonance_score(a, c) for a, c in X_pairs]
        pos_scores = [s for s, y in zip(scores, y_labels) if y == 1]
        neg_scores = [s for s, y in zip(scores, y_labels) if y == 0]

        mean_pos = sum(pos_scores) / max(len(pos_scores), 1)
        mean_neg = sum(neg_scores) / max(len(neg_scores), 1)
        self.threshold = 0.5 * (mean_pos + mean_neg)
        return self

    def predict_proba(self, X_pairs):
        return [self.kepler_resonance_score(a, c) for a, c in X_pairs]

    def predict(self, X_pairs):
        return [1 if p >= self.threshold else 0 for p in self.predict_proba(X_pairs)]


if __name__ == "__main__":
    print("=== PAGE 128 ML: KEPLER TRIANGLE CLASSIFIER ===")
    # Pairs of (short_leg, hypotenuse): Kepler-resonant vs non-resonant
    X_train = [(0.5, 1.118), (1.0, 1.618), (2.0, 3.236), (2.0, 4.500), (3.0, 5.000), (4.0, 4.100)]
    y_train = [1, 1, 1, 0, 0, 0]

    clf = KeplerTriangleClassifier(n_scale=7.70).fit(X_train, y_train)
    tests = [(0.5, 1.118034), (2.0, 4.5)]
    for pair, prob, pred in zip(tests, clf.predict_proba(tests), clf.predict(tests)):
        print(f"Triangle {pair} -> Kepler Score = {prob:.4f} | Class = {pred}")

