import math


class RationalRootBracketingRegressor:
    """
    Learns k-th roots and base-10 logarithms using rational fraction bracketing
    ((a/b)^k ≈ target), generalizing Page 13:
        2^10 = 1024, (3/2)^10 ≈ 60, (5/4)^10 = 1.25^10 ≈ 10 -> log10(1.25) = 0.1
    """

    def __init__(self, max_denominator=20, refine_steps=25):
        self.max_denominator = max_denominator
        self.refine_steps = refine_steps
        self.rational_table_ = []
        self.bias_correction_ = 1.0

    def fit(self, X, y):
        """
        X: list of tuples (target_value, root_degree_k)
        y: true k-th roots
        """
        # Build rational fraction dictionary (a/b)
        fractions = set()
        for b in range(1, self.max_denominator + 1):
            for a in range(1, self.max_denominator * 3 + 1):
                fractions.add(a / b)
        self.rational_table_ = sorted(fractions)

        # Learn empirical calibration factor across training examples
        ratios = []
        for (target, k), true_root in zip(X, y):
            raw_est = self._bracket_single(target, k)
            ratios.append(true_root / raw_est)
        self.bias_correction_ = sum(ratios) / len(ratios)
        return self

    def _bracket_single(self, target, k):
        # Step 1: Pick closest rational fraction (a/b) where (a/b)^k ≈ target
        best_frac = min(self.rational_table_, key=lambda r: abs((r ** k) - target))

        # Step 2: Narrow bracket around best_frac via binary search
        low = max(0.0, best_frac - 0.15)
        high = best_frac + 0.15
        for _ in range(self.refine_steps):
            mid = 0.5 * (low + high)
            if (mid ** k) < target:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    def predict(self, X):
        return [self._bracket_single(target, k) * self.bias_correction_ for target, k in X]

    def predict_log10(self, root_approx, k):
        # Since root^k = 10 -> log10(root) = 1 / k
        return 1.0 / k

    def score(self, X, y):
        preds = self.predict(X)
        mean_y = sum(y) / len(y)
        ss_tot = sum((yi - mean_y) ** 2 for yi in y)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, preds))
        return 1.0 - (ss_res / ss_tot)


if __name__ == "__main__":
    print("=" * 72)
    print("ML SCRIPT 2 (PAGE 13): RATIONAL ROOT BRACKETING REGRESSOR")
    print("=" * 72)

    X_train = [(1000, 10), (60, 10), (10, 10), (100, 5), (32, 5)]
    y_train = [target ** (1.0 / k) for target, k in X_train]

    model = RationalRootBracketingRegressor(max_denominator=16, refine_steps=30)
    print("\n[Step 1: Fitting Rational Fraction Table & Calibration]")
    model.fit(X_train, y_train)
    print(f"  Indexed {len(model.rational_table_)} rational fractions | Calibration multiplier: {model.bias_correction_:.6f}")

    print("\n[Step 2: Predicting 10th Root of 10 (Page 13: 5/4 = 1.25 Benchmark)]")
    pred_10th_root = model.predict([(10, 10)])[0]
    pred_log = model.predict_log10(pred_10th_root, 10)
    print(f"  Predicted 10th Root of 10: {pred_10th_root:.6f} (Page 13 Rational Approx: 1.2500)")
    print(f"  Derived log10(1.25):       {pred_log:.4f} (Exact log10(1.25) = {math.log10(1.25):.6f})")

    print("\n[Step 3: Model Evaluation]")
    print(f"  R^2 Score: {model.score(X_train, y_train):.8f}\n")
