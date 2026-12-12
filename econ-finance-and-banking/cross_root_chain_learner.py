import math


class CrossRootChainLearner:
    """
    Learns discrete base-step chains y = step_base ^ (10 * log_exponent)
    Grounded in Page 15:
        10^(9/10) = 1.25^9 ≈ 8   -> log10(8) = 0.9
        10^(10/9) ≈ 1.25^11 ≈ 12.5 -> log10(12.5) = 1.1
    """

    def __init__(self, lr=0.001, epochs=2500):
        self.lr = lr
        self.epochs = epochs
        self.step_base = 1.25  # Initialized from Page 15's 10^0.1 ≈ 1.25 anchor

    def fit(self, exponents, values):
        """
        exponents: list of base-10 exponents e (e.g., 0.1, 0.9, 1.0, 1.111)
        values: corresponding target values (e.g., 1.25, 8.0, 10.0, 12.5)
        """
        for _ in range(self.epochs):
            grad = 0.0
            n = len(exponents)
            for e, y in zip(exponents, values):
                m = 10.0 * e
                pred = self.step_base ** m
                # Derivative of (b^m - y)^2 wrt b is 2 * (b^m - y) * m * b^(m - 1)
                grad += (2.0 / n) * (pred - y) * m * (self.step_base ** (m - 1.0))
            self.step_base -= self.lr * grad
        return self

    def predict(self, exponents):
        return [self.step_base ** (10.0 * e) for e in exponents]

    def inverse_log10(self, values):
        return [math.log(v) / (10.0 * math.log(self.step_base)) for v in values]

    def score(self, exponents, values):
        preds = self.predict(exponents)
        mean_y = sum(values) / len(values)
        ss_tot = sum((yi - mean_y) ** 2 for yi in values)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(values, preds))
        return 1.0 - (ss_res / ss_tot)


if __name__ == "__main__":
    print("=" * 72)
    print("ML SCRIPT 3 (PAGE 15): CROSS-ROOT & LOG CHAIN LEARNER")
    print("=" * 72)

    # Page 15 training points: exponent e -> value 10^e
    X_exp = [0.1, 0.3, 0.6, 0.9, 1.0, 10.0 / 9.0]
    y_val = [1.25, 2.0, 4.0, 8.0, 10.0, 12.5]

    model = CrossRootChainLearner(lr=0.0001, epochs=3000)
    print("\n[Step 1: Fitting Optimal 10th-Root Step Base (Initialized at 1.25)]")
    model.fit(X_exp, y_val)
    print(f"  Learned Step Base (10^0.1): {model.step_base:.6f} (Exact 10^0.1 = {10**0.1:.6f})")

    print("\n[Step 2: Predicting Page 15 Key Milestones]")
    test_exps = [0.9, 10.0 / 9.0]
    preds = model.predict(test_exps)
    print(f"  10th root of 1 billion (10^0.9): Predicted = {preds[0]:.4f} (Page 15 Anchor = 8.0)")
    print(f"  9th root of 10^10 (10^(10/9)):   Predicted = {preds[1]:.4f} (Page 15 Anchor = 12.5)")

    print("\n[Step 3: Inverse Log10 Prediction]")
    inferred_logs = model.inverse_log10([8.0, 12.5])
    print(f"  Inferred log10(8) = {inferred_logs[0]:.4f} | Inferred log10(12.5) = {inferred_logs[1]:.4f}")

    print("\n[Step 4: Model Evaluation]")
    print(f"  R^2 Score: {model.score(X_exp, y_val):.6f}\n")
