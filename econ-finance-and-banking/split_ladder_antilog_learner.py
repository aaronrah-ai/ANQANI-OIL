import math


class SplitLadderAntilogLearner:
    """
    Combines Page 17's two core systems:
      1. Split-Exponent Identity: n^((n-1)^2 / n) * n^((n-1) / n) = n^(n-1)
      2. Discrete Antilog Estimator: Antilog(d) = (tenth_root_10) ^ (10 * d)
    """

    def __init__(self, lr=0.005, epochs=2000):
        self.lr = lr
        self.epochs = epochs
        self.alpha = 0.5  # Weight for (n-1)^2 / n
        self.beta = 0.5   # Weight for (n-1) / n
        self.tenth_root_param = 1.2589  # Page 17 rough estimate for 10^(1/10)

    def _split_features(self, n):
        f1 = ((n - 1) ** 2) / n
        f2 = (n - 1) / n
        return f1, f2

    def fit(self, n_values, y_products, antilog_pairs=None):
        # 1. Fit split-exponent weights (alpha, beta) in log-n space
        for _ in range(self.epochs):
            d_alpha, d_beta = 0.0, 0.0
            m = len(n_values)
            for n, y in zip(n_values, y_products):
                if n <= 1:
                    continue
                f1, f2 = self._split_features(n)
                target_exp = math.log(y) / math.log(n)
                pred_exp = self.alpha * f1 + self.beta * f2
                err = pred_exp - target_exp
                d_alpha += (2.0 / m) * err * f1
                d_beta += (2.0 / m) * err * f2
            self.alpha -= self.lr * d_alpha
            self.beta -= self.lr * d_beta

        # 2. Refine 10^(1/10) parameter if antilog pairs (decimal_exp, target_val) are provided
        if antilog_pairs:
            for _ in range(self.epochs):
                grad = 0.0
                k_len = len(antilog_pairs)
                for dec_exp, target_val in antilog_pairs:
                    power = 10.0 * dec_exp
                    pred = self.tenth_root_param ** power
                    grad += (2.0 / k_len) * (pred - target_val) * power * (self.tenth_root_param ** (power - 1.0))
                self.tenth_root_param -= (self.lr * 0.01) * grad

        return self

    def predict(self, n_values):
        preds = []
        for n in n_values:
            f1, f2 = self._split_features(n)
            part1 = n ** (self.alpha * f1)
            part2 = n ** (self.beta * f2)
            preds.append(part1 * part2)
        return preds

    def predict_antilog(self, decimal_exponents):
        return [self.tenth_root_param ** (10.0 * d) for d in decimal_exponents]

    def score(self, n_values, y_products):
        preds = self.predict(n_values)
        log_y = [math.log10(y) for y in y_products]
        log_p = [math.log10(p) for p in preds]
        mean_y = sum(log_y) / len(log_y)
        ss_tot = sum((yi - mean_y) ** 2 for yi in log_y)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(log_y, log_p))
        return 1.0 - (ss_res / ss_tot)


if __name__ == "__main__":
    print("=" * 76)
    print("ML SCRIPT 4 (PAGE 17): SPLIT-LADDER & ANTILOG 0.9 LEARNER")
    print("=" * 76)

    # Page 17 table rows n = 1..10
    n_train = list(range(1, 11))
    y_train = [n ** (n - 1) for n in n_train]
    antilog_data = [(0.1, 10 ** 0.1), (0.5, 10 ** 0.5), (0.9, 10 ** 0.9)]

    model = SplitLadderAntilogLearner(lr=0.005, epochs=3000)
    print("\n[Step 1: Fitting Split-Exponent Weights & Tenth-Root Parameter]")
    model.fit(n_train, y_train, antilog_pairs=antilog_data)
    print(f"  Learned Split Weights -> alpha: {model.alpha:.4f}, beta: {model.beta:.4f}")
    print(f"  Learned 10^(1/10) Base -> {model.tenth_root_param:.6f} (Page 17 Rough = 1.2589)")

    print("\n[Step 2: Predicting Table Products (n = 1 to 10)]")
    preds = model.predict(n_train)
    for n, pred, actual in zip(n_train, preds, y_train):
        print(f"  n = {n:<2} | Predicted = {pred:>14,.2f} | Exact n^(n-1) = {actual:>12,}")

    print("\n[Step 3: Predicting Antilog 0.9 = 10^(9/10) (Bottom of Page 17)]")
    antilog_09 = model.predict_antilog([0.9])[0]
    print(f"  Predicted 10^(9/10): {antilog_09:.4f} (Page 17 Rough: 7.9420 | Exact: {10**0.9:.4f})")

    print("\n[Step 4: Model Evaluation]")
    print(f"  Log-Space R^2 Score: {model.score(n_train, y_train):.8f}\n")
