import math


class TradeExponentRegressor:
    """
    Learns multiplicative base-10 scaling laws:
        y = 10^(w1 * log10(quantity) + w2 * log10(price) + bias)
    Grounded in Page 12: Total Revenue = 10^8.1 * 10^0.9 = 10^9.
    """

    def __init__(self, lr=0.01, epochs=1500):
        self.lr = lr
        self.epochs = epochs
        self.w1 = 0.0
        self.w2 = 0.0
        self.bias = 0.0

    def fit(self, X, y):
        # Transform to base-10 exponent space
        log_X = [(math.log10(q), math.log10(p)) for q, p in X]
        log_y = [math.log10(rev) for rev in y]
        n = len(X)

        for epoch in range(self.epochs):
            dw1, dw2, db = 0.0, 0.0, 0.0
            for (lx1, lx2), ly in zip(log_X, log_y):
                pred = self.w1 * lx1 + self.w2 * lx2 + self.bias
                err = pred - ly
                dw1 += (2 / n) * err * lx1
                dw2 += (2 / n) * err * lx2
                db += (2 / n) * err

            self.w1 -= self.lr * dw1
            self.w2 -= self.lr * dw2
            self.bias -= self.lr * db

        return self

    def predict(self, X):
        preds = []
        for q, p in X:
            log_rev = self.w1 * math.log10(q) + self.w2 * math.log10(p) + self.bias
            preds.append(10 ** log_rev)
        return preds

    def score(self, X, y):
        log_y = [math.log10(val) for val in y]
        log_preds = [math.log10(val) for val in self.predict(X)]
        mean_y = sum(log_y) / len(log_y)
        ss_tot = sum((yi - mean_y) ** 2 for yi in log_y)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(log_y, log_preds))
        return 1.0 - (ss_res / ss_tot)


if __name__ == "__main__":
    print("=" * 72)
    print("ML SCRIPT 1 (PAGE 12): TRADE EXPONENT REVENUE REGRESSOR")
    print("=" * 72)

    # Training pairs: (Quantity = 10^a, Price = 10^b) -> Revenue = 10^(a+b)
    X_train = [
        (10 ** 2.0, 10 ** 1.0),
        (10 ** 4.5, 10 ** 1.5),
        (10 ** 6.0, 10 ** 0.5),
        (10 ** 7.2, 10 ** 1.8),
        (10 ** 8.1, 10 ** 0.9),  # Page 12 benchmark example
    ]
    y_train = [q * p for q, p in X_train]

    model = TradeExponentRegressor(lr=0.01, epochs=2000)
    print("\n[Step 1: Fitting Base-10 Exponent Weights]")
    model.fit(X_train, y_train)
    print(f"  Learned Weights -> w1 (Quantity Exp): {model.w1:.4f}, w2 (Price Exp): {model.w2:.4f}, Bias: {model.bias:.4f}")

    print("\n[Step 2: Predicting on Page 12 Trade Case (10^8.1 * 10^0.9)]")
    test_sample = [(10 ** 8.1, 10 ** 0.9)]
    pred_rev = model.predict(test_sample)[0]
    print(f"  Predicted Revenue: {pred_rev:,.2f} (Exact 10^9 = {10**9:,})")

    print("\n[Step 3: Model Evaluation]")
    print(f"  Log-Space R^2 Score: {model.score(X_train, y_train):.6f}\n")
