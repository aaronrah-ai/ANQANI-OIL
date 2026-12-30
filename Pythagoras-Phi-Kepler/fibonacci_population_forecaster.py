import math


class FibonacciPopulationForecaster:
    """
    Page 129 ML Model: Forecasts growth trajectories using the Population
    Geography power law (g = a * x^n) initialized with a = sqrt(65/4)/2
    and n = 7.70, coupled with Fibonacci lag recurrence weighting.
    """

    def __init__(self, lr=1e-4, epochs=500):
        self.a = math.sqrt(65.0 / 4.0) / 2.0  # ~2.015564
        self.n = 7.70
        self.fib_weight = 0.0
        self.lr = float(lr)
        self.epochs = int(epochs)

    def fit(self, X_train, y_train):
        """Optimizes amplitude (a), exponent (n), and Fibonacci recurrence weight."""
        X_flt = [max(float(x), 1e-6) for x in X_train]
        y_flt = [float(y) for y in y_train]

        # Build Fibonacci recurrence baseline sequence matching training length
        fib = [1.0, 1.0]
        while len(fib) < len(X_flt):
            fib.append(fib[-1] + fib[-2])

        for _ in range(self.epochs):
            grad_a, grad_n, grad_f = 0.0, 0.0, 0.0
            for idx, (x, y) in enumerate(zip(X_flt, y_flt)):
                base_pred = self.a * (x ** min(self.n, 15.0))
                pred = base_pred + self.fib_weight * fib[idx]
                err = pred - y

                grad_a += err * (x ** min(self.n, 15.0))
                grad_n += err * base_pred * math.log(x)
                grad_f += err * fib[idx]

            scale = 1.0 / max(len(X_flt), 1)
            self.a -= self.lr * grad_a * scale
            self.n -= (self.lr * 0.1) * grad_n * scale
            self.fib_weight -= self.lr * grad_f * scale
        return self

    def predict(self, X_test):
        fib = [1.0, 1.0]
        while len(fib) < len(X_test):
            fib.append(fib[-1] + fib[-2])
        return [
            self.a * (max(float(x), 1e-6) ** min(self.n, 15.0)) + self.fib_weight * fib[i]
            for i, x in enumerate(X_test)
        ]


if __name__ == "__main__":
    print("=== PAGE 129 ML: FIBONACCI POPULATION FORECASTER ===")
    # Sample spatial/population growth data following g = a * x^n
    X_train = [1.0, 1.2, 1.4, 1.6, 1.8]
    y_train = [2.02, 8.20, 26.90, 75.10, 186.40]

    forecaster = FibonacciPopulationForecaster(lr=1e-5, epochs=800).fit(X_train, y_train)
    print(f"Learned Parameters -> a = {forecaster.a:.4f}, n = {forecaster.n:.4f}")
    for x_val, pred in zip([1.5, 2.0], forecaster.predict([1.5, 2.0])):
        print(f"Region Scale x = {x_val} -> Forecasted Population g = {pred:.4f}")
