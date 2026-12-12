import math


class BinetGeographyRegressor:
    def __init__(self, l2_reg=1e-6):
        self.l2_reg = l2_reg
        self.phi = (1.0 + math.sqrt(5.0)) / 2.0
        self.psi = (1.0 - math.sqrt(5.0)) / 2.0
        self.w_binet = 0.0
        self.w_geo = 0.0

    def _features(self, n):
        binet_val = (self.phi ** n - (self.psi ** n)) / math.sqrt(5.0)
        geo_scale = n ** self.phi
        return binet_val, geo_scale

    def fit(self, n_steps, populations):
        s11 = s12 = s22 = ty1 = ty2 = 0.0
        for n, pop in zip(n_steps, populations):
            f1, f2 = self._features(n)
            s11 += f1 * f1
            s12 += f1 * f2
            s22 += f2 * f2
            ty1 += f1 * pop
            ty2 += f2 * pop

        s11 += self.l2_reg
        s22 += self.l2_reg
        det = s11 * s22 - s12 * s12
        self.w_binet = (ty1 * s22 - ty2 * s12) / det
        self.w_geo = (s11 * ty2 - s12 * ty1) / det
        return self

    def predict(self, n_steps):
        return [
            self.w_binet * self._features(n)[0] + self.w_geo * self._features(n)[1]
            for n in n_steps
        ]

    def score(self, n_steps, populations):
        preds = self.predict(n_steps)
        mean_y = sum(populations) / len(populations)
        ss_res = sum((yt - yp) ** 2 for yt, yp in zip(populations, preds))
        ss_tot = sum((yt - mean_y) ** 2 for yt in populations)
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0


if __name__ == "__main__":
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    psi = (1.0 - math.sqrt(5.0)) / 2.0
    X_n = [1, 2, 3, 4, 5, 6, 7]
    y_pop = [
        10.0 * ((phi ** n - psi ** n) / math.sqrt(5.0)) + 2.5 * (n ** phi)
        for n in X_n
    ]

    model = BinetGeographyRegressor().fit(X_n, y_pop)
    X_future = [8, 9, 10]
    preds = model.predict(X_future)

    print(f"Page 129 Weights -> w_binet: {model.w_binet:.4f}, w_geo: {model.w_geo:.4f}")
    for n, p in zip(X_future, preds):
        print(f"Step n={n:2d} -> Forecasted Population Scale: {p:.4f}")
