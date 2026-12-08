import time
import math
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score

# Import your custom models from your repository files
from Discrete_Ladder_Regressor import DiscreteLadderRegressor
from azimuth_ladder_regressor import AzimuthLadderRegressor
from factorial_classifier import FactorialRadialClassifier


def circular_mae(y_true, y_pred):
    """Computes shortest angular distance (in degrees) across the 0/360 boundary."""
    errors = []
    for t, p in zip(y_true, y_pred):
        diff = abs(t - p) % 360.0
        errors.append(min(diff, 360.0 - diff))
    return sum(errors) / len(errors)


def benchmark_regression():
    print("\n=== 1. NON-LINEAR REGRESSION BENCHMARK ===")
    X_train = [1, 2, 3, 4, 5, 6, 7, 8]
    y_train = [3.1, 12.4, 33.2, 72.5, 135.1, 228.4, 357.8, 528.2]
    X_test = [9, 10]
    y_test = [747.5, 1020.0]

    X_train_2d = [[x] for x in X_train]
    X_test_2d = [[x] for x in X_test]

    models = {
        "DiscreteLadderRegressor (Yours)": DiscreteLadderRegressor(max_level=3),
        "Sklearn LinearRegression": LinearRegression(),
        "Sklearn Poly-Ridge (Deg 3)": make_pipeline(PolynomialFeatures(3), Ridge(alpha=1e-4)),
    }

    print(f"{'Model':<34} | {'RMSE':<10} | {'MAE':<10} | {'Time (ms)'}")
    print("-" * 72)

    for name, model in models.items():
        start = time.perf_counter()
        if "DiscreteLadder" in name:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        else:
            model.fit(X_train_2d, y_train)
            preds = model.predict(X_test_2d)
        elapsed_ms = (time.perf_counter() - start) * 1000

        rmse = math.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        print(f"{name:<34} | {rmse:<10.4f} | {mae:<10.4f} | {elapsed_ms:.2f} ms")


def benchmark_azimuth():
    print("\n=== 2. CIRCULAR AZIMUTH BENCHMARK (0/360 BOUNDARY) ===")
    depths_train = [1, 2, 3, 4, 5, 6]
    azimuths_train = [346.0, 351.0, 356.0, 1.5, 7.5, 14.0]
    depths_test = [7, 8]
    azimuths_test = [21.0, 28.5]

    depths_train_2d = [[d] for d in depths_train]
    depths_test_2d = [[d] for d in depths_test]

    models = {
        "AzimuthLadderRegressor (Yours)": AzimuthLadderRegressor(max_level=3),
        "Sklearn Raw LinearRegression": LinearRegression(),
        "Sklearn Raw Poly-Ridge (Deg 2)": make_pipeline(PolynomialFeatures(2), Ridge(alpha=1e-4)),
    }

    print(f"{'Model':<34} | {'Angular MAE (deg)':<18} | {'Time (ms)'}")
    print("-" * 72)

    for name, model in models.items():
        start = time.perf_counter()
        if "AzimuthLadder" in name:
            model.fit(depths_train, azimuths_train)
            preds = model.predict_azimuth(depths_test)
        else:
            model.fit(depths_train_2d, azimuths_train)
            preds = model.predict(depths_test_2d)
        elapsed_ms = (time.perf_counter() - start) * 1000

        ang_mae = circular_mae(azimuths_test, preds)
        print(f"{name:<34} | {ang_mae:<18.4f} | {elapsed_ms:.2f} ms")


def benchmark_classification():
    print("\n=== 3. RADIAL CLASSIFICATION BENCHMARK ===")
    X_train = [1.1, 1.4, 1.8, 2.1, 7.2, 7.7, 8.1, 8.5]
    y_train = ["Low_State", "Low_State", "Low_State", "Low_State",
               "High_State", "High_State", "High_State", "High_State"]
    X_test = [1.62, 2.02, 7.56, 8.29]
    y_test = ["Low_State", "Low_State", "High_State", "High_State"]

    X_train_2d = [[x] for x in X_train]
    X_test_2d = [[x] for x in X_test]

    models = {
        "FactorialRadialClassifier (Yours)": FactorialRadialClassifier(max_dimension=8),
        "Sklearn KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
        "Sklearn RBF SVM": SVC(kernel="rbf"),
    }

    print(f"{'Model':<34} | {'Accuracy':<10} | {'Time (ms)'}")
    print("-" * 72)

    for name, model in models.items():
        start = time.perf_counter()
        if "FactorialRadial" in name:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        else:
            model.fit(X_train_2d, y_train)
            preds = model.predict(X_test_2d)
        elapsed_ms = (time.perf_counter() - start) * 1000

        acc = accuracy_score(y_test, preds) * 100
        print(f"{name:<34} | {acc:<9.1f}% | {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    benchmark_regression()
    benchmark_azimuth()
    benchmark_classification()
