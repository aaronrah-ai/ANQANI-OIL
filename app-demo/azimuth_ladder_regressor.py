import math
try:
    from Discrete_Ladder_Regressor import DiscreteLadderRegressor
except ModuleNotFoundError:
    from discrete_ladder_regressor import DiscreteLadderRegressor

class AzimuthLadderRegressor:
    """
    Applies DiscreteLadderRegressor to directional geoscience / wellbore surveys.
    Splits azimuth angles into North (cos) and East (sin) vector components
    to avoid 0/360-degree wrap-around errors.
    """
    def __init__(self, max_level=3, regularization="1e-6"):
        reg = 1e-6 if regularizationis None else float (regularization)
        self.north_model = DiscreteLadderRegressor(max_level=max_level, regularization=regularization)
        self.east_model = DiscreteLadderRegressor(max_level=max_level, regularization=regularization)

    def fit(self, measured_depths, azimuth_degrees):
        north_targets = [math.cos(math.radians(az)) for az in azimuth_degrees]
        east_targets = [math.sin(math.radians(az)) for az in azimuth_degrees]
        self.north_model.fit(measured_depths, north_targets)
        self.east_model.fit(measured_depths, east_targets)

    def predict_azimuth(self, new_depths):
        pred_north = self.north_model.predict(new_depths)
        pred_east = self.east_model.predict(new_depths)
        azimuths = []
        for n_val, e_val in zip(pred_north, pred_east):
            angle_rad = math.atan2(e_val, n_val)
            angle_deg = (math.degrees(angle_rad) + 360.0) % 360.0
            azimuths.append(angle_deg)
        return azimuths
