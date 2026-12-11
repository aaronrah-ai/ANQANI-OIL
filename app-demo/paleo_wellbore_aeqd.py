import math


class PaleoWellboreAEQD:
    """
    Projects both an ancient fossil-fuel formation point (with geological age in Ma)
    and a modern concentrated reservoir target onto an Azimuthal Equidistant (AEQD)
    plane centered at the surface wellhead (rig_lat, rig_lon).
    """

    EARTH_RADIUS_M = 6371000.0

    def __init__(self, rig_lat, rig_lon):
        self.lat0 = math.radians(float(rig_lat))
        self.lon0 = math.radians(float(rig_lon))

    def project_point(self, target_lat, target_lon):
        lat1 = math.radians(float(target_lat))
        lon1 = math.radians(float(target_lon))
        dlon = lon1 - self.lon0

        cos_c = (
            math.sin(self.lat0) * math.sin(lat1)
            + math.cos(self.lat0) * math.cos(lat1) * math.cos(dlon)
        )
        cos_c = max(-1.0, min(1.0, cos_c))
        c = math.acos(cos_c)

        if c < 1e-12:
            return {"east_m": 0.0, "north_m": 0.0, "azimuth_deg": 0.0, "distance_m": 0.0}

        k = c / math.sin(c)
        east_m = self.EARTH_RADIUS_M * k * math.cos(lat1) * math.sin(dlon)
        north_m = self.EARTH_RADIUS_M * k * (
            math.cos(self.lat0) * math.sin(lat1)
            - math.sin(self.lat0) * math.cos(lat1) * math.cos(dlon)
        )
        distance_m = self.EARTH_RADIUS_M * c
        azimuth_deg = (math.degrees(math.atan2(east_m, north_m)) + 360.0) % 360.0

        return {
            "east_m": east_m,
            "north_m": north_m,
            "azimuth_deg": azimuth_deg,
            "distance_m": distance_m,
        }

    def compare_paleo_vs_reservoir(
        self, paleo_lat, paleo_lon, age_ma, res_lat, res_lon, reservoir_depth_m
    ):
        paleo = self.project_point(paleo_lat, paleo_lon)
        reservoir = self.project_point(res_lat, res_lon)

        mig_east = reservoir["east_m"] - paleo["east_m"]
        mig_north = reservoir["north_m"] - paleo["north_m"]
        migration_dist_m = math.hypot(mig_east, mig_north)
        migration_azimuth_deg = (math.degrees(math.atan2(mig_east, mig_north)) + 360.0) % 360.0

        raw_diff = abs(reservoir["azimuth_deg"] - paleo["azimuth_deg"]) % 360.0
        angular_offset_deg = 360.0 - raw_diff if raw_diff > 180.0 else raw_diff
        migration_rate_m_per_ma = migration_dist_m / age_ma if age_ma > 0 else 0.0

        return {
            "paleo_source": paleo,
            "modern_reservoir": reservoir,
            "geological_age_ma": float(age_ma),
            "reservoir_depth_m": float(reservoir_depth_m),
            "migration_distance_m": migration_dist_m,
            "migration_azimuth_deg": migration_azimuth_deg,
            "angular_offset_deg": angular_offset_deg,
            "migration_rate_m_per_ma": migration_rate_m_per_ma,
        }
