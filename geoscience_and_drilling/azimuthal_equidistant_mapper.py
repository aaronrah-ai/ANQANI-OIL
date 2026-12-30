import math

class AzimuthalEquidistantMapper:
    """
    Projects global fossil fuel basins (lat/lon + geologic age) and local
    wellbore trajectories (MD, inclination, azimuth) onto an Azimuthal
    Equidistant (AEQD) polar coordinate frame centered on a reference hub.
    """
    EARTH_RADIUS_KM = 6371.0

    def __init__(self, center_lat=10.28, center_lon=-61.46):
        # Default center: San Fernando / South Trinidad energy corridor
        self.lat0 = math.radians(center_lat)
        self.lon0 = math.radians(center_lon)

    def project_global_basin(self, target_lat, target_lon):
        """
        Converts a global basin's (lat, lon) into exact (azimuth_deg, distance_km)
        from the reference hub on an Azimuthal Equidistant map.
        """
        lat1 = math.radians(target_lat)
        lon1 = math.radians(target_lon)
        dlon = lon1 - self.lon0

        # Great-circle angular distance (c)
        cos_c = (math.sin(self.lat0) * math.sin(lat1) +
                 math.cos(self.lat0) * math.cos(lat1) * math.cos(dlon))
        cos_c = max(-1.0, min(1.0, cos_c))
        c = math.acos(cos_c)
        distance_km = self.EARTH_RADIUS_KM * c

        # Forward azimuth clockwise from True North
        y = math.sin(dlon) * math.cos(lat1)
        x = (math.cos(self.lat0) * math.sin(lat1) -
             math.sin(self.lat0) * math.cos(lat1) * math.cos(dlon))
        azimuth_deg = (math.degrees(math.atan2(y, x)) + 360.0) % 360.0

        return {"azimuth_deg": azimuth_deg, "distance_km": distance_km}

    def project_wellbore_step(self, delta_md, inclination_deg, azimuth_deg):
        """
        Projects a directional wellbore survey interval onto local AEQD
        horizontal displacement (radius_m, azimuth_deg, dNorth, dEast, dTVD).
        """
        inc = math.radians(inclination_deg)
        az = math.radians(azimuth_deg)

        horiz_step = delta_md * math.sin(inc)
        d_north = horiz_step * math.cos(az)
        d_east = horiz_step * math.sin(az)
        d_tvd = delta_md * math.cos(inc)

        return {
            "azimuth_deg": azimuth_deg % 360.0,
            "horizontal_radius_m": horiz_step,
            "dNorth_m": d_north,
            "dEast_m": d_east,
            "dTVD_m": d_tvd
        }


if __name__ == "__main__":
    mapper = AzimuthalEquidistantMapper(center_lat=10.28, center_lon=-61.46)

    basins = [
        ("Columbus Basin (Offshore Trinidad - Pliocene/Pleistocene ~5 Ma)", 10.15, -60.65),
        ("Guyana-Suriname Basin (Late Cretaceous ~90 Ma)", 7.80, -57.20),
        ("Orinoco Heavy Oil Belt (Miocene ~15 Ma)", 8.50, -64.00),
        ("Permian Basin, Texas (Permian ~270 Ma)", 31.90, -102.10),
    ]

    print("=== AEQD Global Basin Bearings from South Trinidad ===")
    for name, lat, lon in basins:
        res = mapper.project_global_basin(lat, lon)
        print(f"{name}\n  -> Azimuth: {res['azimuth_deg']:.2f}° | Distance: {res['distance_km']:.1f} km")
