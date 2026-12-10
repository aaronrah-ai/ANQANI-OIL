import math

class GrindingTaylorSolver:
    """
    Models planar drill-bit approach toward a target point (x_T, y_T)
    using a factorial-bounded Taylor series in time:
        D(t) = D0 - v0*t + (1/2!)*a0*t^2 - (1/3!)*j0*t^3
    Captures long high-speed initial grinding followed by shorter,
    slower precision steps near the target reservoir.
    """
    def __init__(self, start_east, start_north, target_east, target_north):
        self.x0 = float(start_east)
        self.y0 = float(start_north)
        self.xT = float(target_east)
        self.yT = float(target_north)

        dx = self.xT - self.x0
        dy = self.yT - self.y0
        self.D0 = math.hypot(dx, dy)
        self.azimuth_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0

    def simulate_approach(self, initial_speed_v0, braking_a0, jerk_j0=0.0, total_time=10.0, steps=5):
        """
        Evaluates remaining distance, instantaneous grinding speed,
        and planar (East, North) coordinates at progressive time intervals.
        """
        if self.D0 == 0:
            return []

        ux = (self.xT - self.x0) / self.D0
        uy = (self.yT - self.y0) / self.D0

        # Generate non-uniform time steps: longer push at start, shorter steps near target
        # Weighting intervals by decreasing step sizes (e.g., 40%, 25%, 18%, 11%, 6% of total_time)
        raw_weights = [1.0 / (k + 1) for k in range(steps)]
        weight_sum = sum(raw_weights)
        dt_list = [(w / weight_sum) * total_time for w in raw_weights]

        trajectory = []
        t = 0.0
        for step_idx, dt in enumerate(dt_list, start=1):
            t += dt

            # Taylor series for remaining planar distance D(t)
            term_1 = -initial_speed_v0 * t
            term_2 = (braking_a0 * (t ** 2)) / math.factorial(2)
            term_3 = -(jerk_j0 * (t ** 3)) / math.factorial(3)

            remaining_dist = max(0.0, self.D0 + term_1 + term_2 + term_3)
            distance_covered = self.D0 - remaining_dist

            # First derivative dD/dt gives instantaneous grinding speed
            inst_speed = max(0.0, initial_speed_v0 - (braking_a0 * t) + (0.5 * jerk_j0 * (t ** 2)))

            # Planar coordinates along target azimuth
            curr_east = self.x0 + (ux * distance_covered)
            curr_north = self.y0 + (uy * distance_covered)

            trajectory.append({
                "stage": step_idx,
                "stage_duration_dt": dt,
                "cumulative_time_t": t,
                "grinding_speed": inst_speed,
                "remaining_distance": remaining_dist,
                "east_m": curr_east,
                "north_m": curr_north
            })

        return trajectory


if __name__ == "__main__":
    # Kickoff at (0, 0) drilling toward reservoir pocket at (600m East, 800m North) -> D0 = 1000m
    drill = GrindingTaylorSolver(start_east=0.0, start_north=0.0,
                                 target_east=600.0, target_north=800.0)

    print(f"Target Azimuth: {drill.azimuth_deg:.2f}° | Initial Distance D0: {drill.D0:.2f} m\n")
    print(f"{'Stage':<6} | {'Duration dt':<12} | {'Cum Time':<10} | {'Speed (m/hr)':<13} | {'Rem Dist (m)':<13} | {'(East, North)'}")
    print("-" * 82)

    # High initial push (v0 = 160 m/hr), steady rock braking (a0 = 12 m/hr^2)
    run = drill.simulate_approach(initial_speed_v0=160.0, braking_a0=12.0, jerk_j0=0.2, total_time=10.0, steps=5)
    for r in run:
        print(
            f"{r['stage']:<6} | "
            f"{r['stage_duration_dt']:<10.2f}hr | "
            f"{r['cumulative_time_t']:<8.2f}hr | "
            f"{r['grinding_speed']:<13.2f} | "
            f"{r['remaining_distance']:<13.2f} | "
            f"({r['east_m']:.1f}, {r['north_m']:.1f})"
        )
