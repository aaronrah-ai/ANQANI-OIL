import math


def model_page_32(
    engine_rpm=4000.0,
    gear_state_y=1.5,
    air_drag_c=0.0004,
    tire_friction_L=0.015,
    wheel_radius_m=0.32,
    diff_ratio=3.73,
):
    print("=== PAGE 32: DRIVETRAIN DIFFERENTIAL & POLYNOMIAL ACCELERATION ===")

    # 1. RPM to Wheel Speed Mapping (2000 -> 20 km/h, 4000 -> 40 km/h, 6000 -> 60 km/h)
    for sample_rpm in (2000, 4000, 6000):
        speed_kmh = 0.01 * sample_rpm
        print(f"RPM Calibration: {sample_rpm} RPM -> {speed_kmh:.1f} km/h ({speed_kmh / 3.6:.2f} m/s)")

    # 2. Differential Pinion-to-Ring Gear Mechanics for current engine_rpm
    wheel_speed_kmh = 0.01 * engine_rpm
    wheel_speed_ms = wheel_speed_kmh / 3.6
    wheel_rpm = (wheel_speed_ms / (2.0 * math.pi * wheel_radius_m)) * 60.0
    driveshaft_rpm = wheel_rpm * diff_ratio

    print(f"\nActive State @ {engine_rpm:.0f} RPM:")
    print(f"Driveshaft / Pinion Speed = {driveshaft_rpm:.1f} RPM -> Axle / Wheel Speed = {wheel_rpm:.1f} RPM ({wheel_speed_kmh:.1f} km/h)")

    # 3. Multivariable Polynomial Acceleration: a = d/dx(2*x*y^2) + c*(air drag) + L*(tire friction)
    x_norm = engine_rpm / 1000.0  # Normalized engine input x
    poly_term = 2.0 * x_norm * (gear_state_y**2)
    d_dx_poly = 2.0 * (gear_state_y**2)  # Exact partial derivative d/dx(2xy^2) = 2y^2

    air_drag_loss = air_drag_c * (wheel_speed_ms**2)
    tire_friction_loss = tire_friction_L * 9.81
    net_acceleration = d_dx_poly - air_drag_loss - tire_friction_loss

    print(f"\nPolynomial Term (2xy^2) = {poly_term:.4f} | Derivative d/dx(2xy^2) = 2y^2 = {d_dx_poly:.4f} m/s²")
    print(f"Air Drag Resistive Term (c * v^2) = {air_drag_loss:.4f} m/s²")
    print(f"Tire Friction Term (L * g) = {tire_friction_loss:.4f} m/s²")
    print(f"Net Wheel Acceleration = {net_acceleration:.4f} m/s²")


if __name__ == "__main__":
    model_page_32(engine_rpm=4000.0)
