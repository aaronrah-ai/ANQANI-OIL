import math


def model_page_30(
    dc_voltage=12.0,
    parallel_resistors=(100.0, 200.0, 200.0),
    feedback_beta=0.1,
    coil_turns=150,
    b_field_tesla=0.4,
    coil_area_m2=0.02,
    gen_freq_hz=400.0,
    inductance_h=2.533e-6,
    capacitance_f=1.0e-12,
    time_t=0.0005,
):
    print("=== PAGE 30: DC FEEDBACK, AC GENERATOR & RF MODULATOR ===")

    # 1. DC Parallel Circuit & Feedback Loop
    inv_r = sum(1.0 / r for r in parallel_resistors)
    r_eq = 1.0 / inv_r
    dc_current = dc_voltage / r_eq
    open_loop_gain = 100.0
    closed_loop_gain = open_loop_gain / (1.0 + open_loop_gain * feedback_beta)

    print(f"DC Parallel Resistors {parallel_resistors} Ohm -> R_eq = {r_eq:.2f} Ohm | I_DC = {dc_current:.3f} A")
    print(f"Feedback Loop (A={open_loop_gain}, beta={feedback_beta}) -> Closed-Loop Gain = {closed_loop_gain:.2f}")

    # 2. Mechanical AC Generator (Rotating wire loop in magnetic flux)
    omega = 2.0 * math.pi * gen_freq_hz
    peak_emf = coil_turns * b_field_tesla * coil_area_m2 * omega
    instant_emf = peak_emf * math.sin(omega * time_t)
    rms_emf = peak_emf / math.sqrt(2.0)

    print(f"\nAC Generator @ {gen_freq_hz} Hz:")
    print(f"Peak EMF = {peak_emf:.2f} V | RMS EMF = {rms_emf:.2f} V | Instantaneous EMF(t={time_t}s) = {instant_emf:.2f} V")

    # 3. LC Inductor-Capacitor RF Resonator & Power Amplifier Scaling
    rf_freq_hz = 1.0 / (2.0 * math.pi * math.sqrt(inductance_h * capacitance_f))
    rf_freq_mhz = rf_freq_hz / 1e6
    input_power_w = 50.0
    amplified_power_kw = (input_power_w * 10000.0) / 1000.0  # 50 W -> 500 kW stage

    print(f"\nLC Resonant Frequency (L={inductance_h} H, C={capacitance_f} F) = {rf_freq_mhz:.2f} MHz (FM Band ~100 MHz)")
    print(f"RF Power Amplifier Stage: {input_power_w:.0f} W -> {amplified_power_kw:.0f} kW")


if __name__ == "__main__":
    model_page_30()
