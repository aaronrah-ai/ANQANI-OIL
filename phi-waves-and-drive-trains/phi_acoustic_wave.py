import math


def model_page_29(decibels=70.0, freq_hz=440.0, distance_x=0.5, time_t=0.001):
    print("=== PAGE 29: GOLDEN RATIO LOG & ACOUSTIC COSINE WAVE ===")

    # 1. Golden Ratio Log Identity: log10(41.5) ≈ 1.618
    log10_41_5 = math.log10(41.5)
    print(f"log10(41.5) = {log10_41_5:.6f} ≈ 1.618 (Phi)")
    print(f"Comparison: e^0.5 = {math.exp(0.5):.4f} | ln(5) = {math.log(5):.4f}")

    # 2. Acoustic Amplitude from Decibels (Reference threshold p0 = 20e-6 Pa)
    p0 = 20e-6
    amplitude_pa = p0 * (10 ** (decibels / 20.0))

    # 3. Wave parameters at 440 Hz and harmonic expression (440 * 8 + 21)
    speed_of_sound = 343.0  # m/s in air
    omega = 2.0 * math.pi * freq_hz
    wave_number_k = omega / speed_of_sound
    phase_phi = log10_41_5  # Using Phi (1.618 rad) as phase shift

    # Cosine wave equation: s(x, t) = A * cos(k*x - w*t + phi)
    displacement = amplitude_pa * math.cos(wave_number_k * distance_x - omega * time_t + phase_phi)

    # Harmonic frequency calculation shown on page: 440Hz * 8 + 21
    harmonic_freq = (freq_hz * 8) + 21
    harmonic_omega = 2.0 * math.pi * harmonic_freq
    harmonic_wave = amplitude_pa * math.cos((harmonic_omega / speed_of_sound) * distance_x - harmonic_omega * time_t + phase_phi)

    print(f"\nSound Level = {decibels} dB -> Pressure Amplitude = {amplitude_pa:.5f} Pa")
    print(f"Base Frequency = {freq_hz} Hz | Angular Freq (w) = {omega:.2f} rad/s")
    print(f"Wave Number (k) = {wave_number_k:.4f} rad/m")
    print(f"s(x={distance_x}m, t={time_t}s) = {displacement:.6f} Pa")
    print(f"Harmonic Frequency (440 * 8 + 21) = {harmonic_freq} Hz -> Wave Value = {harmonic_wave:.6f} Pa")


if __name__ == "__main__":
    model_page_29()
