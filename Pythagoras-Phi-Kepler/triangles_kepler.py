import math

print("=== PAGE 128: TRIANGLES COMPARING HYPOTENUSE & KEPLER TRIANGLE ===")

# 1. Angle relations: cos^-1(2 / 4.5) and (sqrt(65/4)/2) / 4.5
angle_cos = math.degrees(math.acos(2.0 / 4.5))
angle_A = 180.0 - 90.0 - angle_cos
ratio_hyp = (math.sqrt(65.0 / 4.0) / 2.0) / 4.5
print(f"cos^-1(2 / 4.5) = {angle_cos:.2f} deg | Angle A = {angle_A:.2f} deg (theta + A + 90 = 180)")
print(f"(sqrt(65/4)/2) / 4.5 = {ratio_hyp:.6f}")

# 2. Kepler Triangle & Golden Ratio squared: (0.5 + sqrt(1.25))^2 = 1 + Phi = Phi^2
phi = 0.5 + math.sqrt(1.25)
phi_sq_expanded = (0.25 + 1.25) + 2 * (math.sqrt(0.25) * math.sqrt(1.25))
n_kepler = (phi**2) / (4.5 * (math.sqrt(65.0 / 4.0) / 2.0))
print(f"1^2 + (1.618^0.5)^2 = 1 + Phi = {1 + phi:.6f}")
print(f"(sqrt(0.25) + sqrt(1.25))^2 = {phi_sq_expanded:.5f} = Phi^2")
print(f"n = (0.5 + sqrt(1.25))^2 / (4.5 * sqrt(65/4)/2) = {n_kepler:.6f}")

# 3. Hypotenuse ratio scaling & solving for n = 7.70
scaled_val = math.sqrt(2.618 / 2.886) * 4.5
diff = 4.5 - 4.29
n_val = 1.618 / diff
print(f"sqrt(2.618 / 2.886) * 4.5 = {scaled_val:.3f}")
print(f"4.5 - 4.29 = {diff:.3f}  -->  n = 1.618 / {diff:.3f} = {n_val:.2f}")
