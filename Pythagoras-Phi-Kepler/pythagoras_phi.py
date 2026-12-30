import math

print("=== PAGE 121: PYTHAGORAS THEOREM AND THE GOLDEN RATIO ===")

# 1. Base triangle: 1^2 + 0.5^2 = x^2 -> sqrt(1.25)
x_base = math.sqrt(1**2 + 0.5**2)
golden_ratio = 0.5 + x_base
print(f"1^2 + 0.5^2 = 1.25  -->  sqrt(1.25) = {x_base:.6f}")
print(f"Golden Ratio = 0.5 + sqrt(1.25) = {golden_ratio:.6f}")

# 2. Triangle with legs 4 and 0.5 -> 65/4
hyp_sq = 4**2 + 0.5**2
hyp_65_4 = math.sqrt(hyp_sq)
theta_deg = math.degrees(math.atan(math.sqrt(16.25) / 2.0))
print(f"4^2 + 0.5^2 = {hyp_sq} = 65/4  -->  Hypotenuse = sqrt(65/4) = {hyp_65_4:.6f}")
print(f"theta = tan^-1(sqrt(16.25) / 2) = {theta_deg:.2f} degrees")

# 3. Triangle with side half of 9 (4.5) & fraction identities: 2*(32/4) + (1/4) = 65/4
frac_sum = 2 * (32 / 4) + (1 / 4)
print(f"2 * (32/4) + (1/4) = 64/4 + 1/4 = {frac_sum} (65/4)")

# 4. Halved hypotenuse & quartered fraction: sqrt(65)/4 = sqrt(65/16)
halved_hyp = math.sqrt(65) / 4.0
quarter_sq = 2**2 + 0.25**2
quarter_hyp = math.sqrt(quarter_sq)
print(f"sqrt(65/4) / 2 = sqrt(65)/4 = {halved_hyp:.6f}")
print(f"2^2 + 0.25^2 = {quarter_sq} = 65/16  -->  sqrt(65/16) = {quarter_hyp:.6f}")
