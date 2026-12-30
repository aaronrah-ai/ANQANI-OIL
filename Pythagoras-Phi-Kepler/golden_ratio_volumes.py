import math

print("=== PAGE 130: GOLDEN RATIO SAMPLE EQUATIONS & VOLUMES ===")

phi = 1.618
sqrt5 = math.sqrt(5.0)

# 1. Binet's formula for n = 15: (phi^15 - (1 - phi)^15) / sqrt(5)
n = 15
F_15 = (phi**n - (1.0 - phi) ** n) / sqrt5
print(f"Binet's formula for n = 15: (phi^15 - (1 - phi)^15) / sqrt(5) = {F_15:.4f}")

# 2. Logarithmic spherical volume with lambda = 8.2915
lam = 8.2915
r = math.log10(41.5)
eq_1 = (4.0 / 3.0) * math.pi * (r**3) * (math.pi * math.log10(58.5) + lam)
print(f"r = log10(41.5) = {r:.6f}")
print(f"(4/3)*pi*(log10 41.5)^3 * (pi*log10 58.5 + 8.2915) = {eq_1:.6f}")

# 3. Second volume equation: (7.70 / 3) * r^2 * pi
eq_2 = (7.70 / 3.0) * (r**2) * math.pi
print(f"(7.70 / 3) * r^2 * pi = {eq_2:.6f}")

# 4. Summation: Sum (F_k / 2 + 1.5) from k = 1 to 15
total_sum = 0.0
for k in range(1, n + 1):
    f_k = (phi**k - (1.0 - phi) ** k) / sqrt5
    total_sum += (f_k / 2.0) + 1.5
print(f"Summation Sum_(n=1..15) (F_n / 2 + 1.5) = {total_sum:.4f}")
