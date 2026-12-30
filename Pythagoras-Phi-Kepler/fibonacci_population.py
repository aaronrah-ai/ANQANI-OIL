import math

print("=== PAGE 129: FIBONACCI EQUATION AND THE GOLDEN RATIO ===")

# Constants from Page 129
n = 7.70
a = math.sqrt(65.0 / 4.0) / 2.0  # sqrt(65)/4
phi = 1.618

print(f"n = {n}")
print(f"a = sqrt(65/4) / 2 = {a:.6f}")
print(f"Golden number Phi = {phi}")

# Fibonacci recurrence: x_n = x_(n-1) + x_(n-2)
fib = [1, 1]
for _ in range(8):
    fib.append(fib[-1] + fib[-2])
print(f"Fibonacci recurrence x_n = x_(n-1) + x_(n-2): {fib}")

# Population geography formulas: g = a * x * n  and  g = a * x^n
x = 2.0  # Sample input variable x
g_linear = a * x * n
g_power = a * (x**n)
print(f"Population geography (g = a * x * n, with x={x}): {g_linear:.6f}")
print(f"Population geography (g = a * x^n, with x={x}): {g_power:.6f}")
