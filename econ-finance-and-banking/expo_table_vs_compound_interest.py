import math


def compare_growth_models(principal=1.0, annual_rate=1.0, max_n=10):
    """
    Compares:
      1. Table Self-Compounding: n^((n-1)^2 / n) * n^((n-1) / n) = n^(n-1)
      2. Discrete Compound Interest: P * (1 + r/m)^(m*t) where periods k = n - 1
      3. Continuous Compounding (Euler's e): P * e^(r * k)
    """
    print("=" * 96)
    print(f"COMPARISON: TABLE IDENTITY n^(n-1) VS. COMPOUND INTEREST (P={principal}, r={annual_rate*100:.0f}%)")
    print("=" * 96)
    print(f"{'n':<4} | {'Periods (k=n-1)':<15} | {'Table n^(n-1)':<18} | {'Discrete CI (1+r)^k':<22} | {'Continuous P*e^(rk)':<20}")
    print("-" * 96)

    for n in range(1, max_n + 1):
        k = n - 1  # Matching number of compounding steps

        # 1. Your table's split fractional product
        part_a = n ** ((k ** 2) / n)
        part_b = n ** (k / n)
        table_val = part_a * part_b

        # 2. Standard Compound Interest with m=1 compounding per period (base = 1 + r)
        discrete_ci = principal * ((1.0 + annual_rate) ** k)

        # 3. Continuous Compounding limit using Euler's e
        continuous_ci = principal * math.exp(annual_rate * k)

        print(f"{n:<4} | {k:<15} | {table_val:<18,.2f} | {discrete_ci:<22,.2f} | {continuous_ci:<20,.2f}")

    print("=" * 96)


if __name__ == "__main__":
    # With r = 1.0 (100% rate), Discrete CI base is (1 + 1) = 2, matching n=2 in your table!
    compare_growth_models(principal=1.0, annual_rate=1.0, max_n=10)
