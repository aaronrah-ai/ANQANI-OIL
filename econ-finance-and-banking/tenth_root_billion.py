import math


def model_page_15_billion_and_ninth_root():
    print("=" * 68)
    print("PAGE 15: 10TH ROOT OF 1 BILLION & 9TH ROOT OF 10^10")
    print("=" * 68)

    # Step 1: Bracketing 10th root of 1 billion (10^9) between 8 and 9
    print("\n[Step 1: 10th Root of 1 Billion (10^9)]")
    eight_pow_10 = 8 ** 10
    nine_pow_10 = 9 ** 10
    print(f"  8^10 = {eight_pow_10:,} (≈ 1,000,000,000 = 10^9)")
    print(f"  9^10 = {nine_pow_10:,} (≈ 3.49 x 10^9 -> 10th root of 10^9 < 9)")
    print("  -> Therefore, 10th root of 1,000,000,000 ≈ 8  -->  log10(8) ≈ 0.9")

    # Step 2: Expanding 10^(9/10) = 10^0.9 as 9 factors of 10^0.1 (1.25)
    print("\n[Step 2: Discrete Product Expansion of 10^0.9]")
    factors_1_25 = [1.25] * 9
    prod_1_25_9 = math.prod(factors_1_25)
    exact_10_09 = 10 ** 0.9
    print(f"  10^(9/10) = 10^0.9 = 10^(0.1 + 0.1 + ... 9x) = (10^0.1)^9")
    print(f"  Using 10^0.1 ≈ 1.25: 1.25^9 = {prod_1_25_9:.4f} ≈ 8 (Exact 10^0.9 = {exact_10_09:.4f})")

    # Step 3: Solving the 9th Root of 10^10 (10^(10/9) = 10^1.111...)
    print("\n[Step 3: 9th Root of 10^10 -> 10^(10/9) = 10^1.111]")
    approx_9th_root = 10 * 1.25
    check_pow_9 = approx_9th_root ** 9
    exact_10_111 = 10 ** (10 / 9)
    print(f"  Recall 10th root of 10 ≈ 1.25 -> Multiply by 10: 1.25 * 10 = {approx_9th_root}")
    print(f"  Check: 12.5^9 = {check_pow_9:,.0f} (≈ 10,000,000,000 = 10^10)")
    print(f"  9th root of 10^10 = 10^(10/9) = 10^1.111 ≈ 12.5 (Exact = {exact_10_111:.4f})")

    # Step 4: Connecting 10^(0.9 + 0.1 + 0.1) = 1.25^11 -> log10(12.5) = 1.1
    print("\n[Step 4: Logarithmic Synthesis]")
    pow_1_25_11 = 1.25 ** 11
    print(f"  10^(0.9 + 0.1 + 0.1) = 10^1.1 ≈ 1.25^11 = {pow_1_25_11:.4f} ≈ 12.5")
    print(f"  -> Therefore, log10(12.5) ≈ 1.1 (Exact log10(12.5) = {math.log10(12.5):.6f})\n")


if __name__ == "__main__":
    model_page_15_billion_and_ninth_root()

