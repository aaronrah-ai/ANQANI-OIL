import math


def model_page_13_tenth_root():
    print("=" * 68)
    print("PAGE 13: APPROXIMATING THE 10TH ROOT OF 10 & log10(1.25) = 0.1")
    print("=" * 68)

    # Step 1: Test 2^10 (Upper bound check)
    print("\n[Step 1: Upper Bound Check with 2^10]")
    two_pow_10 = 2 ** 10
    print(f"  2^10 = {two_pow_10} (approx 1000) -> 10th root of 1000 ≈ 2")
    print("  Since 10 < 1000, the 10th root of 10 must be < 2")

    # Step 2: Test 1.5^10 = 3^10 / 2^10
    print("\n[Step 2: Midpoint Check with 1.5^10 = 3^10 / 2^10]")
    three_pow_10 = 3 ** 10
    ratio_1_5 = three_pow_10 / two_pow_10
    print(f"  3^10 = {three_pow_10:,} (approx 60,000) | 2^10 = {two_pow_10:,} (approx 1,000)")
    print(f"  Exact 1.5^10 = {ratio_1_5:.4f} (Approx ratio 60,000 / 1,000 = 60)")
    print("  Since 60 > 10, 1.5 is still larger than the 10th root of 10")

    # Step 3: Test 1.25^10 = 5^10 / 4^10
    print("\n[Step 3: Tight Approximation with 1.25^10 = 5^10 / 4^10]")
    five_pow_10 = 5 ** 10
    four_pow_10 = 4 ** 10
    ratio_1_25 = five_pow_10 / four_pow_10
    print(f"  5^10 = {five_pow_10:,} (approx 10,000,000)")
    print(f"  4^10 = {four_pow_10:,} (approx 1,000,000)")
    print(f"  Approx ratio: 10,000,000 / 1,000,000 = 10 (Exact 1.25^10 = {ratio_1_25:.4f})")
    print("  -> Therefore, 10th root of 10 ≈ 1.25")

    # Step 4: Logarithm Base 10 Identity
    print("\n[Step 4: Logarithm Base 10 Result]")
    exact_10th_root = 10 ** 0.1
    print(f"  10^0.1 = 1.25  -->  log10(1.25) ≈ 0.1")
    print(f"  (Exact 10^0.1 = {exact_10th_root:.6f} | Exact log10(1.25) = {math.log10(1.25):.6f})\n")


if __name__ == "__main__":
    model_page_13_tenth_root()
