import math


def model_page_12_trade():
    print("=" * 68)
    print("PAGE 12: ARABIC NUMBERS AND TRADE — EXPONENT SCALING")
    print("=" * 68)

    # Step 1: Power of a power rule: (10^0.9)^10 = 10^(0.9 * 10) = 10^9
    base_val = 10 ** 0.9
    combined_exp = 0.9 * 10
    result_power = base_val ** 10
    exact_billion = 10 ** 9

    print("\n[Step 1: Raising 10^0.9 to the Power of 10]")
    print(f"  Base 10^0.9 = {base_val:.6f}")
    print(f"  Exponent rule: (10^0.9)^10 = 10^(0.9 * 10) = 10^{combined_exp:.0f}")
    print(f"  Computed (10^0.9)^10 = {result_power:,.1f} (Exact 10^9 = {exact_billion:,})")

    # Step 2: Logarithmic verification
    print("\n[Step 2: Logarithmic Verification]")
    log_x = math.log10(base_val)
    log_x10 = 10 * log_x
    print(f"  Let x = 10^0.9 -> log10(x) = {log_x:.4f}")
    print(f"  log10(x^10) = 10 * 0.9 = {log_x10:.4f} -> x^10 = 10^9 = {10**log_x10:,.0f}")

    # Step 3: Trade Revenue Model (Number of Products * Price per Product)
    print("\n[Step 3: Trade Total Revenue Model]")
    exp_products = 8.1
    exp_price = 0.9
    num_products = 10 ** exp_products
    price_per_product = 10 ** exp_price
    total_revenue = num_products * price_per_product

    print(f"  1. Number of products: 10^{exp_products} = {num_products:,.2f}")
    print(f"  2. Price per product:  10^{exp_price} = {price_per_product:.6f}")
    print(f"  3. Combine exponents:  10^({exp_products} + {exp_price}) = 10^{exp_products + exp_price:.0f}")
    print(f"  4. Total Revenue:      {total_revenue:,.2f}\n")


if __name__ == "__main__":
    model_page_12_trade()
