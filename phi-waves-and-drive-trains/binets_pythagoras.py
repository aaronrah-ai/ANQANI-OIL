import math


def model_page_27(hypotenuse_c=10.0):
    print("=== PAGE 27: FIBONACCI, LOGARITHMS & PYTHAGOREAN TRIANGLE ===")

    # 1. Constants & Logarithmic / Exponential Identities
    phi = 1.618
    sqrt5 = 2.236  # sqrt(5) approximation shown on page
    f8 = 21        # 8th Fibonacci number

    ln_num = math.log(f8 * sqrt5)
    ln_phi = math.log(phi)
    rhs_ratio = ln_num / ln_phi

    print(f"F_8 = {f8}, sqrt(5) ≈ {sqrt5}, Phi = {phi}")
    print(f"ln(21 * 2.236) / ln(1.618) = {ln_num:.4f} / {ln_phi:.4f} = {rhs_ratio:.4f}")

    # 2. Reverse Fibonacci / Binet order n from F_8 = 21
    n_approx = math.log(f8 * math.sqrt(5)) / math.log((1 + math.sqrt(5)) / 2)
    print(f"Reverse Binet Order for F_n = 21: n = ln(21 * sqrt(5)) / ln(Phi) = {n_approx:.2f}")

    # 3. Exponential & Base-10 Log comparisons
    print(f"ln(5) = {math.log(5):.4f} | e^0.5 = {math.exp(0.5):.4f} | e^1.618 = {math.exp(1.618):.4f}")
    print(f"log10(41.5) = {math.log10(41.5):.6f} (Matches Phi = 1.618)")

    # 4. Solve x^2 + cos(26 deg) = ln(21 * 2.236) / ln(1.618)
    cos_26 = math.cos(math.radians(26.0))
    x_squared = rhs_ratio - cos_26
    x_val = math.sqrt(max(x_squared, 0.0))
    print(f"cos(26°) = {cos_26:.6f}")
    print(f"x^2 = {rhs_ratio:.4f} - {cos_26:.4f} = {x_squared:.4f}  -->  x = {x_val:.4f}")

    # 5. SOHCAHTOA & Pythagorean Theorem (c^2 = a^2 + b^2)
    adjacent_b = hypotenuse_c * cos_26
    opposite_a = math.sqrt(hypotenuse_c**2 - adjacent_b**2)
    print(f"\nRight Triangle (Hypotenuse c = {hypotenuse_c}, Angle = 26°):")
    print(f"Adjacent (b = c * cos 26°) = {adjacent_b:.4f}")
    print(f"Opposite (a = sqrt(c^2 - b^2)) = {opposite_a:.4f}")


if __name__ == "__main__":
    model_page_27(hypotenuse_c=10.0)
