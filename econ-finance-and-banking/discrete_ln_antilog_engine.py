from decimal import Decimal, getcontext

# Set high precision for multi-stage R^10 peeling and 10th-root scaling
getcontext().prec = 36


class DiscreteNaturalLogAntilogEngine:
    """
    Pure-discrete Natural Logarithm ln(Y) and Antilogarithm (e^n) engine
    using base e = 2.718 without calling math.log() or math.exp().
    """

    def __init__(self, base: str = "2.718"):
        self.e = Decimal(base)

    def _integer_power(self, val: Decimal, exp: int) -> Decimal:
        """Computes val^exp via discrete multiplication."""
        if exp == 0:
            return Decimal("1")
        result = Decimal("1")
        for _ in range(exp):
            result *= val
        return result

    def _nth_root_discrete(self, val: Decimal, root: int = 10) -> Decimal:
        """Finds the discrete 10th root via Newton-Raphson iterations."""
        if val == Decimal("1"):
            return Decimal("1")
        guess = Decimal("1") + (val - Decimal("1")) / Decimal(root)
        r_dec = Decimal(root)
        for _ in range(40):
            power_minus_1 = self._integer_power(guess, root - 1)
            guess = ((r_dec - Decimal("1")) * guess + val / power_minus_1) / r_dec
        return guess

    def discrete_ln(self, Y_input: str, decimal_digits: int = 6) -> dict:
        """
        Stage 1: Peels boundary layers (Y / e) to find integer n and differential boundary e^(n-1).
        Stage 2: Raises remainder R^10 iteratively to extract exact decimal digits of ln(Y).
        """
        Y = Decimal(str(Y_input))
        print(f"\n{'='*65}")
        print(f"DISCRETE NATURAL LOGARITHM SOLVER: ln({Y}) at base e = {self.e}")
        print(f"{'='*65}")

        if Y <= Decimal("0"):
            raise ValueError("Target Y must be positive.")

        # --- STAGE 1: Discrete Layer Peeling ---
        print("\n[Stage 1: Discrete Layer Peeling]")
        current = Y
        divisions = 0
        differential_boundary = None

        while current >= self.e:
            current = current / self.e
            divisions += 1
            if divisions == 1:
                differential_boundary = current
                print(f"  Step 1 (Differential Boundary e^(n-1)): {Y} / {self.e} = {differential_boundary:.6f}")
            else:
                print(f"  Step {divisions} (Peeling layer): -> {current:.6f}")

        n_int = divisions
        remainder = current
        print(f"  -> Integer Exponent (n_int): {n_int}")
        print(f"  -> Remaining Value (1 <= R < {self.e}): {remainder:.8f}")

        # --- STAGE 2: Decimal Remainder Resolution (R^10 Loop) ---
        print("\n[Stage 2: Decimal Remainder Resolution (R^10 Digit Extraction)]")
        extracted_digits = []
        r_curr = remainder

        for d in range(1, decimal_digits + 1):
            if abs(r_curr - Decimal("1")) < Decimal("1e-18"):
                extracted_digits.append(0)
                print(f"  Digit {d}: Remainder is 1.0 -> Digit = 0 (Exact Stop)")
                continue

            r_10 = self._integer_power(r_curr, 10)
            digit_count = 0
            while r_10 >= self.e:
                r_10 = r_10 / self.e
                digit_count += 1

            extracted_digits.append(digit_count)
            r_curr = r_10
            print(f"  Digit {d}: R^10 peeled {digit_count} times -> Digit = {digit_count} | New R = {r_curr:.6f}")

        frac_str = "".join(str(d) for d in extracted_digits)
        n_total = Decimal(f"{n_int}.{frac_str}")
        print(f"\n[FINAL RESULT] ln({Y}) = {n_total}")

        return {
            "Y": Y,
            "differential_boundary": differential_boundary,
            "n_int": n_int,
            "n_total": n_total
        }

    def discrete_antilog(self, n_input: str, decimal_digits: int = 6) -> Decimal:
        """
        Reverses discrete_ln:
        1. Reconstructs e^(n_int) via sum-of-squares boundary stacking (2*prev + 0.718*prev).
        2. Applies nested 10th-root scaling for the fractional tail n_frac.
        """
        n_val = Decimal(str(n_input))
        print(f"\n{'='*65}")
        print(f"DISCRETE ANTILOGARITHM SOLVER: e^{n_val} at base e = {self.e}")
        print(f"{'='*65}")

        n_int = int(n_val)
        n_frac = n_val - Decimal(n_int)

        # --- PART 1: Whole-Number Ladder ---
        print("\n[Part 1: Whole-Number Sum-of-Squares Ladder]")
        if n_int == 0:
            y_int = Decimal("1")
            print("  Level 0: e^0 = 1.000000")
        else:
            y_int = Decimal("1")
            int_part_of_e = int(self.e)          # 2
            dec_part_of_e = self.e - Decimal(2)  # 0.718

            for level in range(1, n_int + 1):
                boundary = y_int
                sum_int_blocks = sum(boundary for _ in range(int_part_of_e))
                dec_remainder = boundary * dec_part_of_e
                y_int = sum_int_blocks + dec_remainder
                print(
                    f"  Level {level} (Boundary e^{level-1} = {boundary:.4f}): "
                    f"({boundary:.4f} + {boundary:.4f}) + ({boundary:.4f} * {dec_part_of_e}) = {y_int:.6f}"
                )

        # --- PART 2: Decimal Remainder Scaling (Nested 10th Roots) ---
        print("\n[Part 2: Decimal Remainder Scaling (Nested 10th Roots)]")
        y_frac = Decimal("1")
        current_root_base = self.e
        frac_scaled = n_frac

        for d in range(1, decimal_digits + 1):
            current_root_base = self._nth_root_discrete(current_root_base, 10)
            frac_scaled *= Decimal("10")
            digit = int(frac_scaled)
            frac_scaled -= Decimal(digit)

            if digit > 0:
                step_factor = self._integer_power(current_root_base, digit)
                y_frac *= step_factor
                print(f"  Decimal Place {d} (Digit = {digit}): Multiplied by (e^(1/10^{d}))^{digit} = {step_factor:.6f}")

        total_Y = y_int * y_frac
        print(f"\n[FINAL RESULT] e^{n_val} = {total_Y:.6f}")
        return total_Y


if __name__ == "__main__":
    engine = DiscreteNaturalLogAntilogEngine(base="2.718")

    # Test 1: Exact integer power e^3 = 20.079291
    res_exact = engine.discrete_ln("20.079291", decimal_digits=5)
    engine.discrete_antilog("3.00000", decimal_digits=5)

    # Test 2: Continuous non-integer target Y = 41.50
    res_cont = engine.discrete_ln("41.50", decimal_digits=6)
    engine.discrete_antilog(str(res_cont["n_total"]), decimal_digits=6)
