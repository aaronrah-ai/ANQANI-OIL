from decimal import Decimal, getcontext

getcontext().prec = 28


class EulerGeometricScalingLadder:
    """
    Implements the Discrete Geometric Scaling Framework at base x = e (2.718):
    - Locks out continuous limits (dx) via stepped packet accumulation.
    - Executes the 3-Tier Discrete Ladder: 'x sum x, x times, n times'.
    - Collapses upper boundaries e^(n-1) into discrete sums of squares.
    """

    def __init__(self, e_val: str = "2.718"):
        self.e = Decimal(e_val)
        self.int_times = int(self.e)           # 2 full integer additions
        self.dec_times = self.e - Decimal("2") # 0.718 decimal remainder

    def run_three_tier_ladder(self):
        """Demonstrates Tiers 1, 2, and 3 explicitly with step-by-step prints."""
        print(f"\n{'='*72}")
        print(f"THREE-TIER DISCRETE LADDER AT BASE x = e ({self.e})")
        print(f"{'='*72}")

        # Tier 1: Core Action (e sum e)
        tier_1 = self.e + self.e
        print(f"\n[Tier 1 — Core Action: 'e sum e']")
        print(f"  {self.e} + {self.e} = {tier_1:.4f}")

        # Tier 2: First Operational Level (e times -> e^2)
        dec_part_2 = self.e * self.dec_times
        e_squared = tier_1 + dec_part_2
        print(f"\n[Tier 2 — First Operational Level: 'e times' -> e^2]")
        print(f"  Integer Loop ({self.int_times} times): {self.e} + {self.e} = {tier_1:.4f}")
        print(f"  Decimal Remainder ({self.dec_times} times): {self.e} * {self.dec_times} = {dec_part_2:.4f}")
        print(f"  Fundamental Square Unit (e^2): {tier_1:.4f} + {dec_part_2:.4f} = {e_squared:.4f}")

        # Tier 3: Escalating Scaling Level (n times -> e^3)
        int_part_3 = e_squared + e_squared
        dec_part_3 = e_squared * self.dec_times
        e_cubed = int_part_3 + dec_part_3
        print(f"\n[Tier 3 — Escalating Scaling Level: 'n times' -> e^3]")
        print(f"  Integer Loop ({self.int_times} * e^2): {e_squared:.4f} + {e_squared:.4f} = {int_part_3:.4f}")
        print(f"  Decimal Remainder ({self.dec_times} * e^2): {e_squared:.4f} * {self.dec_times} = {dec_part_3:.4f}")
        print(f"  Escalated Packet State (e^3): {int_part_3:.4f} + {dec_part_3:.4f} = {e_cubed:.4f}")

    def sum_of_squares_collapse_table(self, max_n: int = 5):
        """
        Evaluates ∑_{k=1}^{e^(n-1)} e = e * e^(n-1) = e^n across levels n = 1..max_n
        and prints the structured decomposition table from the document.
        """
        print(f"\n{'='*72}")
        print(f"SUM-OF-SQUARES COLLAPSE TABLE: ∑_(k=1)^(e^(n-1)) e = 2*e^(n-1) + 0.718*e^(n-1)")
        print(f"{'='*72}")
        header = f"{'Level (n)':<12} | {'Boundary e^(n-1)':<18} | {'2*e^(n-1) + 0.718*e^(n-1)':<28} | {'State (e^n)':<14}"
        print(header)
        print("-" * len(header))

        boundary = Decimal("1.0000")  # e^0 = 1
        for n in range(1, max_n + 1):
            int_sum = boundary + boundary
            dec_sum = boundary * self.dec_times
            state_en = int_sum + dec_sum

            decomp_str = f"{int_sum:.4f} + {dec_sum:.4f}"
            print(f"n = {n:<8} | {boundary:<18.4f} | {decomp_str:<28} | {state_en:<14.4f}")

            # Advance boundary to e^n for next operational level
            boundary = state_en


if __name__ == "__main__":
    ladder = EulerGeometricScalingLadder(e_val="2.718")
    ladder.run_three_tier_ladder()
    ladder.sum_of_squares_collapse_table(max_n=5)
