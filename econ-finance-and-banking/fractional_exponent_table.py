import math


def generate_exponent_table(start_n=1, end_n=10, swap_first_two_cols=False, swap_rows=None):
    """
    Models the table:
      Col 0: n
      Col 1: n^((n-1)^2 / n)
      Col 2: n^((n-1) / n)
      Col 3: Product = n^(n-1)

    Parameters:
      start_n (int): Starting integer n (must be >= 1).
      end_n (int): Ending integer n.
      swap_first_two_cols (bool): If True, swaps the two fractional-exponent columns.
      swap_rows (dict[int, tuple[bool, bool]]): Optional per-row overrides {n: (swap_c1_c2, swap_n_with_c1)}
                                                to interchange values within specific rows.
    """
    if swap_rows is None:
        swap_rows = {}

    if not swap_first_two_cols:
        headers = ["n", "n^((n-1)^2 / n)", "n^((n-1) / n)", "Product = n^(n-1)"]
    else:
        headers = ["n", "n^((n-1) / n)", "n^((n-1)^2 / n)", "Product = n^(n-1)"]

    print("=" * 92)
    print(f"FRACTIONAL EXPONENT IDENTITY TABLE (n = {start_n} to {end_n} | Swap Cols 1&2: {swap_first_two_cols})")
    print("=" * 92)
    print(f"{headers[0]:<6} | {headers[1]:<24} | {headers[2]:<24} | {headers[3]:<30}")
    print("-" * 92)

    for n in range(start_n, end_n + 1):
        exp1_num = (n - 1) ** 2
        exp2_num = n - 1

        val1 = n ** (exp1_num / n)
        val2 = n ** (exp2_num / n)
        exact_prod = n ** (n - 1)

        # Format clean symbolic strings matching your table
        if n == 1:
            str1 = "1^(0/1) = 1"
            str2 = "1^(0/1) = 1"
            prod_str = "1 x 1 = 1"
        elif n == 2:
            str1 = "2^(1/2) = sqrt(2)"
            str2 = "2^(1/2) = sqrt(2)"
            prod_str = "sqrt(2) x sqrt(2) = 2"
        else:
            str1 = f"{n}^({exp1_num}/{n}) ({val1:.4f})"
            str2 = f"{n}^({exp2_num}/{n}) ({val2:.4f})"
            prod_str = f"{n}^({exp1_num}/{n}) x {n}^({exp2_num}/{n}) = {n}^{n-1} = {exact_prod}"

        col0 = str(n)
        col1, col2 = (str2, str1) if swap_first_two_cols else (str1, str2)

        # Apply optional row-level interchanges between the first two columns
        if n in swap_rows:
            swap_exprs, swap_n_col = swap_rows[n]
            if swap_exprs:
                col1, col2 = col2, col1
                # Update product display order to match swapped columns
                if n > 2:
                    prod_str = f"{col1.split()[0]} x {col2.split()[0]} = {n}^{n-1} = {exact_prod}"
            if swap_n_col:
                col0, col1 = col1, col0

        print(f"{col0:<6} | {col1:<24} | {col2:<24} | {prod_str:<30}")

    print("=" * 92 + "\n")


if __name__ == "__main__":
    # 1. Standard Table matching your image (n = 1 to 10)
    generate_exponent_table(start_n=1, end_n=10, swap_first_two_cols=False)

    # 2. Custom Input Range with the First Two Expression Columns Swapped (n = 3 to 12)
    generate_exponent_table(start_n=3, end_n=12, swap_first_two_cols=True)

    # 3. Selective Row-by-Row Interchange (e.g., swap expressions on row n=4, swap n & Col 1 on row n=5)
    custom_row_swaps = {
        4: (True, False),   # Interchanges n^(9/4) and n^(3/4) on row 4
        5: (False, True),   # Interchanges n=5 and 5^(16/5) on row 5
    }
    generate_exponent_table(start_n=1, end_n=6, swap_first_two_cols=False, swap_rows=custom_row_swaps)
