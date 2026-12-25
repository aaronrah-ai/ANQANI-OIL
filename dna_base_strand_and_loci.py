from dataclasses import dataclass
import math

LOG4_3 = math.log(3, 4)

@dataclass
class Segment:
    kind: str
    index: int
    length: int

def map_chromosome(segments: list[Segment]) -> list[dict]:
    cursor = 0
    rows = []

    for seg in segments:
        g_start = cursor + 1
        g_end = cursor + seg.length
        cursor = g_end

        # 4^g_end - 4^(g_end - 1) = 3 * 4^(g_end - 1) -> in base 4 log: (g_end - 1) + log4(3)
        step_log4 = (g_end - 1) + LOG4_3

        rows.append({
            "label": f"{seg.kind.capitalize()} {seg.index}",
            "log4_span": f"{g_start}..{g_end}",
            "global_ratio": f"4^{g_end} / 4^{g_start - 1}",
            "local_power": f"4^{seg.length}",
            "last_step": f"4^({g_end - 1} -> {g_end})",
            "last_step_log4": f"log4 = {step_log4:.4f}",
        })

    return rows

def label_base(segments: list[Segment], position: int) -> str:
    if position < 1:
        raise ValueError("Position must be >= 1.")

    cursor = 0
    for seg in segments:
        if position <= cursor + seg.length:
            local_pos = position - cursor
            step_log4 = (position - 1) + LOG4_3
            return (
                f"log4 index: {position} | Global: 4_({position}) "
                f"[4^({position - 1} -> {position}), step log4 = {step_log4:.4f}] | "
                f"Local: {seg.kind.capitalize()} {seg.index}, 4_({local_pos}) of 4^{seg.length}"
            )
        cursor += seg.length
    raise ValueError(f"Position {position} exceeds chromosome length ({cursor}).")

def encode_strand_base4(seq: str) -> str:
    digits = {"A": "0", "C": "1", "G": "2", "T": "3"}
    clean = seq.strip().upper()
    return "".join(digits[b] for b in clean)

if __name__ == "__main__":
    layout = [
        Segment("intron", 1, 100),
        Segment("exon", 1, 50),
        Segment("intron", 2, 1200),
        Segment("exon", 2, 90),
    ]

    for row in map_chromosome(layout):
        print(
            f"{row['label']:10s} | log4: {row['log4_span']:10s} | "
            f"Ratio: {row['global_ratio']:15s} = {row['local_power']:6s} | "
            f"Last: {row['last_step']} ({row['last_step_log4']})"
        )

    print()
    print(label_base(layout, 100))
    print(label_base(layout, 101))
    print()
    print("Sample base-4 strand code (ATGCT):", encode_strand_base4("ATGCT"))
