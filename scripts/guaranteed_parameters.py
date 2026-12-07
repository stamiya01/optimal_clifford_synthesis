import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clifford_depth import heuristic
from clifford_depth import register_addition as ra


def splits(size):
    if size <= 1:
        return set()
    s = (size + 1) // 2
    t = size - s
    return {(s, t)} | splits(s) | splits(t)


def main():
    with open(ROOT / "data" / "inputs.csv") as file:
        sizes = sorted({int(row["n"]) for row in csv.DictReader(file)})
    occurs_at = defaultdict(list)
    for n in sizes:
        for pair in splits(n):
            occurs_at[pair].append(n)

    print("register additions in the recursive splits: s source wires, t target wires, m = max(s, t),")
    print("the minimum over c of the depth bound, the minimizing c with its lambda, and the circuit used")
    print(f"{'s':>5} {'t':>5} {'minimum':>8} {'c':>3} {'lambda':>6}   {'circuit':<30} n")
    for s, t in sorted(occurs_at, key=lambda pair: (max(pair), pair)):
        minimum = ra.finite_size_minimum(s, t)
        used = "shallower of direct and staged" if minimum.depth < max(s, t) else "direct"
        sizes_text = ", ".join(str(n) for n in occurs_at[s, t])
        print(f"{s:5d} {t:5d} {minimum.depth:8d} {minimum.c:3d} {minimum.lam:6d}   {used:<30} {sizes_text}")

    first = next(m for m in itertools.count(1) if ra.asymptotic_parameters(m) is not None)
    print(f"\nsmallest m with the staged case of the asymptotic parameters: {first} "
          f"with (c, lambda) = {ra.asymptotic_parameters(first)}")

    print("\nblock widths of the heuristic for m = max(s, t)")
    largest = max(max(pair) for pair in occurs_at)
    groups = []
    for m in range(1, largest + 1):
        widths = heuristic.widths_to_try(m)
        if groups and groups[-1][2] == widths:
            groups[-1][1] = m
        else:
            groups.append([m, m, widths])
    for smallest, last, widths in groups:
        print(f"  m = {smallest:4d} to {last:4d}: {', '.join(str(c) for c in widths)}")


if __name__ == "__main__":
    main()
