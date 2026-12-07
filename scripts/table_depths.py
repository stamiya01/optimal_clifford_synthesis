import csv
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METHODS = (("maslov-zindorf", "Maslov-Zindorf"), ("heuristic", "heuristic"), ("guaranteed", "guaranteed"))


def half_up(value, digits):
    scaled = math.floor(value * 10 ** digits + Fraction(1, 2))
    return f"{scaled / 10 ** digits:.{digits}f}"


def mean(values):
    return Fraction(sum(values), len(values))


def main():
    depth = defaultdict(dict)
    with open(ROOT / "data" / "depths.csv") as file:
        for row in csv.DictReader(file):
            depth[row["method"]][int(row["n"]), int(row["input"])] = int(row["depth"])
    with open(ROOT / "data" / "inputs.csv") as file:
        inputs = sorted((int(row["n"]), int(row["input"])) for row in csv.DictReader(file))
    sizes = sorted({n for n, _ in inputs})
    keys = {n: [key for key in inputs if key[0] == n] for n in sizes}
    average = {(method, n): mean([depth[method][key] for key in keys[n]]) for method, _ in METHODS for n in sizes}
    header = f"{'n':>5} {'inputs':>6}" + "".join(f" {label:>15}" for _, label in METHODS)

    print("average depth")
    print(header)
    for n in sizes:
        print(f"{n:5d} {len(keys[n]):6d}" + "".join(f" {half_up(average[method, n], 1):>15}" for method, _ in METHODS))

    print("\naverage depth divided by n/log2 n")
    print(header)
    for n in sizes:
        ratios = [float(average[method, n]) * math.log2(n) / n for method, _ in METHODS]
        print(f"{n:5d} {len(keys[n]):6d}" + "".join(f" {ratio:15.1f}" for ratio in ratios))

    print("\nreduction of the average depth against Maslov-Zindorf (percent), and the number of inputs "
          "with a strictly smaller depth")
    print(f"{'n':>5} {'inputs':>6} {'heuristic':>15} {'guaranteed':>15} {'heuristic':>15} {'guaranteed':>15}")
    for n in sizes:
        baseline = average["maslov-zindorf", n]
        reductions = [half_up(100 * (1 - average[method, n] / baseline), 0) for method in ("heuristic", "guaranteed")]
        smaller = [sum(depth[method][key] < depth["maslov-zindorf"][key] for key in keys[n])
                   for method in ("heuristic", "guaranteed")]
        print(f"{n:5d} {len(keys[n]):6d}" + "".join(f" {value:>15}" for value in reductions)
              + "".join(f" {value:15d}" for value in smaller))


if __name__ == "__main__":
    main()
