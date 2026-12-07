import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "TeX Gyre Heros",
    "mathtext.it": "TeX Gyre Heros:italic",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "mathtext.cal": "TeX Gyre Heros",
    "mathtext.sf": "TeX Gyre Heros",
    "pdf.fonttype": 42,
})

CURVES = [
    ("heuristic",      "Ours, heuristic",  "#0F4D92", "o", "-"),
    ("guaranteed",     "Ours, guaranteed", "#3775BA", "s", "--"),
    ("maslov-zindorf", "Maslov–Zindorf",   "#B64342", "^", "-"),
]
SIZES = [2 ** e for e in range(3, 13)]


def read_depths(path):
    depths = defaultdict(lambda: defaultdict(list))
    with open(path) as file:
        for row in csv.DictReader(file):
            depths[row["method"]][int(row["n"])].append(int(row["depth"]))
    return depths


def factor(n, scaled):
    if not scaled:
        return 1
    return math.log2(n) / n


def reference(n, scaled):
    return 4 * n / math.log2(n) * factor(n, scaled)


def plotted(depths, scaled):
    values = {}
    for method, *_ in CURVES:
        sizes = sorted(depths[method])
        values[method] = [(n, statistics.mean(depths[method][n]) * factor(n, scaled),
                           (statistics.stdev(depths[method][n]) if len(depths[method][n]) > 1 else 0) * factor(n, scaled))
                          for n in sizes]
    return values


def panel(depths, scaled, ylabel, path, legend):
    figure, axes = plt.subplots(figsize=(3.3, 2.7))
    values = plotted(depths, scaled)
    for method, label, color, marker, style in CURVES:
        sizes, means, spread = zip(*values[method])
        axes.errorbar(sizes, means, yerr=spread, color=color, marker=marker, linestyle=style, linewidth=1.3,
                      markersize=3.8, elinewidth=0.8, capsize=2, capthick=0.8, label=label)
    grid = [2 ** (3 + 9 * i / 400) for i in range(401)]
    axes.plot(grid, [reference(n, scaled) for n in grid],
              color="black", linestyle=":", linewidth=1, label=r"$4n/\log_2 n$")
    axes.set_xscale("log", base=2)
    axes.set_xticks(SIZES, [rf"$2^{{{e}}}$" for e in range(3, 13)])
    axes.minorticks_off()
    axes.set_xlim(6.5, 5000)
    if scaled:
        top = max([4] + [mean + err for rows in values.values() for _, mean, err in rows])
        axes.set_ylim(0, 5 * math.ceil(1.05 * top / 5))
    else:
        axes.set_ylim(bottom=0)
    axes.set_xlabel(r"number of qubits $n$")
    axes.set_ylabel(ylabel)
    if legend:
        handles, labels = axes.get_legend_handles_labels()
        order = list(range(1, len(handles))) + [0]
        axes.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", handlelength=2.4)
    figure.tight_layout(pad=0.3)
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "figures", help="output folder")
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    depths = read_depths(ROOT / "data" / "depths.csv")
    panel(depths, scaled=False, ylabel="depth",
          path=folder / "numerics_depth_a.pdf", legend=True)
    panel(depths, scaled=True, ylabel=r"depth divided by $n/\log_2 n$",
          path=folder / "numerics_depth_b.pdf", legend=False)
    print(f"wrote {folder / 'numerics_depth_a.pdf'} and {folder / 'numerics_depth_b.pdf'}")


if __name__ == "__main__":
    main()
