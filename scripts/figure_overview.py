import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clifford_depth import gf2, register_addition as ra
from clifford_depth.circuit import Circuit

K = np.array([[1, 0, 1, 1, 1, 1, 0],
              [1, 0, 1, 1, 0, 0, 1],
              [1, 1, 1, 1, 1, 1, 1],
              [0, 0, 1, 1, 0, 1, 0],
              [0, 1, 1, 0, 1, 1, 0],
              [1, 1, 1, 1, 0, 1, 1]], dtype=np.uint8)
t, s = K.shape
c, r = 3, 2
assert s == r * c + 1
cover = ra.BasisCover(c)
sigma = cover.num_stages
sources, targets = list(range(s)), list(range(s, s + t))


def layers(gates):
    return Circuit(s + t, gates).two_qubit_layers()


direct = ra.direct_gates(K, sources, targets)
assert np.array_equal(Circuit(s + t, direct).linear_map(), ra.addition_matrix(K))
direct_layers = layers(direct)

ours = ra.addition_with_shift(K, cover, [0] * t, [0] * r, sources, targets)
assert np.array_equal(Circuit(s + t, ours).linear_map(), ra.addition_matrix(K))
stage_part = ra.stage_gates(K[:, :r * c], cover, sources, targets)
assert ours[:len(stage_part)] == stage_part
rank_part = ours[len(stage_part):]
R = np.concatenate([gf2.zeros(t, r * c), K[:, r * c:]], axis=1)
assert np.array_equal(Circuit(s + t, rank_part).linear_map(), ra.addition_matrix(R))

segments = []
for g in stage_part:
    kind = "stage" if g[2] >= s else "blocks"
    if segments and segments[-1][0] == kind:
        segments[-1][1].append(g)
    else:
        segments.append((kind, [g]))
assert [k for k, _ in segments] == ["stage", "blocks"] * sigma

DY, REG_GAP = 0.34, 0.58
DX, LAYER_GAP = 0.14, 0.12
BOX_W, BOX_W_LAST, R_BOX_W, BOX_PAD = 0.8, 0.92, 0.96, 0.11
COL = 0.205


def wire_y(w):
    return -w * DY - (REG_GAP if w >= s else 0.0)


TOP, BOTTOM = wire_y(0), wire_y(s + t - 1)
Y_MAX, Y_MIN = TOP + 0.62, BOTTOM - 0.16


class Picture:
    def __init__(self):
        self.lines = []

    def emit(self, text):
        self.lines.append(text)

    def cnot(self, x, g):
        _, a, b = g
        yc, yt = wire_y(a), wire_y(b)
        self.emit(f"\\draw ({x:.3f},{yc:.3f}) -- ({x:.3f},{yt - 0.075:.3f});")
        self.emit(f"\\fill ({x:.3f},{yc:.3f}) circle (1.35pt);")
        self.emit(f"\\draw ({x:.3f},{yt:.3f}) circle (2.1pt);")
        self.emit(f"\\draw ({x - 0.075:.3f},{yt:.3f}) -- ({x + 0.075:.3f},{yt:.3f});")

    def separator(self, x):
        self.emit(f"\\draw[sep] ({x:.3f},{TOP + 0.14:.3f}) -- ({x:.3f},{BOTTOM - 0.14:.3f});")

    def wires(self, x0, x1):
        for w in range(s + t):
            self.emit(f"\\draw[wire] ({x0:.3f},{wire_y(w):.3f}) -- ({x1:.3f},{wire_y(w):.3f});")

    def box(self, x, w_top, w_bot, width, label):
        ya, yb = wire_y(w_top) + BOX_PAD, wire_y(w_bot) - BOX_PAD
        self.emit(f"\\draw[box] ({x - width / 2:.3f},{ya:.3f}) rectangle ({x + width / 2:.3f},{yb:.3f});")
        self.emit(f"\\node[font=\\footnotesize] at ({x:.3f},{(ya + yb) / 2:.3f}) {{{label}}};")

    def brace(self, x, w_top, w_bot, text):
        ya, yb = wire_y(w_bot) - 0.1, wire_y(w_top) + 0.1
        self.emit(f"\\draw[decorate,decoration={{brace,amplitude=2.5pt}}] ({x:.3f},{ya:.3f}) -- ({x:.3f},{yb:.3f})"
                  f" node[midway,left=3pt,font=\\footnotesize] {{{text}}};")

    def bounding_box(self, x0, x1):
        self.emit(f"\\path ({x0:.3f},{Y_MIN:.3f}) rectangle ({x1:.3f},{Y_MAX:.3f});")

    def write(self, path):
        with open(path, "w") as f:
            f.write("\\documentclass[border=0pt]{standalone}\n\\usepackage[T1]{fontenc}\n\\usepackage{lmodern}\n"
                    "\\usepackage{amsmath}\n\\usepackage{tikz}\n"
                    "\\usetikzlibrary{decorations.pathreplacing}\n\\begin{document}\n"
                    "\\begin{tikzpicture}[line width=0.45pt,\n"
                    "  wire/.style={line width=0.4pt},\n"
                    "  sep/.style={densely dotted,black!65,line width=0.6pt},\n"
                    "  box/.style={draw,fill=white,line width=0.5pt}]\n")
            f.write("\n".join(self.lines))
            f.write("\n\\end{tikzpicture}\n\\end{document}\n")


def place_layers(layers, x):
    gates, seps = [], []
    for i, layer in enumerate(layers):
        for g in sorted(layer, key=lambda g: (g[1], g[2])):
            gates.append((x, g))
            x += DX
        if i < len(layers) - 1:
            seps.append(x - DX + (DX + LAYER_GAP) / 2)
            x += LAYER_GAP
    return gates, seps, x - DX


def draw_a():
    a = Picture()
    for i in range(s):
        a.emit(f"\\node[left,font=\\footnotesize,inner sep=1.5pt] at (-0.02,{wire_y(i):.3f}) {{$x_{i + 1}$}};")
    a.brace(-0.42, 0, c - 1, "block $1$")
    a.brace(-0.42, c, 2 * c - 1, "block $2$")
    a.emit(f"\\node[left,font=\\footnotesize] at (-0.38,{wire_y(r * c):.3f}) {{residual wire}};")
    x_right = -0.42
    gap = 0.08
    col_x = []
    xpos = x_right - 0.14
    for i in reversed(range(s)):
        col_x.append(xpos)
        xpos -= COL
        if i in (r * c, c):
            xpos -= gap
    col_x = col_x[::-1]
    for j in range(t):
        for i in range(s):
            a.emit(f"\\node[font=\\footnotesize,inner sep=0pt] at ({col_x[i]:.3f},{wire_y(s + j):.3f}) {{${int(K[j, i])}$}};")
    y_top, y_bot = wire_y(s) + 0.2, wire_y(s + t - 1) - 0.2
    for i in (c, r * c):
        xr = (col_x[i - 1] + col_x[i]) / 2
        a.emit(f"\\draw[line width=0.4pt] ({xr:.3f},{y_top - 0.03:.3f}) -- ({xr:.3f},{y_bot + 0.03:.3f});")
    xl, xrr = col_x[0] - 0.16, col_x[-1] + 0.16
    a.emit(f"\\draw[line width=0.5pt] ({xl + 0.07:.3f},{y_top:.3f}) -- ({xl:.3f},{y_top:.3f}) -- ({xl:.3f},{y_bot:.3f}) -- ({xl + 0.07:.3f},{y_bot:.3f});")
    a.emit(f"\\draw[line width=0.5pt] ({xrr - 0.07:.3f},{y_top:.3f}) -- ({xrr:.3f},{y_top:.3f}) -- ({xrr:.3f},{y_bot:.3f}) -- ({xrr - 0.07:.3f},{y_bot:.3f});")
    a.emit(f"\\node[left,font=\\footnotesize] at ({xl - 0.02:.3f},{(y_top + y_bot) / 2:.3f}) {{$K={{}}$}};")
    positions, seps, last = place_layers(direct_layers, 0.2)
    xa1 = last + 0.2
    a.wires(0.0, xa1)
    for xs in seps:
        a.separator(xs)
    for xg, g in positions:
        a.cnot(xg, g)
    a.bounding_box(xl - 0.58, xa1)
    return a


def draw_b():
    b = Picture()
    x = 0.1
    stage_spans, box_columns = [], []
    for kind, gates in segments:
        if kind == "stage":
            positions, seps, last = place_layers(layers(gates), x + 0.12)
            for xs in seps:
                b.separator(xs)
            for xg, g in positions:
                b.cnot(xg, g)
            stage_spans.append((x + 0.04, last + 0.08))
            x = last + 0.12
        else:
            width = BOX_W if len(box_columns) < sigma - 1 else BOX_W_LAST
            box_columns.append((x + 0.1 + width / 2, width))
            x += width + 0.16
    r_box_x = x + 0.1 + R_BOX_W / 2
    xb1 = r_box_x + R_BOX_W / 2 + 0.2
    b.wires(0.0, xb1)
    for n_col, (xb, width) in enumerate(box_columns):
        label = "$C_M$" if n_col < len(box_columns) - 1 else f"$C_{{M^{{{1 - sigma}}}}}$"
        for k in range(r):
            b.box(xb, k * c, k * c + c - 1, width, label)
    b.box(r_box_x, r * c, s + t - 1, R_BOX_W, "$C_{T(R)}$")
    for tau, (x_from, x_to) in enumerate(stage_spans):
        b.emit(f"\\draw[decorate,decoration={{brace,amplitude=2.5pt}}] ({x_from:.3f},{TOP + 0.17:.3f}) -- ({x_to:.3f},{TOP + 0.17:.3f})"
               f" node[midway,above=1.5pt,font=\\scriptsize] {{stage ${tau}$}};")
    b.bounding_box(0.0, xb1)
    return b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "figures", help="output folder")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    draw_a().write(out / "addition_overview_a.tex")
    draw_b().write(out / "addition_overview_b.tex")
    print(f"direct: {len(direct)} gates in {len(direct_layers)} layers; "
          f"stages: {[len(g) for k, g in segments if k == 'stage']} gates; rank part: {len(rank_part)} gates; "
          f"depth of (b): {Circuit(s + t, ours).two_qubit_depth()}")
    if not shutil.which("pdflatex"):
        print("pdflatex was not found; compile the two .tex files to obtain the PDF panels")
        return
    for name in ("addition_overview_a", "addition_overview_b"):
        result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                                cwd=out, capture_output=True, text=True)
        if result.returncode:
            sys.exit(f"pdflatex failed on {name}.tex:\n" + result.stdout[-2000:])
        for suffix in (".aux", ".log"):
            (out / (name + suffix)).unlink(missing_ok=True)
    print(f"wrote {out / 'addition_overview_a.pdf'} and {out / 'addition_overview_b.pdf'}")


if __name__ == "__main__":
    main()
