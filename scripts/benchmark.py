import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clifford_depth import maslov_zindorf, random_clifford, synthesize
from clifford_depth.sampling import tableau_digest

RUN = {
    "heuristic": lambda target: synthesize(target, method="heuristic"),
    "guaranteed": lambda target: synthesize(target, method="guaranteed"),
    "maslov-zindorf": maslov_zindorf.synthesize,
}


def numbers(parser, option, text):
    if text is None:
        return None
    try:
        return {int(v) for v in text.split(",")}
    except ValueError:
        parser.error(f"{option} needs comma-separated integers, not {text!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", default="heuristic,guaranteed,maslov-zindorf",
                        help="comma-separated methods (default: all three)")
    parser.add_argument("--max-n", type=int, default=256, help="largest n (default 256); ignored when --sizes is given")
    parser.add_argument("--sizes", help="comma-separated sizes n (default: all sizes up to --max-n)")
    parser.add_argument("--inputs", help="comma-separated input numbers (default: all)")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "depths_rerun.csv",
                        help="output file (default data/depths_rerun.csv)")
    args = parser.parse_args()
    methods = args.methods.split(",")
    for method in methods:
        if method not in RUN:
            parser.error(f"unknown method {method!r}; choose from {', '.join(RUN)}")
    sizes, indices = numbers(parser, "--sizes", args.sizes), numbers(parser, "--inputs", args.inputs)
    protected = [ROOT / "data" / "inputs.csv", ROOT / "data" / "depths.csv"]
    if args.out.exists() and any(os.path.samefile(args.out, path) for path in protected):
        parser.error(f"--out {args.out} would overwrite stored data")

    stored = {}
    with open(ROOT / "data" / "depths.csv") as file:
        for row in csv.DictReader(file):
            stored[row["method"], int(row["n"]), int(row["input"])] = int(row["depth"])
    with open(ROOT / "data" / "inputs.csv") as file:
        inputs = list(csv.DictReader(file))
    if sizes:
        unmatched = sizes - {int(row["n"]) for row in inputs}
        if unmatched:
            parser.error(f"data/inputs.csv has no input with n in {sorted(unmatched)}")
        inputs = [row for row in inputs if int(row["n"]) in sizes]
    else:
        inputs = [row for row in inputs if int(row["n"]) <= args.max_n]
    if indices is not None:
        unmatched = indices - {int(row["input"]) for row in inputs}
        if unmatched:
            parser.error(f"no selected size has the input numbers {sorted(unmatched)}")
        inputs = [row for row in inputs if int(row["input"]) in indices]
    if not inputs:
        parser.error("no input of data/inputs.csv matches the selection")

    different = not_stored = 0
    with open(args.out, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["method", "n", "input", "depth"])
        for row in inputs:
            n, index = int(row["n"]), int(row["input"])
            target = random_clifford(n, int(row["seed"]))
            if tableau_digest(target) != row["target_sha256"]:
                raise AssertionError(f"input {index} on {n} qubits differs from the stored input")
            for method in methods:
                start = time.perf_counter()
                circuit = RUN[method](target)
                seconds = time.perf_counter() - start
                depth = circuit.two_qubit_depth()
                writer.writerow([method, n, index, depth])
                file.flush()
                if (method, n, index) not in stored:
                    status = "not stored"
                    not_stored += 1
                elif stored[method, n, index] == depth:
                    status = "same as stored"
                else:
                    status = f"DIFFERENT from stored {stored[method, n, index]}"
                    different += 1
                print(f"{method:14s} n = {n:4d}, input {index:2d}: depth {depth:5d}  ({status}, {seconds:.1f} s)",
                      flush=True)
    if different:
        print(f"depths that differ from data/depths.csv: {different}")
    if not_stored:
        print(f"results without a stored depth in data/depths.csv: {not_stored}")
    if not different and not not_stored:
        print("no depth differs from data/depths.csv")
    sys.exit(1 if different or not_stored else 0)


if __name__ == "__main__":
    main()
