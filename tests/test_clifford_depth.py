import copy
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clifford_depth import METHODS, Circuit, Tableau, random_clifford, synthesize
from clifford_depth import gf2, heuristic, maslov_zindorf
from clifford_depth import register_addition as ra
from clifford_depth.sampling import tableau_digest


def test_every_method_implements_the_target():
    for n in list(range(1, 9)) + [17, 40]:
        target = random_clifford(n, seed=1000 + n)
        for method in METHODS:
            circuit = synthesize(target, method=method)
            assert Tableau.from_circuit(circuit) == target, (n, method)
        assert Tableau.from_circuit(maslov_zindorf.synthesize(target)) == target, n


def test_conjugation_table_of_the_gates():
    table = [
        (("H", 0), ["+Z", "+X"]),
        (("S", 0), ["+Y", "+Z"]),
        (("X", 0), ["+X", "-Z"]),
        (("Y", 0), ["-X", "-Z"]),
        (("Z", 0), ["-X", "+Z"]),
        (("CX", 0, 1), ["+XX", "+IX", "+ZI", "+ZZ"]),
        (("CZ", 0, 1), ["+XZ", "+ZX", "+ZI", "+IZ"]),
    ]
    for gate, images in table:
        n = len(gate) - 1
        tableau = Tableau.from_circuit(Circuit(n, [gate]))
        rows = ["+-"[tableau.sign[g]] + "".join("IXZY"[tableau.x[g, q] + 2 * tableau.z[g, q]] for q in range(n))
                for g in range(2 * n)]
        assert rows == images, gate


def test_direct_and_guaranteed_register_additions():
    rng = np.random.default_rng(7)
    for m in (4, 9, 16, 33, 64, 300):
        for s, t in ((m, m), (m + 1, m)):
            K = gf2.random_matrix(t, s, rng)
            sources, targets = list(range(s)), list(range(s, s + t))
            direct = Circuit(s + t, ra.direct_gates(K, sources, targets))
            assert np.array_equal(direct.linear_map(), ra.addition_matrix(K))
            assert direct.two_qubit_depth() == ra.direct_depth(K) <= max(s, t)
            gates, bound = ra.guaranteed_addition(K, rng, sources, targets)
            assert np.array_equal(Circuit(s + t, gates).linear_map(), ra.addition_matrix(K))
            assert Circuit(s + t, gates).two_qubit_depth() <= bound


def test_staged_addition():
    rng = np.random.default_rng(11)
    for s, t in ((7, 6), (16, 16), (33, 32), (64, 64)):
        sources, targets = list(range(s)), list(range(s, s + t))
        equal_rows = np.tile(gf2.random_matrix(1, s, rng), (t, 1))
        for K in (gf2.random_matrix(t, s, rng), equal_rows):
            for c in (1, 2, 3):
                lam = ra.smallest_guaranteed_lambda(s, t, c)
                circuit = Circuit(s + t, ra.staged_addition(K, c, lam, rng, sources, targets))
                assert np.array_equal(circuit.linear_map(), ra.addition_matrix(K))
                assert circuit.two_qubit_depth() <= ra.finite_size_bound(s, t, c, lam)
    K = np.ones((142, 142), dtype=np.uint8)
    cover, bound = ra.BasisCover(1), ra.register_addition_bound(142, 142)
    assert bound.c == 1 and not ra.satisfies_degree_bounds(K, cover, bound.lam)
    gates, _ = ra.guaranteed_addition(K, rng, list(range(142)), list(range(142, 284)))
    assert Circuit(284, gates).two_qubit_depth() < 142


def test_asymptotic_addition():
    assert ra.asymptotic_parameters(65535) is None
    assert ra.asymptotic_parameters(65536) == (1, 34816)
    rng = np.random.default_rng(5)
    K = gf2.random_matrix(40, 41, rng)
    gates = ra.asymptotic_addition(K, rng, list(range(41)), list(range(41, 81)))
    assert gates == ra.direct_gates(K, list(range(41)), list(range(41, 81)))


def _check_gates_between_two_halves(Lambda, K, c, release):
    t, s = Lambda.shape
    sources, targets = list(range(s)), list(range(s, s + t))
    layers, _, served = heuristic.layers_between(Lambda, K, sources, targets, c, release)
    for layer, gates_of_layer in layers.items():
        wires = [w for _, a, b in gates_of_layer for w in (a, b)]
        assert len(wires) == len(set(wires))
        assert all(release[w] <= layer for w in wires)
    gates = [gate for layer in sorted(layers) for gate in layers[layer]]
    Psi = heuristic.additional_phase(served, s, t)
    for value in range(2 ** (s + t)):
        bits = [(value >> i) & 1 for i in range(s + t)]
        u_1, u_2 = np.array(bits[:s]), np.array(bits[s:])
        sign = 0
        for name, a, b in gates:
            if name == "CX":
                bits[b] ^= bits[a]
            else:
                sign ^= bits[a] & bits[b]
        assert bits[:s] == list(u_1)
        assert bits[s:] == list((u_2 + K @ u_1) % 2)
        assert sign == (u_2 @ Lambda @ u_1 + u_1 @ Psi @ u_1) % 2


def test_layers_between():
    rng = np.random.default_rng(3)
    for s, t, c in ((3, 3, 1), (5, 4, 2), (6, 6, 3)):
        Lambda, K = gf2.random_matrix(t, s, rng), gf2.random_matrix(t, s, rng)
        _check_gates_between_two_halves(Lambda, K, c, [0] * (s + t))
    rng = np.random.default_rng(13)
    for s, t, c in ((4, 3, 4), (5, 5, 2), (6, 5, 3), (6, 6, 6)):
        one_row = np.tile(gf2.random_matrix(1, s, rng), (t, 1))
        ones, zeros = np.ones((t, s), dtype=np.uint8), np.zeros((t, s), dtype=np.uint8)
        for Lambda, K in ((one_row, ones), (ones, zeros), (zeros, one_row),
                          (gf2.random_matrix(t, s, rng), gf2.random_matrix(t, s, rng))):
            release = [int(r) for r in rng.integers(0, 4, size=s + t)]
            _check_gates_between_two_halves(Lambda, K, c, release)


def _random_block(rng):
    width = int(rng.integers(1, 6))
    request_rows = [int(row) for row in rng.integers(0, 2 ** width, size=int(rng.integers(1, 9)))]
    block = heuristic.Block(0, width, request_rows)
    for _ in range(int(rng.integers(0, 8))):
        if width >= 2:
            control, target = rng.choice(width, size=2, replace=False)
            block.apply_cx(int(control), int(target))
    return block


def _requested_sets_with(block, wires):
    return [row for row in block.requests
            if all(heuristic.contains(block.expansion[row], wire) for wire in wires)]


def test_prepare_places_allowed_gates():
    rng = np.random.default_rng(17)
    for _ in range(500):
        block = _random_block(rng)
        free = [bool(f) for f in rng.integers(0, 2, size=block.width)]
        free_before = list(free)
        replay = copy.deepcopy(block)
        gates = heuristic.prepare(block, free, list(range(block.width)))
        used = [wire for _, control, target in gates for wire in (control, target)]
        assert len(used) == len(set(used))
        assert all(free_before[wire] and not free[wire] for wire in used)
        assert block.requests == replay.requests
        larger_sets = 0
        for name, control, target in gates:
            assert name == "CX"
            assert not replay.is_requested(replay.rows[target])
            assert _requested_sets_with(replay, [control, target])
            replay.apply_cx(control, target)
            if not replay.is_requested(replay.rows[target]):
                larger_sets += 1
        assert larger_sets <= 1
        assert replay.rows == block.rows


def test_stored_inputs_and_depths_are_reproduced():
    stored = {}
    with open(ROOT / "data" / "depths.csv") as file:
        for row in csv.DictReader(file):
            stored[row["method"], int(row["n"]), int(row["input"])] = int(row["depth"])
    with open(ROOT / "data" / "inputs.csv") as file:
        for row in csv.DictReader(file):
            n, index = int(row["n"]), int(row["input"])
            if n > 128 or index not in (0, 20):
                continue
            target = random_clifford(n, int(row["seed"]))
            assert tableau_digest(target) == row["target_sha256"]
            for method in ("heuristic", "guaranteed"):
                assert synthesize(target, method=method).two_qubit_depth() == stored[method, n, index]
            assert maslov_zindorf.synthesize(target).two_qubit_depth() == stored["maslov-zindorf", n, index]
