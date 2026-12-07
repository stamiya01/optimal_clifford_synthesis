import numpy as np

from . import gf2, heuristic
from . import register_addition as ra
from .canonical_form import canonical_form
from .circuit import Circuit, permutation_gates
from .tableau import Tableau, check_circuit, fix_signs

METHODS = ("heuristic", "guaranteed")


def synthesize(target, method="heuristic", seed=0):
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {', '.join(METHODS)}")
    if not isinstance(target, Tableau):
        raise TypeError("target must be a Tableau")
    if not target.is_valid():
        raise ValueError("target is not the tableau of a Clifford operator")
    n = target.num_qubits
    form = canonical_form(target)
    if method == "heuristic":
        circuit = _heuristic(form, n)
    else:
        circuit = _by_register_additions(form, n, np.random.default_rng(seed))
    circuit = fix_signs(circuit, target)
    check_circuit(circuit, target)
    return circuit


def _middle_gates(form):
    return permutation_gates(form.destination) + [("H", i) for i, h in enumerate(form.hadamards) if h]


def _heuristic(form, n):
    wires = list(range(n))
    timeline = heuristic.BackwardTimeline(n)
    heuristic.add_factor(timeline, form.symmetric_1, form.lower_1, wires)
    for gate in reversed(_middle_gates(form)):
        if gate[0] == "CX":
            timeline.cx(gate[1], gate[2])
        else:
            timeline.single(gate[0], gate[1])
    heuristic.add_factor(timeline, form.symmetric_2, form.lower_2, wires)
    return Circuit(n, timeline.gates_in_circuit_order())


def cz_operator_gates(G, wires, addition):
    size = len(wires)
    if size <= 1:
        return []
    s = (size + 1) // 2
    gates = cz_operator_gates(G[:s, :s], wires[:s], addition)
    gates += cz_operator_gates(G[s:, s:], wires[s:], addition)
    between = G[s:, :s]
    if between.any():
        hadamards = [("H", wire) for wire in wires[s:]]
        gates += hadamards + addition(between, wires[:s], wires[s:]) + hadamards
    return gates


def triangular_gates(L, wires, addition):
    size = len(wires)
    if size <= 1:
        return []
    s = (size + 1) // 2
    gates = triangular_gates(L[:s, :s], wires[:s], addition)
    gates += triangular_gates(L[s:, s:], wires[s:], addition)
    K = gf2.matmul(L[s:, :s], gf2.inverse(L[:s, :s]))
    if K.any():
        gates += addition(K, wires[:s], wires[s:])
    return gates


def _by_register_additions(form, n, rng):
    def addition(K, sources, targets):
        gates, _ = ra.guaranteed_addition(K, rng, sources, targets)
        return gates
    wires = list(range(n))

    def factor(G, L):
        return ([("S", i) for i in range(n) if G[i, i]]
                + cz_operator_gates(G, wires, addition)
                + triangular_gates(L, wires, addition))

    circuit = Circuit(n)
    circuit.extend(factor(form.symmetric_2, form.lower_2))
    circuit.extend(_middle_gates(form))
    circuit.extend(factor(form.symmetric_1, form.lower_1))
    return circuit
