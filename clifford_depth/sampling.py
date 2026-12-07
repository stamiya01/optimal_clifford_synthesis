import hashlib
import random

from . import gf2
from .circuit import Circuit, permutation_gates
from .tableau import Tableau


def _quantum_mallows(n, rng):
    remaining = list(range(n))
    h, order = [], []
    for m in range(n, 0, -1):
        b = rng.randrange(1, 1 << (2 * m)).bit_length() - 1
        h.append(int(b >= m))
        k = 2 * m - b if b >= m else b + 1
        order.append(remaining.pop(k - 1))
    destination = [0] * n
    for output, source in enumerate(order):
        destination[source] = output
    return h, destination


def _random_symmetric(n, rng):
    matrix = gf2.zeros(n, n)
    for i in range(n):
        for j in range(i, n):
            if rng.randrange(2):
                matrix[i, j] = matrix[j, i] = 1
    return matrix


def _random_lower_unitriangular(n, rng):
    rows = [(1 << i) | rng.getrandbits(i) for i in range(n)]
    return gf2.unpack_rows(rows, n)


def factor_gates(symmetric, lower):
    n = len(symmetric)
    gates = [("S", i) for i in range(n) if symmetric[i, i]]
    gates += [("CZ", i, j) for i in range(n) for j in range(i + 1, n) if symmetric[i, j]]
    for control in reversed(range(n)):
        for target in range(control + 1, n):
            if lower[target, control]:
                gates.append(("CX", control, target))
    return gates


def random_clifford_factors(n, seed):
    rng = random.Random(seed)
    h, destination = _quantum_mallows(n, rng)
    factors = [(_random_symmetric(n, rng), _random_lower_unitriangular(n, rng)) for _ in range(2)]
    pauli = [("X", i) for i in range(n) if rng.getrandbits(1)]
    pauli += [("Z", i) for i in range(n) if rng.getrandbits(1)]
    return h, destination, factors, pauli


def random_clifford(n, seed):
    h, destination, factors, pauli = random_clifford_factors(n, seed)
    circuit = Circuit(n)
    circuit.extend(factor_gates(*factors[1]))
    circuit.extend(permutation_gates(destination))
    circuit.extend([("H", i) for i in range(n) if h[i]])
    circuit.extend(factor_gates(*factors[0]))
    circuit.extend(pauli)
    return Tableau.from_circuit(circuit)


def tableau_digest(tableau):
    n = tableau.num_qubits
    size = (2 * n + 7) // 8
    x_columns = gf2.pack_rows(tableau.x.T)
    z_columns = gf2.pack_rows(tableau.z.T)
    sign = gf2.pack_rows(tableau.sign[None, :])
    return hashlib.sha256(b"".join(v.to_bytes(size, "little") for v in x_columns + z_columns + sign)).hexdigest()
