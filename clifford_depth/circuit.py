import numpy as np

ONE_QUBIT_GATES = ("H", "S", "X", "Y", "Z")
TWO_QUBIT_GATES = ("CX", "CZ")


class Circuit:
    def __init__(self, num_qubits, gates=()):
        self.num_qubits = num_qubits
        self.gates = []
        for gate in gates:
            self.add(*gate)

    def add(self, name, *qubits):
        if name in ONE_QUBIT_GATES:
            expected = 1
        elif name in TWO_QUBIT_GATES:
            expected = 2
        else:
            raise ValueError(f"unknown gate {name}")
        if len(qubits) != expected or len(set(qubits)) != expected:
            raise ValueError(f"gate {name} cannot act on qubits {qubits}")
        if not all(0 <= q < self.num_qubits for q in qubits):
            raise ValueError(f"qubit out of range in {name}{qubits}")
        self.gates.append((name, *(int(q) for q in qubits)))

    def extend(self, gates):
        for gate in (gates.gates if isinstance(gates, Circuit) else gates):
            self.add(*gate)

    def two_qubit_layers(self):
        next_free = [0] * self.num_qubits
        layers = []
        for gate in self.gates:
            if gate[0] in TWO_QUBIT_GATES:
                _, a, b = gate
                layer = max(next_free[a], next_free[b])
                if layer == len(layers):
                    layers.append([])
                layers[layer].append(gate)
                next_free[a] = layer + 1
                next_free[b] = layer + 1
        return layers

    def two_qubit_depth(self):
        next_free = [0] * self.num_qubits
        for gate in self.gates:
            if gate[0] in TWO_QUBIT_GATES:
                _, a, b = gate
                layer = max(next_free[a], next_free[b])
                next_free[a] = layer + 1
                next_free[b] = layer + 1
        return max(next_free, default=0)

    def linear_map(self):
        rows = np.eye(self.num_qubits, dtype=np.uint8)
        for gate in self.gates:
            if gate[0] != "CX":
                raise ValueError("linear_map needs a circuit of CX gates only")
            _, control, target = gate
            rows[target] ^= rows[control]
        return rows


def permutation_gates(destination):
    n = len(destination)
    assert sorted(destination) == list(range(n))
    first_round, second_round = [], []
    visited = set()
    for start in range(n):
        if start in visited:
            continue
        cycle = []
        wire = start
        while wire not in visited:
            visited.add(wire)
            cycle.append(wire)
            wire = destination[wire]
        size = len(cycle)
        for i in range(size):
            j = (-i) % size
            if i < j:
                first_round.append((cycle[i], cycle[j]))
            j = (1 - i) % size
            if i < j:
                second_round.append((cycle[i], cycle[j]))
    gates = []
    for swaps in (first_round, second_round):
        for step in range(3):
            for a, b in swaps:
                if step == 1:
                    gates.append(("CX", b, a))
                else:
                    gates.append(("CX", a, b))
    return gates
