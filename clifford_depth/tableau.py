import numpy as np

from . import gf2
from .circuit import Circuit


class Tableau:
    def __init__(self, x, z, sign):
        self.x = np.array(x, dtype=np.uint8)
        self.z = np.array(z, dtype=np.uint8)
        self.sign = np.array(sign, dtype=np.uint8)
        self.num_qubits = self.x.shape[1] if self.x.ndim == 2 else -1
        n = self.num_qubits
        if self.x.shape != (2 * n, n) or self.z.shape != (2 * n, n) or self.sign.shape != (2 * n,):
            raise ValueError("x and z must have shape (2n, n) and sign shape (2n,)")

    @classmethod
    def from_circuit(cls, circuit):
        n = circuit.num_qubits
        x_columns, z_columns, signs = _simulate(circuit)
        x = gf2.unpack_rows(x_columns, 2 * n).T
        z = gf2.unpack_rows(z_columns, 2 * n).T
        sign = gf2.unpack_rows([signs], 2 * n)[0]
        return cls(x, z, sign)

    def same_paulis_up_to_sign(self, other):
        return np.array_equal(self.x, other.x) and np.array_equal(self.z, other.z)

    def __eq__(self, other):
        return self.same_paulis_up_to_sign(other) and np.array_equal(self.sign, other.sign)

    def symplectic_matrix(self):
        return np.concatenate([self.x, self.z], axis=1).T.copy()

    def is_valid(self):
        n = self.num_qubits
        commutators = gf2.matmul(self.x, self.z.T) ^ gf2.matmul(self.z, self.x.T)
        expected = np.zeros((2 * n, 2 * n), dtype=np.uint8)
        expected[np.arange(n), n + np.arange(n)] = 1
        expected[n + np.arange(n), np.arange(n)] = 1
        return np.array_equal(commutators, expected)


def _simulate(circuit):
    n = circuit.num_qubits
    x = [1 << q for q in range(n)]
    z = [1 << (n + q) for q in range(n)]
    sign = 0
    for gate in circuit.gates:
        name, a = gate[0], gate[1]
        if name == "CX":
            b = gate[2]
            sign ^= x[a] & z[b] & ~(x[b] ^ z[a])
            x[b] ^= x[a]
            z[a] ^= z[b]
        elif name == "CZ":
            b = gate[2]
            sign ^= x[a] & x[b] & (z[a] ^ z[b])
            z[a] ^= x[b]
            z[b] ^= x[a]
        elif name == "H":
            sign ^= x[a] & z[a]
            x[a], z[a] = z[a], x[a]
        elif name == "S":
            sign ^= x[a] & z[a]
            z[a] ^= x[a]
        elif name == "X":
            sign ^= z[a]
        elif name == "Z":
            sign ^= x[a]
        elif name == "Y":
            sign ^= x[a] ^ z[a]
        else:
            raise ValueError(f"unknown gate {name}")
    return x, z, sign


def fix_signs(circuit, target):
    n = circuit.num_qubits
    reached = Tableau.from_circuit(circuit)
    if not reached.same_paulis_up_to_sign(target):
        raise AssertionError("the circuit implements a different Clifford operator")
    wrong = reached.sign ^ target.sign
    fixed = Circuit(n)
    for g in range(n):
        if wrong[g] and wrong[n + g]:
            fixed.add("Y", g)
        elif wrong[g]:
            fixed.add("Z", g)
        elif wrong[n + g]:
            fixed.add("X", g)
    fixed.extend(circuit)
    return fixed


def check_circuit(circuit, target):
    if not Tableau.from_circuit(circuit) == target:
        raise AssertionError("the circuit does not have the target tableau")
