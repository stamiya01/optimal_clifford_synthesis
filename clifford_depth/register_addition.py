import math
from typing import NamedTuple, Optional

import numpy as np

from . import gf2
from .circuit import Circuit
from .edge_coloring import bipartite_edge_coloring


def ceil_log2(x):
    return (x - 1).bit_length()


def num_stages(c):
    return -(-((1 << c) - 1) // c)


def addition_matrix(K):
    t, s = K.shape
    return np.block([[gf2.identity(s), gf2.zeros(s, t)], [K, gf2.identity(t)]])


def direct_gates(K, sources, targets):
    t, s = K.shape
    edges = [(int(i), int(j)) for j, i in np.argwhere(K)]
    gates = []
    for layer in bipartite_edge_coloring(edges, s, t):
        gates += [("CX", sources[i], targets[j]) for i, j in layer]
    return gates


def direct_depth(K):
    return int(max(K.sum(axis=0).max(initial=0), K.sum(axis=1).max(initial=0)))


def powers_of_x(f, c):
    powers = [1]
    for _ in range((1 << c) - 1):
        nxt = powers[-1] << 1
        if nxt >> c & 1:
            nxt ^= f
        powers.append(nxt)
    return powers


def primitive_polynomial(c):
    q = 1 << c
    for f in range(q, 2 * q):
        powers = powers_of_x(f, c)
        if powers[q - 1] == 1 and len(set(powers[:q - 1])) == q - 1 and 0 not in powers:
            return f
    raise AssertionError("no primitive polynomial found")


class BasisCover:
    def __init__(self, c):
        self.c = c
        self.q = 1 << c
        self.num_stages = num_stages(c)
        f = primitive_polynomial(c)
        powers = powers_of_x(f, c)
        self.M = gf2.unpack_rows([powers[c + a] for a in range(c)], c)
        self.stage = {}
        self.position = {}
        for exponent in range(self.q - 1):
            z = powers[exponent]
            self.stage[z] = exponent // c
            self.position[z] = exponent % c
        self.change_gates = cnot_gates_for_matrix(self.M)
        self.restore_gates = cnot_gates_for_matrix(gf2.inverse(self.basis(self.num_stages - 1)))

    def basis(self, tau):
        power = gf2.identity(self.c)
        for _ in range(tau):
            power = gf2.matmul(self.M, power)
        return power


def cnot_gates_for_matrix(A):
    work = A.copy()
    width = len(work)
    additions = []
    for col in range(width):
        if not work[col, col]:
            pivot = col + 1 + int(np.nonzero(work[col + 1:, col])[0][0])
            work[col] ^= work[pivot]
            additions.append((pivot, col))
        for row in np.nonzero(work[:, col])[0]:
            if row != col:
                work[row] ^= work[col]
                additions.append((col, int(row)))
    return additions[::-1]


def sub_rows(B, c):
    t, width = B.shape
    r = width // c
    weights = 1 << np.arange(c, dtype=np.int64)
    return B.reshape(t, r, c).astype(np.int64) @ weights


def shift_matrix(row_shifts, block_shifts, c):
    packed = np.bitwise_xor.outer(np.array(row_shifts, dtype=np.int64),
                                  np.array(block_shifts, dtype=np.int64))
    t, r = packed.shape
    bits = (packed[:, :, None] >> np.arange(c)) & 1
    return bits.reshape(t, r * c).astype(np.uint8)


def degree_counts(B, cover):
    c = cover.c
    b = sub_rows(B, c)
    t, r = b.shape
    count_1 = np.zeros((r, cover.q), dtype=np.int64)
    for k in range(r):
        count_1[k] = np.bincount(b[:, k], minlength=cover.q)
    count_1[:, 0] = 0
    stage_of = np.full(cover.q, -1, dtype=np.int64)
    for z, tau in cover.stage.items():
        stage_of[z] = tau
    count_2 = np.zeros((t, cover.num_stages), dtype=np.int64)
    stages = stage_of[b]
    for tau in range(cover.num_stages):
        count_2[:, tau] = (stages == tau).sum(axis=1)
    return count_1, count_2


def satisfies_degree_bounds(B, cover, lam):
    count_1, count_2 = degree_counts(B, cover)
    return max(int(count_1.max(initial=0)), int(count_2.max(initial=0))) <= lam


def stage_gates(B, cover, sources, targets):
    c = cover.c
    b = sub_rows(B, c)
    t, r = b.shape
    edges_of_stage = [[] for _ in range(cover.num_stages)]
    for j in range(t):
        for k in range(r):
            z = int(b[j, k])
            if z:
                source = k * c + cover.position[z]
                edges_of_stage[cover.stage[z]].append((source, j))

    gates = []
    for tau in range(cover.num_stages):
        if tau > 0:
            for k in range(r):
                gates += [("CX", sources[k * c + a], sources[k * c + b]) for a, b in cover.change_gates]
        for layer in bipartite_edge_coloring(edges_of_stage[tau], r * c, t):
            gates += [("CX", sources[i], targets[j]) for i, j in layer]
    for k in range(r):
        gates += [("CX", sources[k * c + a], sources[k * c + b]) for a, b in cover.restore_gates]
    return gates


def _parity_tree(wires):
    gates = []
    active = list(wires)
    while len(active) > 1:
        survivors = []
        for a, b in zip(active[0::2], active[1::2]):
            gates.append(("CX", a, b))
            survivors.append(b)
        if len(active) % 2:
            survivors.append(active[-1])
        active = survivors
    return gates


def rank_one_gates(column, row, sources, targets):
    I = [sources[i] for i in np.nonzero(row)[0]]
    J = [targets[j] for j in np.nonzero(column)[0]]
    fan_in = _parity_tree(I)
    spread = [("CX", b, a) for _, a, b in reversed(_parity_tree(J))]
    unspread = spread[::-1]
    return _interleave(fan_in, unspread) + [("CX", I[-1], J[-1])] + _interleave(fan_in[::-1], spread)


def _interleave(first, second):
    merged = []
    for i in range(max(len(first), len(second))):
        merged += first[i:i + 1] + second[i:i + 1]
    return merged


def low_rank_gates(R, sources, targets):
    gates = []
    for column, row in gf2.rank_one_terms(R):
        gates += rank_one_gates(column, row, sources, targets)
    return gates


def finite_size_bound(s, t, c, lam):
    m = max(s, t)
    r = s // c
    sigma = num_stages(c)
    return sigma * lam + sigma * c * c + (c + 1 + s - r * c) * (2 * ceil_log2(m) + 1)


def addition_with_shift(K, cover, row_shifts, block_shifts, sources, targets):
    t, s = K.shape
    c = cover.c
    r = s // c
    E = shift_matrix(row_shifts, block_shifts, c)
    B = K[:, :r * c] ^ E
    R = np.concatenate([E, K[:, r * c:]], axis=1)
    return stage_gates(B, cover, sources, targets) + low_rank_gates(R, sources, targets)


def staged_addition(K, c, lam, rng, sources, targets, try_zero_shift=True):
    t, s = K.shape
    cover = BasisCover(c)
    r = s // c
    trial = 0
    while True:
        if trial == 0 and try_zero_shift:
            row_shifts, block_shifts = [0] * t, [0] * r
        else:
            row_shifts = [int(v) for v in rng.integers(0, cover.q, size=t)]
            block_shifts = [int(v) for v in rng.integers(0, cover.q, size=r)]
        B = K[:, :r * c] ^ shift_matrix(row_shifts, block_shifts, c)
        if satisfies_degree_bounds(B, cover, lam):
            return addition_with_shift(K, cover, row_shifts, block_shifts, sources, targets)
        trial += 1


def asymptotic_parameters(m):
    ell = ceil_log2(m)
    if m == 1 or 16 * ell ** 3 > m:
        return None
    c = 1
    while 8 * 2 ** (c + 1) * ell ** 3 <= m:
        c += 1
    q = 1 << c
    lam = -(-(ell + 1) * m // (ell * q))
    return c, lam


def asymptotic_addition(K, rng, sources, targets):
    t, s = K.shape
    if abs(s - t) > 1:
        raise ValueError("asymptotic_addition needs |s - t| <= 1")
    parameters = asymptotic_parameters(max(s, t))
    if parameters is None:
        return direct_gates(K, sources, targets)
    c, lam = parameters
    return staged_addition(K, c, lam, rng, sources, targets, try_zero_shift=False)


def smallest_guaranteed_lambda(s, t, c):
    q = 2 ** c
    r = s // c
    events = r * (q - 1) + t * num_stages(c)
    smallest_mu = max(t, r * c) / q

    def admissible(lam):
        mu = max(smallest_mu, lam / 2)
        eps = lam / mu - 1
        return eps > 0 and events * math.exp(-eps * eps * mu / 3) < 1

    low = math.floor(smallest_mu)
    high = low + 1
    while not admissible(high):
        high *= 2
    while high - low > 1:
        middle = (low + high) // 2
        if admissible(middle):
            high = middle
        else:
            low = middle
    return high


class AdditionBound(NamedTuple):
    depth: int
    c: Optional[int] = None
    lam: Optional[int] = None


def finite_size_minimum(s, t):
    m = max(s, t)
    best = None
    for c in range(1, s + 1):
        if 2 ** c > 4 * m or (best is not None and num_stages(c) * c * c >= best.depth):
            break
        lam = smallest_guaranteed_lambda(s, t, c)
        depth = finite_size_bound(s, t, c, lam)
        if best is None or depth < best.depth:
            best = AdditionBound(depth, c, lam)
    return best


def register_addition_bound(s, t):
    m = max(s, t)
    finite = finite_size_minimum(s, t)
    return finite if finite.depth < m else AdditionBound(m)


def guaranteed_addition(K, rng, sources, targets):
    t, s = K.shape
    bound = register_addition_bound(s, t)
    if bound.c is not None and K.any():
        gates = staged_addition(K, bound.c, bound.lam, rng, sources, targets)
        num_wires = max(sources + targets) + 1
        if Circuit(num_wires, gates).two_qubit_depth() < direct_depth(K):
            return gates, bound.depth
    return direct_gates(K, sources, targets), bound.depth
