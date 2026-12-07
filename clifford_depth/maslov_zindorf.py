from collections import deque
from functools import lru_cache

import numpy as np

from . import gf2
from .circuit import Circuit, permutation_gates
from .tableau import check_circuit, fix_signs


def synthesize(tableau):
    n = tableau.num_qubits
    x_columns = gf2.pack_rows(tableau.x.T)
    z_columns = gf2.pack_rows(tableau.z.T)
    matrix, g, k, hadamard_wires, s_wires_end = _decompose(x_columns, z_columns, n)

    cz_k, s_wires_k = _phase_parts(k)
    cz_g, s_wires_g = _phase_parts(g)
    common = ([("S", i) for i in s_wires_k] + [("H", i) for i in hadamard_wires]
              + _flatten(_best(_cz_candidates(cz_k)).layers)
              + [("H", i) for i in range(n)] + [("S", i) for i in s_wires_g])
    cnot_circuit = _cnot_gates(matrix)

    best_gates, best_cost = None, None
    for candidate in _cz_candidates(cz_g):
        cz_gates = _flatten(candidate.layers)
        body, tail = _terminal_cnots(cz_gates)
        options = [common + cz_gates + cnot_circuit]
        if tail:
            options.append(common + body + _cnot_gates(_absorb(matrix, tail)))
        for gates in options:
            cost = _depth_and_count(gates, n)
            if best_cost is None or cost < best_cost:
                best_gates, best_cost = gates, cost
    circuit = Circuit(n, best_gates + [("S", i) for i in s_wires_end])
    circuit = fix_signs(circuit, tableau)
    check_circuit(circuit, tableau)
    return circuit


def _flatten(layers):
    return [gate for layer in layers for gate in layer]


def _depth_and_count(gates, n):
    next_free = [0] * n
    count = 0
    for gate in gates:
        if len(gate) == 3:
            _, a, b = gate
            next_free[a] = next_free[b] = max(next_free[a], next_free[b]) + 1
            count += 1
    return max(next_free, default=0), count


def _transpose(rows, width=None):
    width = len(rows) if width is None else width
    return gf2.pack_rows(gf2.unpack_rows(rows, width).T)


def _multiply(a, b):
    result = []
    for row in a:
        value = 0
        while row:
            bit = row & -row
            value ^= b[bit.bit_length() - 1]
            row ^= bit
        result.append(value)
    return result


def _inverse(a):
    n = len(a)
    rows = [row | (1 << (n + i)) for i, row in enumerate(a)]
    for j in range(n):
        p = next((i for i in range(j, n) if rows[i] >> j & 1), None)
        if p is None:
            raise ValueError("singular matrix")
        rows[j], rows[p] = rows[p], rows[j]
        for i in range(n):
            if i != j and rows[i] >> j & 1:
                rows[i] ^= rows[j]
    return [row >> n for row in rows]


def _apply(a, x):
    return sum(((row & x).bit_count() & 1) << i for i, row in enumerate(a))


def _pivot_columns(rows, n):
    rows = rows.copy()
    rank = 0
    pivots = []
    for i in range(n):
        bit = 1 << i
        p = next((j for j in range(rank, n) if rows[j] & bit), None)
        if p is None:
            continue
        rows[rank], rows[p] = rows[p], rows[rank]
        for j in range(rank + 1, n):
            if rows[j] & bit:
                rows[j] ^= rows[rank]
        rank += 1
        pivots.append(i)
    return pivots


def _decompose(x_columns, z_columns, n):
    mask = (1 << n) - 1
    a = [column & mask for column in x_columns]
    b = [column >> n for column in x_columns]
    c = [column & mask for column in z_columns]
    d = [column >> n for column in z_columns]
    keep = sum(1 << i for i in _pivot_columns(b, n))
    swap = mask ^ keep
    m = [(y & keep) | (x & swap) for x, y in zip(a, b)]
    a_swapped = [(x & keep) | (y & swap) for x, y in zip(a, b)]
    d_swapped = [(y & keep) | (x & swap) for x, y in zip(c, d)]
    m_inverse = _inverse(m)
    m_transpose = _transpose(m)
    k = _multiply(m_inverse, a_swapped)
    g = _multiply(m_transpose, d_swapped)
    if g != _transpose(g) or k != _transpose(k):
        raise AssertionError("the two matrices of phases must be symmetric")
    diagonal = sum(((row >> i) & 1) << i for i, row in enumerate(g))
    u = _apply(_transpose(m_inverse), diagonal)
    shift = _multiply(m_transpose, [row if (u >> i) & 1 else 0 for i, row in enumerate(m)])
    g = [row ^ other for row, other in zip(g, shift)]
    if any((row >> i) & 1 for i, row in enumerate(g)):
        raise AssertionError("the diagonal of G must vanish")
    if any(row & swap for i, row in enumerate(k) if (swap >> i) & 1):
        raise AssertionError("the S gates of K must commute with the first H gates")
    hadamard_wires = [i for i in range(n) if (swap >> i) & 1]
    s_wires_end = [i for i in range(n) if (u >> i) & 1]
    return m, g, k, hadamard_wires, s_wires_end


def _phase_parts(rows):
    n = len(rows)
    s_wires = [i for i, row in enumerate(rows) if row & (1 << i)]
    adjacency = gf2.unpack_rows(rows, n)
    np.fill_diagonal(adjacency, 0)
    return adjacency.tolist(), s_wires


def _lowest_bit(mask):
    return (mask & -mask).bit_length() - 1


class _Coloring:
    def __init__(self, n, palette):
        self.full = (1 << palette) - 1
        self.used = [0] * n
        self.neighbor = [[-1] * palette for _ in range(n)]
        self.color = [[-1] * n for _ in range(n)]

    def free(self, v):
        return self.full ^ self.used[v]

    def unset(self, u, v):
        c = self.color[u][v]
        if c < 0:
            return
        self.color[u][v] = self.color[v][u] = -1
        self.neighbor[u][c] = self.neighbor[v][c] = -1
        self.used[u] &= ~(1 << c)
        self.used[v] &= ~(1 << c)

    def set(self, u, v, c):
        if self.color[u][v] >= 0 or (self.used[u] | self.used[v]) & (1 << c):
            raise AssertionError("invalid color")
        self.color[u][v] = self.color[v][u] = c
        self.neighbor[u][c] = v
        self.neighbor[v][c] = u
        self.used[u] |= 1 << c
        self.used[v] |= 1 << c

    def invert_path(self, root, c, d):
        if c == d:
            return
        path = []
        u, next_color = root, d
        while True:
            v = self.neighbor[u][next_color]
            if v < 0:
                break
            path.append((u, v, next_color))
            u, next_color = v, c if next_color == d else d
        for u, v, _ in path:
            self.unset(u, v)
        for u, v, old in path:
            self.set(u, v, d if old == c else c)

    def layers(self, edges):
        result = [[] for _ in range(self.full.bit_length())]
        for u, v in edges:
            result[self.color[u][v]].append(("CZ", u, v))
        return [layer for layer in result if layer]


def _edges(adjacency):
    n = len(adjacency)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if adjacency[i][j]]


def _bipartition(adjacency):
    side = [-1] * len(adjacency)
    for root in range(len(adjacency)):
        if side[root] >= 0:
            continue
        side[root] = 0
        queue = [root]
        for u in queue:
            for v, edge in enumerate(adjacency[u]):
                if not edge:
                    continue
                if side[v] < 0:
                    side[v] = 1 - side[u]
                    queue.append(v)
                elif side[v] == side[u]:
                    return None
    return side


def _color_bipartite(adjacency, side):
    edges = _edges(adjacency)
    if not edges:
        return []
    state = _Coloring(len(adjacency), max(map(sum, adjacency)))
    for u, v in edges:
        if side[u] != 0:
            u, v = v, u
        shared = state.free(u) & state.free(v)
        if shared:
            state.set(u, v, _lowest_bit(shared))
            continue
        c, d = _lowest_bit(state.free(u)), _lowest_bit(state.free(v))
        state.invert_path(u, c, d)
        state.set(u, v, d)
    return state.layers(edges)


def _color_misra_gries(adjacency):
    n, edges = len(adjacency), _edges(adjacency)
    if not edges:
        return []
    state = _Coloring(n, max(map(sum, adjacency)) + 1)
    for x, y in edges:
        shared = state.free(x) & state.free(y)
        if shared:
            state.set(x, y, _lowest_bit(shared))
            continue
        fan = [y]
        fan_colors = 0
        while True:
            candidates = state.free(fan[-1]) & state.used[x] & ~fan_colors
            if not candidates:
                break
            color = _lowest_bit(candidates)
            fan.append(state.neighbor[x][color])
            fan_colors |= 1 << color
        c = _lowest_bit(state.free(x))
        d = _lowest_bit(state.free(fan[-1]))
        state.invert_path(x, c, d)
        end = None
        for i, v in enumerate(fan):
            if i:
                spoke_color = state.color[x][v]
                if spoke_color < 0 or state.used[fan[i - 1]] & (1 << spoke_color):
                    break
            if state.free(v) & (1 << d):
                end = i
                break
        if end is None:
            raise AssertionError("no fan prefix found")
        prefix = fan[:end + 1]
        shifted = [state.color[x][v] for v in prefix[1:]] + [d]
        for v in prefix:
            state.unset(x, v)
        for v, color in zip(prefix, shifted):
            state.set(x, v, color)
    return state.layers(edges)


def _round_robin(adjacency):
    n = len(adjacency)
    if n < 2:
        return []
    vertices = list(range(n + n % 2))
    result = []
    for _ in range(len(vertices) - 1):
        layer = []
        for i in range(len(vertices) // 2):
            u, v = vertices[i], vertices[-1 - i]
            if u < n and v < n and adjacency[u][v]:
                layer.append(("CZ", min(u, v), max(u, v)))
        if layer:
            result.append(layer)
        vertices = [vertices[0], vertices[-1], *vertices[1:-1]]
    return result


def _color_graph(adjacency):
    side = _bipartition(adjacency)
    if side is not None:
        return _color_bipartite(adjacency, side)
    options = (_color_misra_gries(adjacency), _round_robin(adjacency))
    return min(options, key=lambda layers: (len(layers), sum(map(len, layers))))


def _color_rectangle(matrix, left, right):
    k, m = matrix.shape
    palette = int(max(matrix.sum(axis=1).max(initial=0), matrix.sum(axis=0).max(initial=0)))
    state = _Coloring(k + m, palette)
    for u, row in enumerate(matrix):
        for j in np.flatnonzero(row).tolist():
            v = k + j
            shared = state.free(u) & state.free(v)
            if shared:
                color = _lowest_bit(shared)
            else:
                c, color = _lowest_bit(state.free(u)), _lowest_bit(state.free(v))
                state.invert_path(u, c, color)
            state.set(u, v, color)
    layers = [[] for _ in range(palette)]
    for u, row in enumerate(matrix):
        for j in np.flatnonzero(row).tolist():
            layers[state.color[u][k + j]].append(("CZ", left[u], right[j]))
    return layers


def _color_cnot_rectangle(matrix, controls, targets):
    rows, cols = np.nonzero(matrix)
    edges = list(zip(rows.tolist(), cols.tolist()))
    num_rows, num_cols = matrix.shape
    degrees = list(matrix.sum(axis=1)) + list(matrix.sum(axis=0))
    num_colors = int(max(degrees, default=0))
    everything = (1 << num_colors) - 1
    free = ([everything] * num_rows, [everything] * num_cols)
    at = ([[-1] * num_colors for _ in range(num_rows)],
          [[-1] * num_colors for _ in range(num_cols)])
    color_of = [-1] * len(edges)
    for e, (u, v) in enumerate(edges):
        common = free[0][u] & free[1][v]
        if common:
            color = _lowest_bit(common)
        else:
            alpha, beta = _lowest_bit(free[0][u]), _lowest_bit(free[1][v])
            path, side, vertex, col = [], 1, v, alpha
            while at[side][vertex][col] >= 0:
                f = at[side][vertex][col]
                path.append(f)
                side = 1 - side
                vertex = edges[f][side]
                col = alpha + beta - col
            for f in path:
                a, b = edges[f]
                at[0][a][color_of[f]] = at[1][b][color_of[f]] = -1
            for f in path:
                color_of[f] = alpha + beta - color_of[f]
                a, b = edges[f]
                at[0][a][color_of[f]] = at[1][b][color_of[f]] = f
            toggle = (1 << alpha) | (1 << beta)
            free[1][v] ^= toggle
            free[side][vertex] ^= toggle
            color = alpha
        color_of[e] = color
        at[0][u][color] = at[1][v][color] = e
        free[0][u] &= ~(1 << color)
        free[1][v] &= ~(1 << color)
    classes = [[] for _ in range(num_colors)]
    for e, c in enumerate(color_of):
        classes[c].append(e)
    return [("CX", controls[edges[e][1]], targets[edges[e][0]]) for layer in classes for e in layer]


def _compact(layers, n):
    next_free = [0] * n
    result = []
    for layer in layers:
        for gate in layer:
            _, u, v = gate
            time = max(next_free[u], next_free[v])
            if time == len(result):
                result.append([])
            result[time].append(gate)
            next_free[u] = next_free[v] = time + 1
    return result


def _parallel(*schedules):
    result = [[] for _ in range(max(map(len, schedules), default=0))]
    for schedule in schedules:
        for i, layer in enumerate(schedule):
            result[i].extend(layer)
    return [layer for layer in result if layer]


def _parity_prefix(groups, rounds):
    groups = [list(group) for group in groups]
    layers = []
    for _ in range(rounds):
        layer, updated = [], []
        for group in groups:
            remaining = []
            for i in range(0, len(group) - 1, 2):
                u, v = group[i:i + 2]
                layer.append(("CX", u, v))
                remaining.append(v)
            if len(group) % 2:
                remaining.append(group[-1])
            updated.append(remaining)
        layers.append(layer)
        groups = updated
    return layers, groups


def _all_pairs(first, second):
    if not first or not second:
        return []
    short, long = sorted((first, second), key=len)
    return [[("CZ", short[i], long[(i + t) % len(long)]) for i in range(len(short))]
            for t in range(len(long))]


def _complete_rectangle(left, right):
    if not left or not right:
        return []
    rounds = max(len(left) - 1, len(right) - 1).bit_length()
    if rounds == 0:
        return [[("CZ", left[0], right[0])]]
    prefix, representatives = _parity_prefix([left, right], rounds - 1)
    return prefix + _all_pairs(*representatives) + list(reversed(prefix))


class _Candidate:
    def __init__(self, layers):
        self.layers = layers
        self.depth = len(layers)
        self.gates = sum(map(len, layers))


def _best(candidates):
    return min(candidates, key=lambda candidate: (candidate.depth, candidate.gates))


def _flip(matrix, threshold_rows, threshold_cols):
    matrix = matrix.copy()
    rows = np.zeros(matrix.shape[0], dtype=bool)
    cols = np.zeros(matrix.shape[1], dtype=bool)
    while True:
        row_flips = 2 * matrix.sum(axis=1) > threshold_rows
        matrix[row_flips] ^= 1
        rows ^= row_flips
        col_flips = 2 * matrix.sum(axis=0) > threshold_cols
        matrix[:, col_flips] ^= 1
        cols ^= col_flips
        if not row_flips.any() and not col_flips.any():
            return matrix, rows, cols


class _Reduced:
    def __init__(self, adjacency, left, right):
        self.left, self.right = list(left), list(right)
        block = np.array([[adjacency[u][v] for v in right] for u in left], dtype=np.uint8)
        residual, rows, cols = _flip(block, len(right), len(left))
        self.flips_left = {v for v, flipped in zip(left, rows) if flipped}
        self.flips_right = {v for v, flipped in zip(right, cols) if flipped}
        self.residual_layers = _color_rectangle(residual, self.left, self.right)

    def corrections(self):
        return ([v for v in self.left if v in self.flips_left], [v for v in self.right if v not in self.flips_right]), \
               ([v for v in self.left if v not in self.flips_left], [v for v in self.right if v in self.flips_right])


def _two_level_correction(top, child_left, child_right):
    cells = {}
    for side, (child, top_flips) in enumerate(((child_left, top.flips_left), (child_right, top.flips_right))):
        for quarter, vertices, child_flips in ((0, child.left, child.flips_left), (1, child.right, child.flips_right)):
            for top_bit in (0, 1):
                for child_bit in (0, 1):
                    cells[(side, top_bit, quarter, child_bit)] = [
                        v for v in vertices if int(v in top_flips) == top_bit and int(v in child_flips) == child_bit]
    keys = list(cells)
    groups = [cells[key] for key in keys]
    rounds = max(((len(group) - 1).bit_length() if group else 0 for group in groups), default=0)
    prefix, representatives = _parity_prefix(groups, rounds)
    representative = dict(zip(keys, representatives))

    def select(side, top_bit=None, quarter=None, child_bit=None):
        return [v for key, wires in representative.items() for v in wires
                if key[0] == side
                and (top_bit is None or key[1] == top_bit)
                and (quarter is None or key[2] == quarter)
                and (child_bit is None or key[3] == child_bit)]

    top_middle = _parallel(_all_pairs(select(0, top_bit=1), select(1, top_bit=0)),
                           _all_pairs(select(0, top_bit=0), select(1, top_bit=1)))
    child_middle = _parallel(*[_all_pairs(select(side, quarter=0, child_bit=bit), select(side, quarter=1, child_bit=1 - bit))
                               for side in (0, 1) for bit in (0, 1)])
    assert len(top_middle) <= 4 and len(child_middle) <= 2
    layers = prefix + top_middle + child_middle + list(reversed(prefix))
    return [layer for layer in layers if layer]


def _cz_candidates(adjacency):
    n = len(adjacency)
    solved = {}
    reduced = {}

    def reduce(left, right):
        if (left, right) not in reduced:
            reduced[left, right] = _Reduced(adjacency, left, right)
        return reduced[left, right]

    def candidates(vertices):
        submatrix = [[adjacency[u][v] for v in vertices] for u in vertices]
        direct = [[(name, vertices[a], vertices[b]) for name, a, b in layer] for layer in _color_graph(submatrix)]
        result = [_Candidate(_compact(direct, n))]
        if len(vertices) >= 4:
            half = (len(vertices) + 1) // 2
            left, right = vertices[:half], vertices[half:]
            top = reduce(left, right)
            halves = _parallel(solve(left).layers, solve(right).layers)
            correction = _parallel(*[_complete_rectangle(s, t) for s, t in top.corrections()])
            result.append(_Candidate(_compact(halves + top.residual_layers + correction, n)))
            split_left, split_right = (len(left) + 1) // 2, (len(right) + 1) // 2
            quarters = (left[:split_left], left[split_left:], right[:split_right], right[split_right:])
            child_left, child_right = reduce(*quarters[:2]), reduce(*quarters[2:])
            recursion = _parallel(*(solve(q).layers for q in quarters))
            residual = top.residual_layers + _parallel(child_left.residual_layers, child_right.residual_layers)
            batch = _two_level_correction(top, child_left, child_right)
            result.append(_Candidate(_compact(recursion + residual + batch, n)))
        return result

    def solve(vertices):
        if vertices not in solved:
            solved[vertices] = _best(candidates(vertices))
        return solved[vertices]

    return candidates(tuple(range(n)))


def _plu(rows):
    n = len(rows)
    u = rows.copy()
    lower = [0] * n
    position = list(range(n))
    for i in range(n):
        bit = 1 << i
        p = next(j for j in range(i, n) if u[j] & bit)
        u[i], u[p] = u[p], u[i]
        lower[i], lower[p] = lower[p], lower[i]
        position[i], position[p] = position[p], position[i]
        lower[i] |= bit
        for j in range(i + 1, n):
            if u[j] & bit:
                u[j] ^= u[i]
                lower[j] |= bit
    return position, lower, u


@lru_cache(maxsize=None)
def _small_upper(rows):
    n = len(rows)
    identity = tuple(1 << i for i in range(n))
    todo = deque([(identity, ())])
    seen = {identity}
    while todo:
        state, gates = todo.popleft()
        if state == rows:
            return gates
        for t in range(n):
            for c in range(t + 1, n):
                successor = list(state)
                successor[t] ^= successor[c]
                successor = tuple(successor)
                if successor not in seen:
                    seen.add(successor)
                    todo.append((successor, gates + ((c, t),)))
    raise ValueError("not upper unitriangular")


def _cross(rows, controls, targets):
    num_targets, num_controls = len(targets), len(controls)
    matrix = gf2.unpack_rows(rows, num_controls)
    direct = _color_cnot_rectangle(matrix, controls, targets)
    flipped, row_flips, col_flips = _flip(matrix, num_controls, num_targets)
    if not row_flips.any() and not col_flips.any():
        return direct
    reduced = _color_cnot_rectangle(flipped, controls, targets)
    target_set = set(targets)
    for value in (False, True):
        ts = [w for w, flipped_row in zip(targets, row_flips) if flipped_row == value]
        cs = [w for w, flipped_col in zip(controls, col_flips) if flipped_col != value]
        for name, a, b in _flatten(_complete_rectangle(ts, cs)):
            if name == "CZ":
                reduced.append(("CX", b, a) if a in target_set else ("CX", a, b))
            elif a in target_set:
                reduced.append(("CX", b, a))
            else:
                reduced.append(("CX", a, b))
    n = max(controls + targets) + 1
    return min((direct, reduced), key=lambda gates: _depth_and_count(gates, n))


def _upper(rows, wires):
    n = len(rows)
    if n <= 3:
        return [("CX", wires[c], wires[t]) for c, t in _small_upper(tuple(rows))]
    s = (n + 1) // 2
    mask = (1 << s) - 1
    top_left = [v & mask for v in rows[:s]]
    top_right = [v >> s for v in rows[:s]]
    bottom_right = [v >> s for v in rows[s:]]
    cross = _cross(_multiply(_inverse(top_left), top_right), wires[s:], wires[:s])
    return cross + _upper(top_left, wires[:s]) + _upper(bottom_right, wires[s:])


def _reverse(rows):
    n = len(rows)
    return [int(format(r, f"0{n}b")[::-1], 2) for r in reversed(rows)]


def _cnot_gates(matrix):
    n = len(matrix)
    position, lower, upper = _plu(matrix)
    wires = list(range(n))
    return _upper(upper, wires) + _upper(_reverse(lower), wires[::-1]) + permutation_gates(position)


def _terminal_cnots(gates):
    blocked = set()
    body, tail = [], []
    for gate in reversed(gates):
        name, a, b = gate
        if name == "CX" and a not in blocked and b not in blocked:
            tail.append(gate)
        else:
            body.append(gate)
            blocked.update((a, b))
    return body[::-1], tail[::-1]


def _absorb(matrix, tail):
    columns = _transpose(matrix)
    for _, control, target in reversed(tail):
        columns[control] ^= columns[target]
    return _transpose(columns)
