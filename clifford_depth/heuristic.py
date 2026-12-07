import random

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from . import gf2


def unit_row(a):
    return 1 << a


def coefficient(row, a):
    return (row >> a) & 1


def bits_of(row):
    bits = []
    remaining = row
    while remaining != 0:
        lowest = remaining & -remaining
        bits.append(lowest.bit_length() - 1)
        remaining = remaining ^ lowest
    return bits


def contains(wire_set, wire):
    return (wire_set >> wire) & 1 == 1


def size_of(wire_set):
    return wire_set.bit_count()


def wires_of(wire_set):
    return bits_of(wire_set)


def add_factor(timeline, G, L, wires):
    size = len(wires)
    if size == 1:
        if G[0, 0]:
            timeline.single("S", wires[0])
        return
    s = (size + 1) // 2
    first, second = wires[:s], wires[s:]
    G_11, G_21, G_22 = G[:s, :s], G[s:, :s], G[s:, s:]
    L_11, L_21, L_22 = L[:s, :s], L[s:, :s], L[s:, s:]
    inverse_11 = gf2.inverse(L_11)
    Lambda = gf2.matmul(gf2.matmul(gf2.inverse(L_22).T, G_21), inverse_11)
    K = gf2.matmul(L_21, inverse_11)
    Psi = timeline.between(Lambda, K, first, second)
    Omega = gf2.matmul(gf2.matmul(L_11.T, Psi), L_11)
    add_factor(timeline, G_11 ^ Omega ^ Omega.T, L_11, first)
    add_factor(timeline, G_22, L_22, second)


class BackwardTimeline:
    def __init__(self, num_qubits):
        self.release = [0] * num_qubits
        self.gates_by_layer = {}
        self.single_qubit_gates = {}

    def single(self, name, wire):
        self.single_qubit_gates.setdefault(self.release[wire], []).append((name, wire))

    def cx(self, control, target):
        layer = max(self.release[control], self.release[target])
        self.gates_by_layer.setdefault(layer, []).append(("CX", control, target))
        self.release[control] = layer + 1
        self.release[target] = layer + 1

    def between(self, Lambda, K, sources, targets):
        t, s = Lambda.shape
        if not Lambda.any() and not K.any():
            return gf2.zeros(s, s)
        widths = []
        for width in widths_to_try(max(s, t)):
            width = min(width, s)
            if width not in widths:
                widths.append(width)
        widths.sort()

        best = None
        for c in widths:
            layers, new_release, served = layers_between(Lambda, K, sources, targets, c, self.release)
            end = 0
            for free_from in new_release.values():
                end = max(end, free_from)
            if best is None or end < best[0]:
                best = (end, layers, new_release, served)
        _, layers, new_release, served = best

        for layer, gates in layers.items():
            self.gates_by_layer.setdefault(layer, []).extend(gates)
        for wire, free_from in new_release.items():
            self.release[wire] = free_from
        return additional_phase(reversed(served), s, t)

    def gates_in_circuit_order(self):
        result = []
        for layer in range(max(self.release, default=0) + 1):
            result += self.single_qubit_gates.get(layer, [])
            result += self.gates_by_layer.get(layer, [])
        result.reverse()
        return result


_BLOCK_WIDTHS = ((12, (1, 2, 3)), (24, (2, 3, 4)), (48, (3, 4, 5)), (96, (4, 5, 6)),
                 (256, (5, 6, 7)), (768, (6, 7, 8)))
_LARGEST_BLOCK_WIDTHS = (7, 8, 9)


def widths_to_try(m):
    for largest_m, widths in _BLOCK_WIDTHS:
        if m <= largest_m:
            return list(widths)
    return list(_LARGEST_BLOCK_WIDTHS)


def layers_between(Lambda, K, sources, targets, c, release):
    t = len(targets)
    request_rows = gf2.pack_rows(Lambda) + gf2.pack_rows(K)
    request_target = []
    for j in range(t):
        request_target.append(j)
    for j in range(t):
        request_target.append(j)

    blocks = []
    offset = 0
    for width in block_widths(len(sources), c):
        blocks.append(Block(offset, width, request_rows))
        offset += width

    source_release = []
    for w in sources:
        source_release.append(release[w])
    target_release = []
    for w in targets:
        target_release.append(release[w])
    layer = min(min(source_release), min(target_release))
    layers = {}
    last_use = {}
    served = []
    while not every_block_finished(blocks):
        gates = []
        offers = []
        for block in blocks:
            free = free_wires_of_block(block, source_release, layer)
            if block.num_requests > 0:
                gates += prepare(block, free, sources)
                offers += offers_of_block(block, free)
            elif len(block.remaining_restoration()) > 0 and all(free):
                gates += place_restoring_layer(block, sources)
        if offers:
            gates += serve_requests(offers, request_target, sources, targets, target_release, layer, served)
        if gates:
            layers[layer] = gates
            for _, control, target in gates:
                last_use[control] = layer
                last_use[target] = layer
        layer += 1

    new_release = {}
    for wire, used in last_use.items():
        new_release[wire] = used + 1
    return layers, new_release, served


def every_block_finished(blocks):
    for block in blocks:
        if block.num_requests > 0:
            return False
        if len(block.remaining_restoration()) > 0:
            return False
    return True


def free_wires_of_block(block, source_release, layer):
    free = []
    for a in range(block.width):
        free.append(source_release[block.offset + a] <= layer)
    return free


def name_of_request(request, t):
    if request < t:
        return "CZ"
    return "CX"


def block_widths(s, c):
    number_of_blocks = max(1, round(s / c))
    small, number_of_large = divmod(s, number_of_blocks)
    return [small + 1] * number_of_large + [small] * (number_of_blocks - number_of_large)


def _sub_row(row, offset, width):
    return (row >> offset) & ((1 << width) - 1)


class Block:
    def __init__(self, offset, width, request_rows):
        self.offset = offset
        self.width = width
        self.requests = {}
        for request, row in enumerate(request_rows):
            sub_row = _sub_row(row, offset, width)
            if sub_row != 0:
                if sub_row not in self.requests:
                    self.requests[sub_row] = set()
                self.requests[sub_row].add(request)
        self.num_requests = 0
        for requesting in self.requests.values():
            self.num_requests += len(requesting)
        self.rows = [unit_row(a) for a in range(width)]
        self.expansion = list(range(1 << width))
        self.restoration = None

    def is_requested(self, row):
        return row in self.requests

    def multiplicity(self, row):
        return len(self.requests[row])

    def apply_cx(self, control, target):
        self.rows[target] = self.rows[target] ^ self.rows[control]
        target_bit = 1 << target
        control_bit = 1 << control
        expansion = self.expansion
        for g in range(1, len(expansion)):
            if expansion[g] & target_bit:
                expansion[g] ^= control_bit

    def remaining_restoration(self):
        if self.restoration is None:
            self.restoration = list(restoring_layers(self.rows, self.width))
        return self.restoration


def prepare(block, free, sources):
    gates = []
    unrequested_wires = []
    for a in range(block.width):
        if not block.is_requested(block.rows[a]):
            unrequested_wires.append(a)
    only_pairs = False
    for a in unrequested_wires:
        if not free[a]:
            continue
        row = choose_requested_row(block, a, only_pairs)
        if row is None:
            continue
        row_set = block.expansion[row]
        control = first_free_wire(row_set, a, free)
        if control is None:
            continue
        if size_of(row_set) > 2:
            only_pairs = True
        gates.append(("CX", sources[block.offset + control], sources[block.offset + a]))
        block.apply_cx(control, a)
        free[control] = False
        free[a] = False
    return gates


def choose_requested_row(block, wire, only_pairs):
    best_row = None
    best_size = 0
    best_count = 0
    for row in block.requests:
        row_set = block.expansion[row]
        if not contains(row_set, wire):
            continue
        size = size_of(row_set)
        if only_pairs and size > 2:
            continue
        count = block.multiplicity(row)
        if best_row is None or size < best_size or (size == best_size and count > best_count):
            best_row = row
            best_size = size
            best_count = count
    return best_row


def first_free_wire(wire_set, other_than, free):
    for wire in wires_of(wire_set):
        if wire != other_than and free[wire]:
            return wire
    return None


_RESTORE_TRIES = 60
_restore_cache = {}


def place_restoring_layer(block, sources):
    gates = []
    for control, target in block.remaining_restoration().pop(0):
        gates.append(("CX", sources[block.offset + control], sources[block.offset + target]))
    return gates


def restoring_layers(rows, width):
    key = tuple(rows)
    if key not in _restore_cache:
        rng = random.Random(hash(key) & 0xFFFF)
        best = None
        for attempt in range(_RESTORE_TRIES):
            order = list(range(width))
            if attempt > 0:
                rng.shuffle(order)
            layers = _as_layers(_elimination(rows, width, order), width)
            if best is None or len(layers) < len(best):
                best = layers
        _restore_cache[key] = best
    return _restore_cache[key]


def _elimination(rows, width, column_order):
    rows = list(rows)
    gates = []
    finished = []
    for col in column_order:
        if coefficient(rows[col], col) == 0:
            pivot = None
            for i in range(width):
                if i != col and i not in finished and coefficient(rows[i], col) == 1:
                    pivot = i
                    break
            rows[col] = rows[col] ^ rows[pivot]
            gates.append((pivot, col))
        for i in range(width):
            if i != col and coefficient(rows[i], col) == 1:
                rows[i] = rows[i] ^ rows[col]
                gates.append((col, i))
        finished.append(col)
    for a in range(width):
        assert rows[a] == unit_row(a)
    return gates


def _as_layers(gates, width):
    last = [-1] * width
    layers = []
    for control, target in gates:
        layer = max(last[control], last[target]) + 1
        while len(layers) <= layer:
            layers.append([])
        layers[layer].append((control, target))
        last[control] = layer
        last[target] = layer
    return layers


def offers_of_block(block, free):
    result = []
    for wire in range(block.width):
        if not free[wire]:
            continue
        row = block.rows[wire]
        if block.is_requested(row):
            result.append((block, wire, block.requests[row]))
    return result


def serve_requests(offers, request_target, sources, targets, target_release, layer, served):
    def priority(offer):
        block = offer[0]
        return -block.num_requests

    offers.sort(key=priority)
    t = len(targets)
    gates = []
    for index, request in match_requests(offers, request_target, target_release, layer, t):
        block, a, requesting = offers[index]
        row = block.rows[a]
        name = name_of_request(request, t)
        j = request_target[request]
        served.append((j, name, row << block.offset))
        requesting.discard(request)
        block.num_requests -= 1
        if len(requesting) == 0:
            del block.requests[row]
        gates.append((name, sources[block.offset + a], targets[j]))
    return gates


def match_requests(offers, request_target, target_release, layer, t):
    offer_index = []
    target_index = []
    for index, offer in enumerate(offers):
        requesting = offer[2]
        for request in requesting:
            j = request_target[request]
            if target_release[j] <= layer:
                offer_index.append(index)
                target_index.append(j)
    if len(offer_index) == 0:
        return []
    graph = csr_matrix((np.ones(len(offer_index), dtype=np.int8), (offer_index, target_index)),
                       shape=(len(offers), t))
    matched_target = maximum_bipartite_matching(graph, perm_type="column")

    pairs = []
    for index, j in enumerate(matched_target):
        if j < 0:
            continue
        requesting = offers[index][2]
        smallest = None
        for request in requesting:
            if request_target[request] == j and (smallest is None or request < smallest):
                smallest = request
        pairs.append((index, smallest))
    return pairs


def additional_phase(served_in_circuit_order, s, t):
    added = [0] * t
    psi_rows = [0] * s
    for j, name, row in served_in_circuit_order:
        if name == "CX":
            added[j] = added[j] ^ row
        else:
            for a in bits_of(row):
                psi_rows[a] = psi_rows[a] ^ added[j]
    return gf2.unpack_rows(psi_rows, s)
