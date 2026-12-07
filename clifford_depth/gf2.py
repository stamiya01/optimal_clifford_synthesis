import numpy as np


def zeros(rows, cols):
    return np.zeros((rows, cols), dtype=np.uint8)


def identity(n):
    return np.eye(n, dtype=np.uint8)


def matmul(a, b):
    product = a.astype(np.float64) @ b.astype(np.float64)
    return (product.astype(np.int64) % 2).astype(np.uint8)


def inverse(a):
    n = a.shape[0]
    work = np.concatenate([a, identity(n)], axis=1)
    for col in range(n):
        candidates = np.nonzero(work[col:, col])[0]
        if len(candidates) == 0:
            raise ValueError("the matrix is singular")
        pivot = col + candidates[0]
        if pivot != col:
            work[[col, pivot]] = work[[pivot, col]]
        rows_to_clear = np.nonzero(work[:, col])[0]
        rows_to_clear = rows_to_clear[rows_to_clear != col]
        work[rows_to_clear] ^= work[col]
    return work[:, n:].copy()


def rank_one_terms(matrix):
    rest = matrix.copy()
    terms = []
    while rest.any():
        i, j = np.argwhere(rest)[0]
        column = rest[:, j].copy()
        row = rest[i, :].copy()
        terms.append((column, row))
        rest ^= np.outer(column, row)
    return terms


def is_lower_unitriangular(a):
    return bool(np.all(np.diag(a) == 1) and not np.triu(a, 1).any())


def random_matrix(rows, cols, rng):
    return rng.integers(0, 2, size=(rows, cols), dtype=np.uint8)


def pack_rows(matrix):
    packed = np.packbits(matrix, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def unpack_rows(rows, width):
    num_bytes = (width + 7) // 8
    data = b"".join(row.to_bytes(num_bytes, "little") for row in rows)
    packed = np.frombuffer(data, dtype=np.uint8).reshape(len(rows), num_bytes)
    return np.unpackbits(packed, axis=1, bitorder="little")[:, :width].copy()


class PackedMatrix:
    def __init__(self, matrix):
        self.shape = matrix.shape
        self.data = np.packbits(matrix, axis=1, bitorder="little")

    def to_matrix(self):
        return np.unpackbits(self.data, axis=1, bitorder="little")[:, :self.shape[1]].copy()

    def row(self, i):
        return np.unpackbits(self.data[i], bitorder="little")[:self.shape[1]]

    def column(self, j):
        return (self.data[:, j // 8] >> (j % 8)) & 1

    def _packed_indicator(self, columns):
        indicator = np.zeros(self.shape[1], dtype=np.uint8)
        indicator[columns] = 1
        return np.packbits(indicator, bitorder="little")

    def add_row_to_rows(self, source, targets):
        self.data[targets] ^= self.data[source]

    def add_rows_to_row(self, sources, target):
        self.data[target] ^= np.bitwise_xor.reduce(self.data[sources], axis=0)

    def add_column_to_columns(self, source, targets):
        rows = np.nonzero(self.column(source))[0]
        self.data[rows] ^= self._packed_indicator(targets)

    def add_columns_to_column(self, sources, target):
        selected = self.data & self._packed_indicator(sources)
        parity = np.bitwise_count(selected).sum(axis=1) & 1
        self.data[:, target // 8] ^= (parity << (target % 8)).astype(np.uint8)
