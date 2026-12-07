from dataclasses import dataclass

import numpy as np

from . import gf2


@dataclass
class CanonicalForm:
    symmetric_1: np.ndarray
    lower_1: np.ndarray
    hadamards: list
    destination: list
    symmetric_2: np.ndarray
    lower_2: np.ndarray


def _left_cx(m, n, control, targets):
    m.add_row_to_rows(control, targets)
    m.add_rows_to_row(n + targets, n + control)


def _left_cx_into(m, n, controls, target):
    m.add_rows_to_row(controls, target)
    m.add_row_to_rows(n + target, n + controls)


def _left_cz(m, n, k, others):
    m.add_rows_to_row(others, n + k)
    m.add_row_to_rows(k, n + others)


def _left_s(m, n, k):
    m.add_row_to_rows(k, [n + k])


def _right_cx(m, n, control, targets):
    m.add_columns_to_column(targets, control)
    m.add_column_to_columns(n + control, n + targets)


def _right_cz(m, n, j, others):
    m.add_columns_to_column(n + others, j)
    m.add_column_to_columns(n + j, others)


def _right_s(m, n, j):
    m.add_column_to_columns(n + j, [j])


def canonical_form(tableau):
    n = tableau.num_qubits
    m = gf2.PackedMatrix(tableau.symplectic_matrix())
    left = gf2.PackedMatrix(gf2.identity(2 * n))
    right = gf2.PackedMatrix(gf2.identity(2 * n))

    def on_left(operation, *args):
        operation(m, n, *args)
        operation(left, n, *args)

    def on_right(operation, *args):
        operation(m, n, *args)
        operation(right, n, *args)

    free = np.ones(n, dtype=bool)
    qubit_of = [0] * n
    for j in range(n):
        with_x = np.nonzero(free & (m.column(n + j)[:n] == 1))[0]
        if len(with_x) > 0:
            k = int(with_x[0])
            if len(with_x) > 1:
                on_left(_left_cx, k, with_x[1:])
            with_z = np.nonzero(free & (m.column(n + j)[n:] == 1))[0]
            with_z = with_z[with_z != k]
            if len(with_z) > 0:
                on_left(_left_cz, k, with_z)
            if m.column(n + j)[n + k]:
                on_left(_left_s, k)
        else:
            with_z = np.nonzero(free & (m.column(n + j)[n:] == 1))[0]
            k = int(with_z[-1])
            if len(with_z) > 1:
                on_left(_left_cx_into, with_z[:-1], k)
        on_qubit_k = m.row(k) | m.row(n + k)
        later = np.arange(j + 1, n)
        touches_k_z = later[on_qubit_k[n + later] == 1]
        if len(touches_k_z) > 0:
            on_right(_right_cx, j, touches_k_z)
        on_qubit_k = m.row(k) | m.row(n + k)
        touches_k_x = later[on_qubit_k[later] == 1]
        if len(touches_k_x) > 0:
            on_right(_right_cz, j, touches_k_x)
        free[k] = False
        qubit_of[j] = k

    remaining = m.to_matrix()
    hadamards = [0] * n
    for j, k in enumerate(qubit_of):
        block = remaining[np.ix_([k, n + k], [j, n + j])]
        s_left, h, s_right = _SPLIT[tuple(block.ravel())]
        hadamards[k] = h
        if s_left:
            _left_s(left, n, k)
        if s_right:
            _right_s(right, n, j)

    factor_1 = _symplectic_inverse(left.to_matrix(), n)
    factor_2 = _symplectic_inverse(right.to_matrix(), n)
    symmetric_1, lower_1 = _factor_parameters(factor_1, n)
    symmetric_2, lower_2 = _factor_parameters(factor_2, n)
    return CanonicalForm(symmetric_1, lower_1, hadamards, list(qubit_of), symmetric_2, lower_2)


def _single_qubit_table():
    s_gate = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    h_gate = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    one = gf2.identity(2)
    table = {}
    for h in (0, 1):
        for s_left in (0, 1):
            for s_right in (0, 1):
                block = gf2.matmul(gf2.matmul(s_gate if s_left else one, h_gate if h else one),
                                   s_gate if s_right else one)
                table.setdefault(tuple(block.ravel()), (s_left, h, s_right))
    return table


_SPLIT = _single_qubit_table()


def _symplectic_inverse(matrix, n):
    transposed = matrix.T
    return np.block([[transposed[n:, n:], transposed[n:, :n]],
                     [transposed[:n, n:], transposed[:n, :n]]]).copy()


def _factor_parameters(matrix, n):
    lower = matrix[:n, :n].copy()
    if matrix[:n, n:].any() or not gf2.is_lower_unitriangular(lower):
        raise AssertionError("the factor F is not of the expected form")
    symmetric = gf2.matmul(lower.T, matrix[n:, :n])
    if not np.array_equal(symmetric, symmetric.T):
        raise AssertionError("the phase matrix is not symmetric")
    return symmetric, lower
