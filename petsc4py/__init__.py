"""Minimal local compatibility shim for petsc4py.

This project only needs enough of PETSc's Python API to let jax-fem's
default `jax_solver` path build and zero a sparse matrix for a smoke test.
If a real petsc4py installation is added later, this shim should be removed.
"""

from __future__ import annotations

import numpy as onp
import scipy.sparse as sp


def init(*args, **kwargs) -> None:
    """Compatibility no-op for petsc4py.init()."""


class _Vec:
    def __init__(self) -> None:
        self._array = None

    def createSeq(self, size: int) -> "_Vec":
        self._array = onp.zeros(size, dtype=onp.float64)
        return self

    def setValues(self, inds, values) -> None:
        self._array[onp.asarray(list(inds), dtype=int)] = onp.asarray(values)

    def getArray(self):
        return self._array


class _KSP:
    def __init__(self) -> None:
        raise RuntimeError(
            "The local petsc4py compatibility shim only supports jax-fem's "
            "default jax_solver path. PETSc KSP solvers are unavailable."
        )


class _Mat:
    def __init__(self) -> None:
        self._matrix: sp.csr_matrix | None = None

    def createAIJ(self, size, csr) -> "_Mat":
        indptr, indices, data = csr
        self._matrix = sp.csr_matrix(
            (
                onp.asarray(data),
                onp.asarray(indices, dtype=onp.int32),
                onp.asarray(indptr, dtype=onp.int32),
            ),
            shape=size,
        )
        return self

    def getValuesCSR(self):
        if self._matrix is None:
            raise RuntimeError("Matrix has not been initialized.")
        self._matrix.eliminate_zeros()
        return self._matrix.indptr, self._matrix.indices, self._matrix.data

    def getSize(self):
        if self._matrix is None:
            raise RuntimeError("Matrix has not been initialized.")
        return self._matrix.shape

    def zeroRows(self, rows, diag: float = 1.0) -> None:
        if self._matrix is None:
            raise RuntimeError("Matrix has not been initialized.")
        rows = onp.asarray(rows, dtype=int).reshape(-1)
        mat = self._matrix.tolil(copy=True)
        for row in rows:
            mat.rows[row] = [int(row)]
            mat.data[row] = [diag]
        self._matrix = mat.tocsr()

    def transpose(self) -> "_Mat":
        if self._matrix is None:
            raise RuntimeError("Matrix has not been initialized.")
        new_mat = _Mat()
        new_mat._matrix = self._matrix.transpose().tocsr()
        return new_mat

    def matMult(self, other: "_Mat") -> "_Mat":
        if self._matrix is None or other._matrix is None:
            raise RuntimeError("Matrix has not been initialized.")
        new_mat = _Mat()
        new_mat._matrix = (self._matrix @ other._matrix).tocsr()
        return new_mat


class PETSc:
    IntType = onp.int32
    ScalarType = onp.float64
    Mat = _Mat
    Vec = _Vec
    KSP = _KSP


__all__ = ["PETSc", "init"]
