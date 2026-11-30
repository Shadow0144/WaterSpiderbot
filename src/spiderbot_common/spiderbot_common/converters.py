"""Generic converter functions."""

import numpy as np


def matrix_to_rpy(matrix: list[float]) -> list[float]:
    """Convert a matrix to a list of roll, pitch, yaw angles (in radians)."""
    roll = np.atan2(matrix[2, 1], matrix[2, 2])
    pitch = np.atan2(
        -matrix[2, 0], np.sqrt(matrix[2, 1] ** 2 + matrix[2, 2] ** 2)
    )
    yaw = np.atan2(matrix[1, 0], matrix[0, 0])

    return [roll, pitch, yaw]


def rpy_to_matrix(rpy: list[float]) -> list[float]:
    """Convert a list of roll, pitch, yaw angles (in radians) to a matrix."""
    r, p, y = rpy
    cx, cy, cz = np.cos([r, p, y])
    sx, sy, sz = np.sin([r, p, y])

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    matrix = Rx @ Ry @ Rz

    return matrix
