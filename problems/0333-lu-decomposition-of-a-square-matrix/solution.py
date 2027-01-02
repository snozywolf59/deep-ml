import numpy as np

def lu_decomposition(A: list) -> tuple:
    """
    Perform LU decomposition on a square matrix using Doolittle's method.
    
    Args:
        A: Square matrix as a list of lists
    
    Returns:
        tuple: (L, U) where L is lower triangular with 1s on diagonal,
               U is upper triangular, and A = L @ U
    """
    A = np.array(A, dtype=float)
    n = len(A)

    L = np.zeros((n, n))
    U = np.zeros((n, n))

    for i in range(n):
        # Calculate U (upper triangular)
        for j in range(i, n):
            sum_ = 0
            for k in range(i):
                sum_ += L[i][k] * U[k][j]

            U[i][j] = A[i][j] - sum_

        # Calculate L (lower triangular)
        L[i][i] = 1

        for j in range(i + 1, n):
            sum_ = 0
            for k in range(i):
                sum_ += L[j][k] * U[k][i]

            L[j][i] = (A[j][i] - sum_) / U[i][i]

    return L, U