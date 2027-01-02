import numpy as np

def cholesky_decomposition(A):
    """
    Perform Cholesky decomposition on a symmetric positive-definite matrix.

    Returns:
        L: Lower triangular matrix such that A = L @ L.T as a 2D list,
           or -1 if decomposition is not possible
    """
    A = np.array(A, dtype=float)
    n = len(A)

    L = np.zeros((n, n))

    # Check symmetry
    if not np.allclose(A, A.T):
        return -1

    for i in range(n):
        for j in range(i + 1):

            sum_ = 0
            for k in range(j):
                sum_ += L[i][k] * L[j][k]

            if i == j:
                val = A[i][i] - sum_

                if val <= 0:
                    return -1

                L[i][j] = np.sqrt(val)

            else:
                L[i][j] = (A[i][j] - sum_) / L[j][j]

    return L.tolist()