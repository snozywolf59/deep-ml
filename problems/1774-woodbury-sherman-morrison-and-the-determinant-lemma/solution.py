import numpy as np


def woodbury_solve(sigma_diag, X, B):
    """
    Solve (Sigma + X @ X.T) @ Y = B,
    where Sigma is a diagonal matrix.

    Uses the Woodbury matrix identity without explicitly
    constructing or inverting the full matrix.

    Parameters
    ----------
    sigma_diag : np.ndarray, shape (n,)
        Diagonal elements of Sigma.
    X : np.ndarray, shape (n, k)
        Low-rank update matrix.
    B : np.ndarray, shape (n,) or (n, m)
        Right-hand side.

    Returns
    -------
    np.ndarray
        Solution Y.
    """
    sigma_inv = 1.0 / sigma_diag

    # Sigma^{-1} B
    sigma_inv_B = sigma_inv[:, None] * B if B.ndim == 2 else sigma_inv * B

    # Sigma^{-1} X
    sigma_inv_X = sigma_inv[:, None] * X

    # (I + X.T @ Sigma^{-1} @ X)^{-1}
    K = np.eye(X.shape[1]) + X.T @ sigma_inv_X

    # Woodbury correction
    correction = np.linalg.solve(K, X.T @ sigma_inv_B)

    return sigma_inv_B - sigma_inv_X @ correction


def sherman_morrison(A_inv, u, v):
    """
    Compute the inverse of A + u @ v.T using
    the Sherman-Morrison formula.
    """
    A_inv_u = A_inv @ u
    v_A_inv = v.T @ A_inv

    denominator = 1.0 + v.T @ A_inv_u

    if np.abs(denominator) < 1e-12:
        raise ValueError("Matrix is singular or nearly singular.")

    return A_inv - np.outer(A_inv_u, v_A_inv) / denominator


def logdet_rank_one_update(logdet_A, A_inv, u, v):
    """
    Compute log|A + u @ v.T| using the matrix determinant lemma.
    """
    determinant_factor = 1.0 + v.T @ A_inv @ u

    if determinant_factor <= 0:
        raise ValueError("Updated determinant is non-positive.")

    return logdet_A + np.log(determinant_factor)