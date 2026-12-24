import numpy as np

def partitioned_inverse(M, k):
    E = M[:k, :k]
    n = len(M)
    F, G = M[:k, k:], M[k:,:k]
    H = M[k:,k:]

    M_H = E - F @ np.linalg.inv(H) @ G
    M_H_1 = np.linalg.inv(M_H)
    return np.block([
        [M_H_1, -M_H_1 @ F @ np.linalg.inv(H)],
        [-np.linalg.inv(H) @ G @ M_H_1, np.linalg.inv(H) + np.linalg.inv(H) @ G @ M_H_1 @ F @ np.linalg.inv(H)]
    ])

def block_slogdet(M, k):
    E = M[:k, :k]
    n = len(M)
    F, G = M[:k, k:], M[k:,:k]
    H = M[k:,k:]

    M_H = E - F @ np.linalg.inv(H) @ G
    
    sign_mh, logdet_mh = np.linalg.slogdet(M_H)
    sign_h, logdet_h = np.linalg.slogdet(H)

    return sign_h * sign_mh, logdet_h + logdet_mh

def bordered_inverse(A_inv, b, c):
    b = np.asarray(b).reshape(-1, 1)

    s = c - (b.T @ A_inv @ b).item()

    if abs(s) < 1e-12:
        raise ValueError("Schur complement is singular")

    s_inv = 1.0 / s

    upper_left = A_inv + s_inv * (A_inv @ b @ b.T @ A_inv)
    upper_right = -s_inv * (A_inv @ b)
    lower_left = -s_inv * (b.T @ A_inv)
    lower_right = np.array([[s_inv]])

    return np.block([
        [upper_left, upper_right],
        [lower_left, lower_right]
    ])


