def inverse_2x2(matrix: list[list[float]]) -> list[list[float]] | None:
    """
    Calculate the inverse of a 2x2 matrix.
    
    Args:
        matrix: A 2x2 matrix represented as [[a, b], [c, d]]
    
    Returns:
        The inverse matrix as a 2x2 list, or None if the matrix is singular
        (i.e., determinant equals zero)
    """
    # Your code here
    r,s = matrix[0], matrix[1]
    det = r[0] * s[1] - r[1] * s[0]
    if det == 0:
        return None
    return [[s[1] / det, -r[1]/det], [-s[0]/det, r[0]/det]]