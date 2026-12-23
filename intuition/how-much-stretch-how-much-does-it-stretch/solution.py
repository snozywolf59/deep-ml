def area_change(matrix):
    # matrix: [[a, b], [c, d]]; the across arrow lands on [a, c],
    # the up arrow on [b, d]
    # return how many times areas get bigger (negative if flipped over)
    return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
