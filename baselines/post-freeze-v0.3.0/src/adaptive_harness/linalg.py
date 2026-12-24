import math


def sparse(vector) -> list:
    return [(index, value) for index, value in enumerate(vector) if value != 0.0]


def dot_sparse(weights, sx) -> float:
    return sum(weights[index] * value for index, value in sx)


def cholesky(matrix) -> list:
    size = len(matrix)
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        row = lower[i]
        for j in range(i + 1):
            other = lower[j]
            residual = matrix[i][j] - sum(row[k] * other[k] for k in range(j))
            if i == j:
                if residual <= 0.0:
                    raise ValueError("matrix is not positive definite")
                row[i] = math.sqrt(residual)
            else:
                row[j] = residual / other[j]
    return lower


def solve_factored(lower, rhs) -> list:
    size = len(lower)
    forward = [0.0] * size
    for i in range(size):
        forward[i] = (rhs[i] - sum(lower[i][k] * forward[k] for k in range(i))) / lower[i][i]
    solution = [0.0] * size
    for i in reversed(range(size)):
        solution[i] = (forward[i] - sum(lower[k][i] * solution[k] for k in range(i + 1, size))) / lower[i][i]
    return solution
