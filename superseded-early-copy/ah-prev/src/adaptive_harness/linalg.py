import math


def identity(n: int, scale: float = 1.0) -> list:
    return [[scale if i == j else 0.0 for j in range(n)] for i in range(n)]


def sparse(vector) -> list:
    return [(index, value) for index, value in enumerate(vector) if value != 0.0]


def dot_sparse(weights, sx) -> float:
    return sum(weights[i] * v for i, v in sx)


def quad_sparse(matrix, sx) -> float:
    total = 0.0
    for i, vi in sx:
        row = matrix[i]
        total += vi * sum(row[j] * vj for j, vj in sx)
    return total


def matvec(matrix, vector) -> list:
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def cholesky(matrix) -> list:
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("matrix is not positive definite")
                lower[i][i] = math.sqrt(s)
            else:
                lower[i][j] = s / lower[j][j]
    return lower


def solve_cholesky(lower, rhs) -> list:
    n = len(lower)
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))) / lower[i][i]
    return x


def inverse_spd(matrix) -> list:
    lower = cholesky(matrix)
    n = len(matrix)
    columns = [solve_cholesky(lower, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[0.5 * (columns[j][i] + columns[i][j]) for j in range(n)] for i in range(n)]
