import numpy as np


def _validate_system(A, b, x0=None):
    """يتحقق من صحة مصفوفة المعاملات A ومتجه الثوابت b والقيمة الابتدائية x0."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float).reshape(-1)

    if A_arr.ndim != 2 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("Matrix A must be a non-empty square matrix (n x n).")
    n = A_arr.shape[0]
    if n == 0:
        raise ValueError("Matrix A cannot be empty.")
    if b_arr.shape[0] != n:
        raise ValueError("Vector b must have length n matching matrix A.")
    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))):
        raise ValueError("Matrix A and vector b must contain finite numbers only.")

    diag = np.diag(A_arr)
    if np.any(diag == 0):
        raise ValueError("Zero found on the main diagonal; rearrange rows before iterating.")

    if x0 is None:
        x_init = np.zeros(n, dtype=float)
    else:
        x_init = np.asarray(x0, dtype=float).reshape(-1)
        if x_init.shape[0] != n or not np.all(np.isfinite(x_init)):
            raise ValueError("Initial guess x0 must be a finite vector of length n.")

    return A_arr, b_arr, x_init


def is_diagonally_dominant(A):
    """يتحقق مما إذا كانت المصفوفة قطرية غالبة بشكل صارم (Strict Diagonal Dominance)."""
    A_arr = np.asarray(A, dtype=float)
    n = A_arr.shape[0]
    for i in range(n):
        diag_val = abs(A_arr[i, i])
        off_diag_sum = np.sum(np.abs(A_arr[i, :])) - diag_val
        if diag_val <= off_diag_sum:
            return False
    return True


def _approx_error(x_new, x_old):
    """يحسب الخطأ التقريبي المطلق والنسبي باستخدام معيار ماكسيموم (L-infinity norm)."""
    abs_err = float(np.max(np.abs(x_new - x_old)))
    denom = float(np.max(np.abs(x_new)))
    rel_err = float(abs_err / denom) if denom != 0 else None
    return abs_err, rel_err


def jacobi_method(A, b, x0=None, tol=1e-6, max_iter=100):
    """
    طريقة جاكوبي التكرارية (Jacobi Iterative Method):
    تستخدم قيم التكرار السابق x_old لحساب جميع قيم التكرار الجديد x_new.
    """
    if tol <= 0 or max_iter <= 0:
        raise ValueError("Tolerance and max_iter must be positive.")

    A_arr, b_arr, x_old = _validate_system(A, b, x0)
    n = A_arr.shape[0]
    steps = []
    dominant = is_diagonally_dominant(A_arr)

    for k in range(1, max_iter + 1):
        x_new = np.zeros(n, dtype=float)

        for i in range(n):
            other_sum = sum(A_arr[i, j] * x_old[j] for j in range(n) if j != i)
            x_new[i] = (b_arr[i] - other_sum) / A_arr[i, i]

        if not np.all(np.isfinite(x_new)):
            raise OverflowError("Jacobi diverged (values became infinite or NaN).")

        abs_err, rel_err = _approx_error(x_new, x_old)
        steps.append({
            "iter": k,
            "x": x_new.tolist(),
            "abs_err": abs_err,
            "rel_err": rel_err,
        })

        if abs_err < tol:
            return {
                "method": "Jacobi",
                "solution": x_new.tolist(),
                "iterations": k,
                "abs_error": abs_err,
                "rel_error": rel_err,
                "diagonally_dominant": dominant,
                "steps": steps,
            }

        x_old = x_new.copy()

    return {
        "method": "Jacobi",
        "solution": x_old.tolist(),
        "iterations": max_iter,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "diagonally_dominant": dominant,
        "steps": steps,
        "warning": "Reached max_iter before reaching tolerance.",
    }


def gauss_seidel_method(A, b, x0=None, tol=1e-6, max_iter=100):
    """
    طريقة جاوس-سيدل التكرارية (Gauss-Seidel Iterative Method):
    تحدث كل متغير وتستخدم القيم المحدثة فوراً في بقية المعادلات داخل نفس التكرار.
    """
    if tol <= 0 or max_iter <= 0:
        raise ValueError("Tolerance and max_iter must be positive.")

    A_arr, b_arr, x = _validate_system(A, b, x0)
    n = A_arr.shape[0]
    steps = []
    dominant = is_diagonally_dominant(A_arr)

    for k in range(1, max_iter + 1):
        x_old = x.copy()

        for i in range(n):
            sum_new = sum(A_arr[i, j] * x[j] for j in range(i))
            sum_old = sum(A_arr[i, j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b_arr[i] - sum_new - sum_old) / A_arr[i, i]

        if not np.all(np.isfinite(x)):
            raise OverflowError("Gauss-Seidel diverged (values became infinite or NaN).")

        abs_err, rel_err = _approx_error(x, x_old)
        steps.append({
            "iter": k,
            "x": x.tolist(),
            "abs_err": abs_err,
            "rel_err": rel_err,
        })

        if abs_err < tol:
            return {
                "method": "Gauss-Seidel",
                "solution": x.tolist(),
                "iterations": k,
                "abs_error": abs_err,
                "rel_error": rel_err,
                "diagonally_dominant": dominant,
                "steps": steps,
            }

    return {
        "method": "Gauss-Seidel",
        "solution": x.tolist(),
        "iterations": max_iter,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "diagonally_dominant": dominant,
        "steps": steps,
        "warning": "Reached max_iter before reaching tolerance.",
    }