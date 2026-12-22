import numpy as np


def _validate_xy(x_values, y_values, positive_x=False, positive_y=False):
    """يتحقق من صحة مصفوفتي x و y من حيث الطول وعدد النقاط والشروط الرياضية."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be one-dimensional lists or arrays.")
    if len(x) != len(y):
        raise ValueError("x and y must have the same number of data points.")
    if len(x) < 2:
        raise ValueError("At least two (x, y) points are required for regression.")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("x and y must contain finite numeric values only.")

    if positive_x and np.any(x <= 0):
        raise ValueError("All x values must be strictly positive (> 0) for this model.")
    if positive_y and np.any(y <= 0):
        raise ValueError("All y values must be strictly positive (> 0) for this model.")

    return x, y


def _fit_line(u, v):
    """يحسب معاملات الانحدار الخطي v = intercept + slope * u بأقل المربعات."""
    n = len(u)
    sum_u = np.sum(u)
    sum_v = np.sum(v)
    sum_uv = np.sum(u * v)
    sum_u2 = np.sum(u ** 2)

    denom = n * sum_u2 - (sum_u ** 2)
    if denom == 0:
        raise ZeroDivisionError("Cannot fit line: all independent values are identical.")

    slope = (n * sum_uv - sum_u * sum_v) / denom
    intercept = (sum_v - slope * sum_u) / n
    return float(intercept), float(slope)


def _error_metrics(y_actual, y_pred):
    """يحسب مقاييس الخطأ ومعامل التحديد R^2 على القيم الفعلية والمتوقعة."""
    residuals = y_actual - y_pred
    sse = float(np.sum(residuals ** 2))
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))

    ss_tot = float(np.sum((y_actual - np.mean(y_actual)) ** 2))
    r2 = float(1.0 - (sse / ss_tot)) if ss_tot != 0 else None

    return {
        "sse": sse,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "residuals": residuals.tolist(),
    }


def linear_regression(x_values, y_values):
    """
    الانحدار الخطي (Linear Regression):
    يلائم النموذج الخطي y = a + b*x باستخدام طريقة أقل المربعات.
    """
    x, y = _validate_xy(x_values, y_values)
    a, b = _fit_line(x, y)
    y_pred = a + b * x
    metrics = _error_metrics(y, y_pred)

    return {
        "model": "Linear",
        "equation": f"y = {a:.6g} + {b:.6g}*x",
        "a": a,
        "b": b,
        "y_pred": y_pred.tolist(),
        **metrics,
    }


def exponential_regression(x_values, y_values):
    """
    الانحدار الأسي (Exponential Regression):
    يلائم النموذج y = a * exp(b*x) عبر تحويل ln(y) = ln(a) + b*x.
    """
    x, y = _validate_xy(x_values, y_values, positive_y=True)
    ln_y = np.log(y)

    ln_a, b = _fit_line(x, ln_y)
    a = float(np.exp(ln_a))
    y_pred = a * np.exp(b * x)
    metrics = _error_metrics(y, y_pred)

    return {
        "model": "Exponential",
        "equation": f"y = {a:.6g} * exp({b:.6g}*x)",
        "a": a,
        "b": b,
        "y_pred": y_pred.tolist(),
        **metrics,
    }


def power_regression(x_values, y_values):
    """
    نموذج القوة (Power Regression):
    يلائم النموذج y = a * x^b عبر تحويل ln(y) = ln(a) + b*ln(x).
    """
    x, y = _validate_xy(x_values, y_values, positive_x=True, positive_y=True)
    ln_x = np.log(x)
    ln_y = np.log(y)

    ln_a, b = _fit_line(ln_x, ln_y)
    a = float(np.exp(ln_a))
    y_pred = a * (x ** b)
    metrics = _error_metrics(y, y_pred)

    return {
        "model": "Power",
        "equation": f"y = {a:.6g} * x^({b:.6g})",
        "a": a,
        "b": b,
        "y_pred": y_pred.tolist(),
        **metrics,
    }