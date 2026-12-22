import sympy as sp


def parse_function(expr_str, need_derivative=False):
    """
    يحول النص المكتوب كدالة في x إلى دالة عددية f(x)
    وإذا طُلب ذلك يرجع أيضاً المشتقة العددية df(x) باستخدام sympy.
    """
    x = sp.Symbol("x")
    try:
        expr = sp.sympify(expr_str, locals={"x": x})
        f = sp.lambdify(x, expr, modules=["math"])

        # اختبار سريع للتأكد أن الدالة تعمل على رقم حقيقي
        test_val = f(1.0)
        if not isinstance(test_val, (int, float)) or sp.im(test_val) != 0:
            raise ValueError("Function produces non-real values.")

        if need_derivative:
            deriv_expr = sp.diff(expr, x)
            df = sp.lambdify(x, deriv_expr, modules=["math"])
            return f, df, str(deriv_expr)

        return f
    except Exception as e:
        raise ValueError(f"Invalid function expression '{expr_str}': {e}")


def _calc_error(current_val, prev_val):
    """يحسب الخطأ التقريبي المطلق والنسبي (إذا أمكن)."""
    if prev_val is None:
        return None, None
    abs_err = abs(current_val - prev_val)
    rel_err = abs(abs_err / current_val) if current_val != 0 else None
    return abs_err, rel_err


def bisection_method(expr_str, a, b, tol=1e-6, max_iter=100):
    """
    طريقة التنصيف (Bisection Method):
    تشترط وجود جذر في الفترة [a, b] بحيث f(a) * f(b) < 0،
    وفي كل تكرار تنصّف الفترة وتختار النصف الذي يحافظ على تغير الإشارة.
    """
    if tol <= 0 or max_iter <= 0:
        raise ValueError("Tolerance and max_iter must be positive.")
    if a >= b:
        raise ValueError("Lower bound 'a' must be smaller than upper bound 'b'.")

    f = parse_function(expr_str, need_derivative=False)
    fa = f(a)
    fb = f(b)

    if fa == 0:
        return {"root": a, "iterations": 0, "abs_error": 0.0, "rel_error": 0.0, "steps": []}
    if fb == 0:
        return {"root": b, "iterations": 0, "abs_error": 0.0, "rel_error": 0.0, "steps": []}
    if fa * fb > 0:
        raise ValueError("Invalid interval: f(a) and f(b) must have opposite signs.")

    steps = []
    prev_c = None

    for i in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = f(c)
        abs_err, rel_err = _calc_error(c, prev_c)

        steps.append({
            "iter": i,
            "a": a,
            "b": b,
            "c": c,
            "fc": fc,
            "abs_err": abs_err,
            "rel_err": rel_err,
        })

        if fc == 0 or (abs_err is not None and abs_err < tol):
            return {
                "root": c,
                "iterations": i,
                "abs_error": abs_err if abs_err is not None else 0.0,
                "rel_error": rel_err if rel_err is not None else 0.0,
                "steps": steps,
            }

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        prev_c = c

    return {
        "root": c,
        "iterations": max_iter,
        "abs_error": abs_err if abs_err is not None else abs(b - a),
        "rel_error": rel_err,
        "steps": steps,
        "warning": "Reached max_iter before reaching tolerance.",
    }


def false_position_method(expr_str, a, b, tol=1e-6, max_iter=100):
    """
    طريقة الوضع الخاطئ (Regula Falsi / False Position):
    مشابهة للتنصيف لكن بدل منتصف الفترة تحسب نقطة تقاطع الوتر الواصل بين
    (a, f(a)) و (b, f(b)) مع محور x.
    """
    if tol <= 0 or max_iter <= 0:
        raise ValueError("Tolerance and max_iter must be positive.")
    if a >= b:
        raise ValueError("Lower bound 'a' must be smaller than upper bound 'b'.")

    f = parse_function(expr_str, need_derivative=False)
    fa = f(a)
    fb = f(b)

    if fa == 0:
        return {"root": a, "iterations": 0, "abs_error": 0.0, "rel_error": 0.0, "steps": []}
    if fb == 0:
        return {"root": b, "iterations": 0, "abs_error": 0.0, "rel_error": 0.0, "steps": []}
    if fa * fb > 0:
        raise ValueError("Invalid interval: f(a) and f(b) must have opposite signs.")

    steps = []
    prev_c = None

    for i in range(1, max_iter + 1):
        denom = fb - fa
        if denom == 0:
            raise ZeroDivisionError("Division by zero in False Position (f(b) - f(a) == 0).")

        c = b - (fb * (b - a)) / denom
        fc = f(c)
        abs_err, rel_err = _calc_error(c, prev_c)

        steps.append({
            "iter": i,
            "a": a,
            "b": b,
            "c": c,
            "fc": fc,
            "abs_err": abs_err,
            "rel_err": rel_err,
        })

        if fc == 0 or (abs_err is not None and abs_err < tol):
            return {
                "root": c,
                "iterations": i,
                "abs_error": abs_err if abs_err is not None else 0.0,
                "rel_error": rel_err if rel_err is not None else 0.0,
                "steps": steps,
            }

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        prev_c = c

    return {
        "root": c,
        "iterations": max_iter,
        "abs_error": abs_err if abs_err is not None else 0.0,
        "rel_error": rel_err,
        "steps": steps,
        "warning": "Reached max_iter before reaching tolerance.",
    }


def newton_raphson_method(expr_str, x0, tol=1e-6, max_iter=100):
    """
    طريقة نيوتن-رافسون (Newton-Raphson):
    تبدأ بقيمة ابتدائية x0 وتتحرك للحل عبر المماس:
    x_{n+1} = x_n - f(x_n) / f'(x_n)
    """
    if tol <= 0 or max_iter <= 0:
        raise ValueError("Tolerance and max_iter must be positive.")

    f, df, deriv_str = parse_function(expr_str, need_derivative=True)
    steps = []
    x_curr = float(x0)

    for i in range(1, max_iter + 1):
        fx = f(x_curr)
        dfx = df(x_curr)

        if dfx == 0:
            raise ZeroDivisionError(f"Derivative is zero at x = {x_curr}.")

        x_next = x_curr - (fx / dfx)
        abs_err, rel_err = _calc_error(x_next, x_curr)

        steps.append({
            "iter": i,
            "x_old": x_curr,
            "fx": fx,
            "dfx": dfx,
            "x_new": x_next,
            "abs_err": abs_err,
            "rel_err": rel_err,
        })

        if fx == 0 or (abs_err is not None and abs_err < tol):
            return {
                "root": x_next,
                "derivative": deriv_str,
                "iterations": i,
                "abs_error": abs_err if abs_err is not None else 0.0,
                "rel_error": rel_err if rel_err is not None else 0.0,
                "steps": steps,
            }

        x_curr = x_next

    return {
        "root": x_curr,
        "derivative": deriv_str,
        "iterations": max_iter,
        "abs_error": abs_err if abs_err is not None else 0.0,
        "rel_error": rel_err,
        "steps": steps,
        "warning": "Reached max_iter before reaching tolerance.",
    }


def secant_method(expr_str, x0, x1, tol=1e-6, max_iter=100):
    """
    طريقة القاطع (Secant Method):
    تستخدم نقطتين ابتدائيتين x0 و x1 وتقدّر ميل المماس بقاطع يمر بالنقطتين:
    x_{n+1} = x_n - f(x_n) * (x_n - x_{n-1}) / (f(x_n) - f(x_{n-1}))
    """
    if tol <= 0 or max_iter <= 0:
        raise ValueError("Tolerance and max_iter must be positive.")
    if x0 == x1:
        raise ValueError("Initial guesses x0 and x1 must be distinct.")

    f = parse_function(expr_str, need_derivative=False)
    steps = []
    x_prev = float(x0)
    x_curr = float(x1)
    f_prev = f(x_prev)
    f_curr = f(x_curr)

    for i in range(1, max_iter + 1):
        denom = f_curr - f_prev
        if denom == 0:
            raise ZeroDivisionError("Division by zero in Secant method (f(x_n) - f(x_{n-1}) == 0).")

        x_next = x_curr - f_curr * (x_curr - x_prev) / denom
        abs_err, rel_err = _calc_error(x_next, x_curr)
        f_next = f(x_next)

        steps.append({
            "iter": i,
            "x_prev": x_prev,
            "x_curr": x_curr,
            "x_new": x_next,
            "f_new": f_next,
            "abs_err": abs_err,
            "rel_err": rel_err,
        })

        if f_next == 0 or (abs_err is not None and abs_err < tol):
            return {
                "root": x_next,
                "iterations": i,
                "abs_error": abs_err if abs_err is not None else 0.0,
                "rel_error": rel_err if rel_err is not None else 0.0,
                "steps": steps,
            }

        x_prev, f_prev = x_curr, f_curr
        x_curr, f_curr = x_next, f_next

    return {
        "root": x_curr,
        "iterations": max_iter,
        "abs_error": abs_err if abs_err is not None else 0.0,
        "rel_error": rel_err,
        "steps": steps,
        "warning": "Reached max_iter before reaching tolerance.",
    }