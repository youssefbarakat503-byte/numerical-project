import tkinter as tk
from tkinter import ttk, messagebox

from root_finding import (
    bisection_method,
    false_position_method,
    newton_raphson_method,
    secant_method,
)
from regression import (
    linear_regression,
    exponential_regression,
    power_regression,
)
from linear_systems import (
    jacobi_method,
    gauss_seidel_method,
)


METHODS = [
    "1. Bisection Method (Root-Finding)",
    "2. False Position Method (Root-Finding)",
    "3. Newton-Raphson Method (Root-Finding)",
    "4. Secant Method (Root-Finding)",
    "5. Linear Regression (Least Squares)",
    "6. Exponential Regression (Least Squares)",
    "7. Power Regression (Least Squares)",
    "8. Jacobi Iterative Method (Linear System)",
    "9. Gauss-Seidel Iterative Method (Linear System)",
]


class NumericalMethodsApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Numerical Methods & Regression Project")
        self.root.geometry("860x660")
        self.root.minsize(780, 600)

        self.method_var = tk.StringVar(value=METHODS[0])
        self._build_ui()
        self._render_inputs()

    def _build_ui(self):
        # العنوان العلوي
        header = ttk.Frame(self.root, padding=(12, 10))
        header.pack(fill="x")

        ttk.Label(
            header,
            text="Numerical Methods & Regression Solver",
            font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")

        # اختيار الطريقة
        selector_frame = ttk.LabelFrame(self.root, text="Select Method", padding=10)
        selector_frame.pack(fill="x", padx=12, pady=6)

        ttk.Label(selector_frame, text="Numerical Method / Model:").pack(side="left", padx=(0, 8))
        combo = ttk.Combobox(
            selector_frame,
            textvariable=self.method_var,
            values=METHODS,
            state="readonly",
            width=48,
        )
        combo.pack(side="left", fill="x", expand=True)
        combo.bind("<<ComboboxSelected>>", lambda _e: self._render_inputs())

        # إطار المدخلات المتغير حسب الطريقة
        self.inputs_frame = ttk.LabelFrame(self.root, text="Parameters & Test Case Inputs", padding=10)
        self.inputs_frame.pack(fill="x", padx=12, pady=6)

        # أزرار التشغيل والمسح
        btn_frame = ttk.Frame(self.root, padding=(12, 4))
        btn_frame.pack(fill="x")

        ttk.Button(btn_frame, text="Run Method", command=self._run_selected).pack(side="left", padx=(0, 8))
        ttk.Button(btn_frame, text="Load Sample Test Case", command=self._render_inputs).pack(side="left", padx=(0, 8))
        ttk.Button(btn_frame, text="Clear Output", command=self._clear_output).pack(side="left")

        # منطقة عرض النتائج
        output_frame = ttk.LabelFrame(self.root, text="Results, Iterations & Approximation Errors", padding=10)
        output_frame.pack(fill="both", expand=True, padx=12, pady=(6, 12))

        self.output_text = tk.Text(
            output_frame,
            wrap="none",
            font=("Consolas", 10),
            state="disabled",
        )
        y_scroll = ttk.Scrollbar(output_frame, orient="vertical", command=self.output_text.yview)
        x_scroll = ttk.Scrollbar(output_frame, orient="horizontal", command=self.output_text.xview)
        self.output_text.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        y_scroll.pack(side="right", fill="y")
        x_scroll.pack(side="bottom", fill="x")
        self.output_text.pack(side="left", fill="both", expand=True)

    def _clear_inputs(self):
        for widget in self.inputs_frame.winfo_children():
            widget.destroy()
        self.entries = {}

    def _add_entry(self, row, key, label_text, default_val=""):
        ttk.Label(self.inputs_frame, text=label_text).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=4)
        entry = ttk.Entry(self.inputs_frame, width=55)
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        entry.insert(0, default_val)
        self.entries[key] = entry

    def _add_text(self, row, key, label_text, default_val="", height=4):
        ttk.Label(self.inputs_frame, text=label_text).grid(row=row, column=0, sticky="nw", padx=(0, 8), pady=4)
        txt = tk.Text(self.inputs_frame, width=55, height=height, font=("Consolas", 10))
        txt.grid(row=row, column=1, sticky="ew", pady=4)
        txt.insert("1.0", default_val)
        self.entries[key] = txt

    def _render_inputs(self):
        self._clear_inputs()
        self.inputs_frame.columnconfigure(1, weight=1)
        choice = self.method_var.get()

        if choice.startswith(("1.", "2.")):
            # Bisection & False Position
            self._add_entry(0, "func", "Function f(x):", "x**3 - x - 2")
            self._add_entry(1, "a", "Lower bound (a):", "1")
            self._add_entry(2, "b", "Upper bound (b):", "2")
            self._add_entry(3, "tol", "Tolerance (tol):", "1e-6")
            self._add_entry(4, "max_iter", "Max Iterations:", "50")

        elif choice.startswith("3."):
            # Newton-Raphson
            self._add_entry(0, "func", "Function f(x):", "x**3 - x - 2")
            self._add_entry(1, "x0", "Initial guess (x0):", "1.5")
            self._add_entry(2, "tol", "Tolerance (tol):", "1e-6")
            self._add_entry(3, "max_iter", "Max Iterations:", "50")

        elif choice.startswith("4."):
            # Secant
            self._add_entry(0, "func", "Function f(x):", "x**3 - x - 2")
            self._add_entry(1, "x0", "First guess (x0):", "1")
            self._add_entry(2, "x1", "Second guess (x1):", "2")
            self._add_entry(3, "tol", "Tolerance (tol):", "1e-6")
            self._add_entry(4, "max_iter", "Max Iterations:", "50")

        elif choice.startswith("5."):
            # Linear Regression
            self._add_entry(0, "x", "x values (comma-separated):", "1, 2, 3, 4, 5")
            self._add_entry(1, "y", "y values (comma-separated):", "2.1, 3.9, 6.2, 7.8, 10.1")

        elif choice.startswith("6."):
            # Exponential Regression
            self._add_entry(0, "x", "x values (comma-separated):", "0, 1, 2, 3, 4")
            self._add_entry(1, "y", "y values (> 0, comma-separated):", "2.0, 3.3, 5.5, 9.0, 14.8")

        elif choice.startswith("7."):
            # Power Regression
            self._add_entry(0, "x", "x values (> 0, comma-separated):", "1, 2, 3, 4, 5")
            self._add_entry(1, "y", "y values (> 0, comma-separated):", "2.5, 10.1, 22.4, 40.2, 62.3")

        elif choice.startswith(("8.", "9.")):
            # Jacobi & Gauss-Seidel
            sample_a = "10, -1, 2\n-1, 11, -1\n2, -1, 10"
            self._add_text(0, "A", "Matrix A (rows on new lines):", sample_a, height=4)
            self._add_entry(1, "b", "Vector b (comma-separated):", "6, 25, -11")
            self._add_entry(2, "x0", "Initial guess x0 (optional):", "0, 0, 0")
            self._add_entry(3, "tol", "Tolerance (tol):", "1e-6")
            self._add_entry(4, "max_iter", "Max Iterations:", "50")

    def _clear_output(self):
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.configure(state="disabled")

    def _write_output(self, text):
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.insert("1.0", text)
        self.output_text.configure(state="disabled")

    @staticmethod
    def _parse_float_list(raw_str, name):
        parts = [p.strip() for p in raw_str.split(",") if p.strip()]
        if not parts:
            raise ValueError(f"Please enter numeric values for '{name}'.")
        try:
            return [float(p) for p in parts]
        except ValueError:
            raise ValueError(f"Invalid numeric value in '{name}'. Use comma-separated numbers.")

    @staticmethod
    def _parse_matrix(raw_str):
        lines = [line.strip() for line in raw_str.strip().splitlines() if line.strip()]
        if not lines:
            raise ValueError("Matrix A cannot be empty.")
        matrix = []
        for idx, line in enumerate(lines, start=1):
            parts = [p.strip() for p in line.replace(",", " ").split() if p.strip()]
            try:
                row = [float(p) for p in parts]
            except ValueError:
                raise ValueError(f"Invalid number in row {idx} of Matrix A.")
            matrix.append(row)

        row_lengths = {len(r) for r in matrix}
        if len(row_lengths) != 1:
            raise ValueError("All rows in Matrix A must have the same number of columns.")
        return matrix

    def _run_selected(self):
        choice = self.method_var.get()
        try:
            if choice.startswith("1."):
                res = bisection_method(
                    self.entries["func"].get().strip(),
                    float(self.entries["a"].get()),
                    float(self.entries["b"].get()),
                    float(self.entries["tol"].get()),
                    int(self.entries["max_iter"].get()),
                )
                self._write_output(self._format_bracket_result("Bisection Method", res))

            elif choice.startswith("2."):
                res = false_position_method(
                    self.entries["func"].get().strip(),
                    float(self.entries["a"].get()),
                    float(self.entries["b"].get()),
                    float(self.entries["tol"].get()),
                    int(self.entries["max_iter"].get()),
                )
                self._write_output(self._format_bracket_result("False Position Method", res))

            elif choice.startswith("3."):
                res = newton_raphson_method(
                    self.entries["func"].get().strip(),
                    float(self.entries["x0"].get()),
                    float(self.entries["tol"].get()),
                    int(self.entries["max_iter"].get()),
                )
                self._write_output(self._format_newton_result(res))

            elif choice.startswith("4."):
                res = secant_method(
                    self.entries["func"].get().strip(),
                    float(self.entries["x0"].get()),
                    float(self.entries["x1"].get()),
                    float(self.entries["tol"].get()),
                    int(self.entries["max_iter"].get()),
                )
                self._write_output(self._format_secant_result(res))

            elif choice.startswith(("5.", "6.", "7.")):
                x_vals = self._parse_float_list(self.entries["x"].get(), "x")
                y_vals = self._parse_float_list(self.entries["y"].get(), "y")
                if choice.startswith("5."):
                    res = linear_regression(x_vals, y_vals)
                elif choice.startswith("6."):
                    res = exponential_regression(x_vals, y_vals)
                else:
                    res = power_regression(x_vals, y_vals)
                self._write_output(self._format_regression_result(x_vals, y_vals, res))

            elif choice.startswith(("8.", "9.")):
                A = self._parse_matrix(self.entries["A"].get("1.0", "end"))
                b = self._parse_float_list(self.entries["b"].get(), "b")
                x0_raw = self.entries["x0"].get().strip()
                x0 = self._parse_float_list(x0_raw, "x0") if x0_raw else None
                tol = float(self.entries["tol"].get())
                max_iter = int(self.entries["max_iter"].get())

                if choice.startswith("8."):
                    res = jacobi_method(A, b, x0=x0, tol=tol, max_iter=max_iter)
                else:
                    res = gauss_seidel_method(A, b, x0=x0, tol=tol, max_iter=max_iter)
                self._write_output(self._format_linear_system_result(res))

        except Exception as exc:
            messagebox.showerror("Input / Calculation Error", str(exc))

    @staticmethod
    def _fmt_err(val):
        return f"{val:.6e}" if val is not None else "N/A"

    def _format_bracket_result(self, title, res):
        lines = [
            f"=== {title} ===",
            f"Approximate Root : {res['root']:.10f}",
            f"Iterations       : {res['iterations']}",
            f"Final Abs Error  : {self._fmt_err(res['abs_error'])}",
            f"Final Rel Error  : {self._fmt_err(res['rel_error'])}",
        ]
        if "warning" in res:
            lines.append(f"Warning          : {res['warning']}")
        lines.append("\nIter |      a       |      b       |      c       |     f(c)     |   Abs Error  |   Rel Error")
        lines.append("-" * 96)
        for s in res["steps"]:
            lines.append(
                f"{s['iter']:4d} | {s['a']:12.6f} | {s['b']:12.6f} | {s['c']:12.6f} | "
                f"{s['fc']:12.4e} | {self._fmt_err(s['abs_err']):>12s} | {self._fmt_err(s['rel_err']):>12s}"
            )
        return "\n".join(lines)

    def _format_newton_result(self, res):
        lines = [
            "=== Newton-Raphson Method ===",
            f"Derivative f'(x) : {res['derivative']}",
            f"Approximate Root : {res['root']:.10f}",
            f"Iterations       : {res['iterations']}",
            f"Final Abs Error  : {self._fmt_err(res['abs_error'])}",
            f"Final Rel Error  : {self._fmt_err(res['rel_error'])}",
        ]
        if "warning" in res:
            lines.append(f"Warning          : {res['warning']}")
        lines.append("\nIter |     x_n      |    f(x_n)    |    f'(x_n)   |    x_{{n+1}}   |   Abs Error  |   Rel Error")
        lines.append("-" * 98)
        for s in res["steps"]:
            lines.append(
                f"{s['iter']:4d} | {s['x_old']:12.6f} | {s['fx']:12.4e} | {s['dfx']:12.4e} | "
                f"{s['x_new']:12.6f} | {self._fmt_err(s['abs_err']):>12s} | {self._fmt_err(s['rel_err']):>12s}"
            )
        return "\n".join(lines)

    def _format_secant_result(self, res):
        lines = [
            "=== Secant Method ===",
            f"Approximate Root : {res['root']:.10f}",
            f"Iterations       : {res['iterations']}",
            f"Final Abs Error  : {self._fmt_err(res['abs_error'])}",
            f"Final Rel Error  : {self._fmt_err(res['rel_error'])}",
        ]
        if "warning" in res:
            lines.append(f"Warning          : {res['warning']}")
        lines.append("\nIter |   x_{{n-1}}   |     x_n      |   x_{{n+1}}   |  f(x_{{n+1}}) |   Abs Error  |   Rel Error")
        lines.append("-" * 98)
        for s in res["steps"]:
            lines.append(
                f"{s['iter']:4d} | {s['x_prev']:12.6f} | {s['x_curr']:12.6f} | {s['x_new']:12.6f} | "
                f"{s['f_new']:12.4e} | {self._fmt_err(s['abs_err']):>12s} | {self._fmt_err(s['rel_err']):>12s}"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_regression_result(x_vals, y_vals, res):
        r2_str = f"{res['r2']:.6f}" if res["r2"] is not None else "N/A"
        lines = [
            f"=== {res['model']} Regression Model ===",
            f"Fitted Equation  : {res['equation']}",
            f"Parameter a      : {res['a']:.8f}",
            f"Parameter b      : {res['b']:.8f}",
            f"SSE              : {res['sse']:.8f}",
            f"MSE              : {res['mse']:.8f}",
            f"RMSE             : {res['rmse']:.8f}",
            f"MAE              : {res['mae']:.8f}",
            f"R^2 Score        : {r2_str}",
            "\n  i  |      x_i     |   y_actual   |  y_predicted |   Residual (y - y_hat)",
            "-" * 76,
        ]
        for idx, (x, y, yp, err) in enumerate(zip(x_vals, y_vals, res["y_pred"], res["residuals"]), start=1):
            lines.append(f"{idx:4d} | {x:12.6f} | {y:12.6f} | {yp:12.6f} | {err:18.6f}")
        return "\n".join(lines)

    def _format_linear_system_result(self, res):
        sol_str = ", ".join(f"x{i+1} = {val:.8f}" for i, val in enumerate(res["solution"]))
        lines = [
            f"=== {res['method']} Iterative Method ===",
            f"Solution Vector  : [{sol_str}]",
            f"Iterations       : {res['iterations']}",
            f"Final Abs Error  : {self._fmt_err(res['abs_error'])}",
            f"Final Rel Error  : {self._fmt_err(res['rel_error'])}",
            f"Diagonally Dom.  : {'Yes' if res['diagonally_dominant'] else 'No (convergence not guaranteed)'}",
        ]
        if "warning" in res:
            lines.append(f"Warning          : {res['warning']}")
        lines.append("\nIter |   Abs Error  |   Rel Error  | Current Approximation Vector x^(k)")
        lines.append("-" * 85)
        for s in res["steps"]:
            vec_str = "[" + ", ".join(f"{v:.6f}" for v in s["x"]) + "]"
            lines.append(
                f"{s['iter']:4d} | {self._fmt_err(s['abs_err']):>12s} | {self._fmt_err(s['rel_err']):>12s} | {vec_str}"
            )
        return "\n".join(lines)


if __name__ == "__main__":
    root = tk.Tk()
    app = NumericalMethodsApp(root)
    root.mainloop()