"""Pure-Python OLS linear, polynomial, exponential, logarithmic and power-law fitting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple


class FitError(ValueError):
    """Raised on invalid input data, domain violations or singular design matrices."""


@dataclass(frozen=True)
class FitResult:
    model: str
    equation: str
    params: Dict[str, float]
    r_squared: float
    rmse: float
    mae: float
    count: int

    def predict(self, x: float) -> float:
        if self.model == "linear":
            return self.params["slope"] * x + self.params["intercept"]
        if self.model.startswith("poly"):
            # c0 + c1*x + c2*x^2 + ...
            deg = len(self.params) - 1
            return sum(self.params[f"c{k}"] * (x**k) for k in range(deg + 1))
        if self.model == "exp":
            return self.params["a"] * math.exp(self.params["b"] * x)
        if self.model == "log":
            if x <= 0:
                raise FitError(f"Logarithmic prediction requires x > 0 (got {x})")
            return self.params["a"] + self.params["b"] * math.log(x)
        if self.model == "power":
            if x <= 0:
                raise FitError(f"Power-law prediction requires x > 0 (got {x})")
            return self.params["a"] * (x ** self.params["b"])
        raise FitError(f"Unknown model '{self.model}'")

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "equation": self.equation,
            "params": self.params,
            "r_squared": self.r_squared,
            "rmse": self.rmse,
            "mae": self.mae,
            "count": self.count,
        }


def _solve_system(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    aug = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            raise FitError("Singular normal equations (insufficiently distinct x values)")
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(col + 1, n):
            f = aug[r][col] / aug[col][col]
            for j in range(col, n + 1):
                aug[r][j] -= f * aug[col][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / aug[i][i]
    return x


def _ols_poly(xs: Sequence[float], ys: Sequence[float], degree: int) -> List[float]:
    """Solve normal equations (X^T X) c = X^T y for c0 + c1*x + ... + cd*x^d."""
    n = len(xs)
    if degree < 1:
        raise FitError("Polynomial degree must be >= 1")
    if n <= degree:
        raise FitError(f"Need at least {degree + 1} points for degree-{degree} fit (got {n})")
    m = degree + 1
    # Precompute power sums
    s_pow = [sum(x**p for x in xs) for p in range(2 * degree + 1)]
    ata = [[s_pow[i + j] for j in range(m)] for i in range(m)]
    aty = [sum((x**i) * y for x, y in zip(xs, ys)) for i in range(m)]
    return _solve_system(ata, aty)


def _metrics(ys: Sequence[float], preds: Sequence[float]) -> Tuple[float, float, float]:
    n = len(ys)
    mean_y = sum(ys) / n
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 if ss_tot == 0 and ss_res < 1e-12 else (0.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot)
    rmse = math.sqrt(ss_res / n)
    mae = sum(abs(y - p) for y, p in zip(ys, preds)) / n
    return r2, rmse, mae


def _fmt(v: float) -> str:
    return f"{v:.6g}"


def fit_curve(
    points: Sequence[Tuple[float, float]],
    model: str = "linear",
    *,
    degree: int = 2,
) -> FitResult:
    """Fit a regression model to (x, y) pairs."""
    if len(points) < 2:
        raise FitError(f"At least 2 (x, y) points are required (got {len(points)})")
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    kind = model.strip().lower()

    if kind == "linear":
        c0, c1 = _ols_poly(xs, ys, 1)
        preds = [c0 + c1 * x for x in xs]
        r2, rmse, mae = _metrics(ys, preds)
        sign = "+" if c0 >= 0 else "-"
        eq = f"y = {_fmt(c1)}*x {sign} {_fmt(abs(c0))}"
        return FitResult("linear", eq, {"slope": c1, "intercept": c0}, r2, rmse, mae, len(xs))

    if kind == "poly":
        coeffs = _ols_poly(xs, ys, degree)
        preds = [sum(coeffs[k] * (x**k) for k in range(degree + 1)) for x in xs]
        r2, rmse, mae = _metrics(ys, preds)
        terms = []
        for k in range(degree, -1, -1):
            c = coeffs[k]
            if k == 0:
                terms.append(_fmt(c))
            elif k == 1:
                terms.append(f"{_fmt(c)}*x")
            else:
                terms.append(f"{_fmt(c)}*x^{k}")
        eq = "y = " + " + ".join(terms).replace("+ -", "- ")
        params = {f"c{k}": coeffs[k] for k in range(degree + 1)}
        return FitResult(f"poly({degree})", eq, params, r2, rmse, mae, len(xs))

    if kind == "exp":
        if any(y <= 0 for y in ys):
            raise FitError("Exponential fit requires all y > 0")
        ln_y = [math.log(y) for y in ys]
        ln_a, b = _ols_poly(xs, ln_y, 1)
        a = math.exp(ln_a)
        preds = [a * math.exp(b * x) for x in xs]
        r2, rmse, mae = _metrics(ys, preds)
        eq = f"y = {_fmt(a)} * exp({_fmt(b)}*x)"
        return FitResult("exp", eq, {"a": a, "b": b}, r2, rmse, mae, len(xs))

    if kind == "log":
        if any(x <= 0 for x in xs):
            raise FitError("Logarithmic fit requires all x > 0")
        ln_x = [math.log(x) for x in xs]
        a, b = _ols_poly(ln_x, ys, 1)
        preds = [a + b * math.log(x) for x in xs]
        r2, rmse, mae = _metrics(ys, preds)
        sign = "+" if b >= 0 else "-"
        eq = f"y = {_fmt(a)} {sign} {_fmt(abs(b))}*ln(x)"
        return FitResult("log", eq, {"a": a, "b": b}, r2, rmse, mae, len(xs))

    if kind == "power":
        if any(x <= 0 for x in xs) or any(y <= 0 for y in ys):
            raise FitError("Power-law fit requires all x > 0 and y > 0")
        ln_x = [math.log(x) for x in xs]
        ln_y = [math.log(y) for y in ys]
        ln_a, b = _ols_poly(ln_x, ln_y, 1)
        a = math.exp(ln_a)
        preds = [a * (x**b) for x in xs]
        r2, rmse, mae = _metrics(ys, preds)
        eq = f"y = {_fmt(a)} * x^{_fmt(b)}"
        return FitResult("power", eq, {"a": a, "b": b}, r2, rmse, mae, len(xs))

    raise FitError(f"Unsupported model '{model}' (choose from linear, poly, exp, log, power)")


def compare_models(points: Sequence[Tuple[float, float]]) -> List[FitResult]:
    """Fit all applicable models and return them ranked by R^2 descending."""
    candidates = [
        ("linear", 1),
        ("poly", 2),
        ("poly", 3),
        ("exp", 1),
        ("log", 1),
        ("power", 1),
    ]
    results: List[FitResult] = []
    for name, deg in candidates:
        try:
            results.append(fit_curve(points, name, degree=deg))
        except FitError:
            continue
    results.sort(key=lambda r: (-r.r_squared, r.rmse))
    return results
