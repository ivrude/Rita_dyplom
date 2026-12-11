"""Важкохвостий розподіл степенів: дискретний степеневий закон за Clauset, Shalizi, Newman (2009).

p(k) = k^(-γ) / ζ(γ, k_min), k ≥ k_min. γ — метод максимальної правдоподібності; k_min —
мінімум KS-відстані між хвостом даних і підгонкою; критерій згоди — напівпараметричний
бутстреп; альтернативи — експоненційний, логнормальний (обидва дискретні) і степеневий
закон із відсіканням; порівняння — тест відношення правдоподібностей (Вуонга для
невкладених моделей, χ²(1) для вкладеної моделі з відсіканням).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special, stats

GAMMA_BOUNDS = (1.0001, 8.0)
P_THRESHOLD = 0.1          # поріг для p-значень (як у Clauset et al. і Broido, Clauset)
ALTERNATIVES = ("exponential", "lognormal", "truncated_power_law")


@dataclass(frozen=True)
class PowerLawFit:
    gamma: float
    k_min: int
    n_tail: int
    n: int
    ks: float
    gamma_se: float

    @property
    def gamma_ci(self) -> tuple[float, float]:
        return (self.gamma - 1.96 * self.gamma_se, self.gamma + 1.96 * self.gamma_se)


@dataclass(frozen=True)
class Comparison:
    """R > 0 — степеневий закон кращий за альтернативу, R < 0 — гірший; p — значущість знака R."""

    alternative: str
    R: float
    p: float
    params: dict[str, float] = field(default_factory=dict)


def _nll(gamma: float, sum_log: float, n: float, k_min: int) -> float:
    return gamma * sum_log + n * np.log(special.zeta(gamma, k_min))


def _fit_gamma(sum_log: float, n: float, k_min: int) -> tuple[float, float]:
    """ОМП γ і стандартна похибка (з другої похідної лог-правдоподібності)."""
    res = optimize.minimize_scalar(
        _nll, bounds=GAMMA_BOUNDS, args=(sum_log, n, k_min), method="bounded",
        options={"xatol": 1e-6},
    )
    g = float(res.x)
    h = 1e-4
    lo = max(GAMMA_BOUNDS[0], g - h)
    hi = lo + 2 * h
    mid = (lo + hi) / 2
    d2 = (_nll(hi, sum_log, n, k_min) - 2 * _nll(mid, sum_log, n, k_min)
          + _nll(lo, sum_log, n, k_min)) / h**2
    se = float(1.0 / np.sqrt(d2)) if d2 > 0 else float("nan")
    return g, se


def _ks_tail(
    tail_sorted: np.ndarray, gamma: float, k_min: int, w: np.ndarray | None = None
) -> float:
    """KS між емпіричною (за потреби зваженою) і модельною CDF хвоста."""
    vals, inv = np.unique(tail_sorted, return_inverse=True)
    counts = np.bincount(inv, weights=w, minlength=len(vals))
    emp = np.cumsum(counts) / counts.sum()
    model = 1.0 - special.zeta(gamma, vals + 1) / special.zeta(gamma, k_min)
    emp_left = np.concatenate(([0.0], emp[:-1]))
    model_left = 1.0 - special.zeta(gamma, vals) / special.zeta(gamma, k_min)
    return float(max(np.max(np.abs(emp - model)), np.max(np.abs(emp_left - model_left))))


def fit_power_law(
    data: np.ndarray, k_min: int | None = None, min_tail: int = 50, max_candidates: int = 100,
    weights: np.ndarray | None = None,
) -> PowerLawFit:
    """Підгонка дискретного степеневого закону; k_min підбирається, якщо не задано.

    Кандидати k_min — спостережені значення, для яких у хвості ≥ min_tail точок
    (не більше max_candidates, рівномірно за рангом). weights — ваги спостережень
    (напр. 1/π_i для вибірки): зважена псевдоправдоподібність і зважена KS; ваги
    нормуються до середнього 1, тож похибка γ відповідає кількості точок.
    """
    x = np.asarray(data, dtype=np.int64)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    keep = x >= 1
    x, w = x[keep], w[keep]
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    n = len(x)
    if n == 0:
        return PowerLawFit(float("nan"), 0, 0, 0, float("nan"), float("nan"))
    w = w / w.mean()
    logs = np.log(x) * w
    suffix = np.concatenate((np.cumsum(logs[::-1])[::-1], [0.0]))   # Σ w·log x від i
    wsuf = np.concatenate((np.cumsum(w[::-1])[::-1], [0.0]))        # Σ w від i
    if k_min is not None:
        cands = np.array([k_min])
    else:
        vals = np.unique(x)
        n_tail_at = n - np.searchsorted(x, vals, side="left")
        cands = vals[n_tail_at >= min(min_tail, n)]
        if len(cands) == 0:
            cands = vals[:1]
        if len(cands) > max_candidates:
            cands = cands[np.unique(np.linspace(0, len(cands) - 1, max_candidates).astype(int))]
    best: PowerLawFit | None = None
    for km in cands:
        i = int(np.searchsorted(x, km, side="left"))
        nt = n - i
        if nt < 2:
            continue
        g, se = _fit_gamma(float(suffix[i]), float(wsuf[i]), int(km))
        ks = _ks_tail(x[i:], g, int(km), None if weights is None else w[i:])
        if best is None or ks < best.ks:
            best = PowerLawFit(g, int(km), nt, n, ks, se)
    if best is None:
        return PowerLawFit(float("nan"), int(cands[0]), 0, n, float("nan"), float("nan"))
    return best


def sample_power_law(
    rng: np.random.Generator, gamma: float, k_min: int, size: int
) -> np.ndarray:
    """Наближене дискретне генерування (Clauset et al., 2009, дод. D, формула D.6)."""
    u = rng.random(size)
    return np.floor((k_min - 0.5) * (1.0 - u) ** (-1.0 / (gamma - 1.0)) + 0.5).astype(np.int64)


def gof_pvalue(
    data: np.ndarray, fit: PowerLawFit, n_boot: int = 100, seed: int = 0,
    min_tail: int = 50, max_candidates: int = 50,
) -> float:
    """Напівпараметричний бутстреп: частка синтетичних наборів із KS ≥ KS даних."""
    if not np.isfinite(fit.ks) or n_boot <= 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    x = np.asarray(data, dtype=np.int64)
    x = x[x >= 1]
    body = x[x < fit.k_min]
    p_tail = fit.n_tail / fit.n
    hits = 0
    for _ in range(n_boot):
        nt = int(rng.binomial(fit.n, p_tail)) if len(body) else fit.n
        synth = np.concatenate((
            sample_power_law(rng, fit.gamma, fit.k_min, nt),
            rng.choice(body, size=fit.n - nt) if len(body) else np.zeros(0, dtype=np.int64),
        ))
        f = fit_power_law(synth, min_tail=min_tail, max_candidates=max_candidates)
        if f.ks >= fit.ks:
            hits += 1
    return hits / n_boot


# --- Альтернативні розподіли на хвості k ≥ k_min (поточкові лог-ймовірності) ---

def _logp_power_law(tail: np.ndarray, gamma: float, k_min: int) -> np.ndarray:
    return -gamma * np.log(tail) - np.log(special.zeta(gamma, k_min))


def _logp_exponential(tail: np.ndarray, k_min: int) -> tuple[np.ndarray, dict[str, float]]:
    excess = float(np.mean(tail)) - k_min
    lam = np.log1p(1.0 / excess) if excess > 0 else 50.0
    return np.log(-np.expm1(-lam)) - lam * (tail - k_min), {"lambda": float(lam)}


def _log_interval(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """log(Φ(b) − Φ(a)) для a < b, стійко на обох хвостах нормального розподілу."""
    right = a > 0
    out = np.empty_like(a, dtype=np.float64)
    la, lb = stats.norm.logsf(a[right]), stats.norm.logsf(b[right])
    out[right] = la + np.log(-np.expm1(np.minimum(lb - la, -1e-300)))
    la, lb = stats.norm.logcdf(a[~right]), stats.norm.logcdf(b[~right])
    out[~right] = lb + np.log(-np.expm1(np.minimum(la - lb, -1e-300)))
    return out


def _lognormal_logp(tail: np.ndarray, k_min: int, mu: float, sigma: float) -> np.ndarray:
    a = (np.log(tail - 0.5) - mu) / sigma
    b = (np.log(tail + 0.5) - mu) / sigma
    norm = stats.norm.logsf((np.log(k_min - 0.5) - mu) / sigma)
    return _log_interval(a, b) - norm


def _logp_lognormal(tail: np.ndarray, k_min: int) -> tuple[np.ndarray, dict[str, float]]:
    logs = np.log(tail)
    x0 = np.array([logs.mean(), np.log(max(logs.std(), 0.1))])

    def nll(theta: np.ndarray) -> float:
        v = -np.sum(_lognormal_logp(tail, k_min, theta[0], np.exp(theta[1])))
        return float(v) if np.isfinite(v) else 1e300

    res = optimize.minimize(nll, x0, method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
    mu, sigma = float(res.x[0]), float(np.exp(res.x[1]))
    return _lognormal_logp(tail, k_min, mu, sigma), {"mu": mu, "sigma": sigma}


_TPL_EXACT = 2000      # скільки перших доданків нормування рахувати точно
_TPL_GRID = 800        # вузлів квадратури для решти суми


def _tpl_log_norm(alpha: float, lam: float, k_min: int) -> float:
    """log Σ_{k ≥ k_min} k^(−α) e^(−λk).

    Перші _TPL_EXACT доданків — точно; решта — інтегралом від K + 1/2 (правило середньої
    точки) по логарифмічній сітці до x, де e^(−λx) стає нехтовним.
    """
    k_end = k_min + _TPL_EXACT
    k = np.arange(k_min, k_end, dtype=np.float64)
    head = -alpha * np.log(k) - lam * k
    x0 = k_end - 0.5
    x1 = max(x0 * 1.01, 60.0 / lam)
    t = np.linspace(np.log(x0), np.log(x1), _TPL_GRID)
    x = np.exp(t)
    f = (1.0 - alpha) * t - lam * x                 # log(x^(1−α) e^(−λx)), dx = x dt
    dt = t[1] - t[0]
    w = np.full(_TPL_GRID, np.log(dt))
    w[[0, -1]] += np.log(0.5)                       # трапеції
    return float(special.logsumexp(np.concatenate((head, f + w))))


def _logp_truncated(
    tail: np.ndarray, k_min: int, gamma0: float
) -> tuple[np.ndarray, dict[str, float]]:
    logs = np.log(tail)
    s_log, s_k, n = float(logs.sum()), float(tail.sum()), len(tail)

    def nll(theta: np.ndarray) -> float:
        alpha, lam = theta[0], np.exp(theta[1])
        v = alpha * s_log + lam * s_k + n * _tpl_log_norm(alpha, lam, k_min)
        return float(v) if np.isfinite(v) else 1e300

    x0 = np.array([gamma0, np.log(1.0 / (10.0 * max(float(tail.max()), 1.0)))])
    res = optimize.minimize(nll, x0, method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
    alpha, lam = float(res.x[0]), float(np.exp(res.x[1]))
    logp = -alpha * logs - lam * tail - _tpl_log_norm(alpha, lam, k_min)
    return logp, {"alpha": alpha, "lambda": lam}


def compare_alternatives(data: np.ndarray, fit: PowerLawFit) -> dict[str, Comparison]:
    """Тести відношення правдоподібностей степеневого закону проти альтернатив."""
    x = np.asarray(data, dtype=np.int64)
    tail = x[x >= fit.k_min].astype(np.float64)
    out: dict[str, Comparison] = {}
    if len(tail) < 2 or not np.isfinite(fit.gamma):
        return {a: Comparison(a, float("nan"), float("nan")) for a in ALTERNATIVES}
    lp = _logp_power_law(tail, fit.gamma, fit.k_min)
    for name in ALTERNATIVES:
        if name == "exponential":
            la, params = _logp_exponential(tail, fit.k_min)
        elif name == "lognormal":
            la, params = _logp_lognormal(tail, fit.k_min)
        else:
            la, params = _logp_truncated(tail, fit.k_min, fit.gamma)
        diff = lp - la
        R = float(diff.sum())
        if name == "truncated_power_law":
            # Вкладена модель (λ → 0): 2·(ℓ_alt − ℓ_pl) ~ χ²(1)
            R = min(R, 0.0)
            p = float(stats.chi2.sf(-2.0 * R, df=1)) if R < 0 else 1.0
        else:
            sd = float(diff.std())
            p = float(special.erfc(abs(R) / (sd * np.sqrt(2 * len(diff))))) if sd > 0 else 1.0
        out[name] = Comparison(name, R, p, params)
    return out


def heavy_tail_verdicts(
    p_gof: float, comps: dict[str, Comparison], threshold: float = P_THRESHOLD
) -> tuple[str, str]:
    """Висновки (важкий хвіст, строгий степеневий закон): accepted / rejected / inconclusive.

    Важкий хвіст (ширша властивість розподілу): степеневий закон значуще кращий за
    експоненційний — accepted; значуще гірший — rejected; інакше inconclusive.
    Строгий степеневий закон (конкретна модель): p_gof < threshold — rejected; accepted лише
    якщо p_gof ≥ threshold, важкий хвіст accepted і жодна альтернатива не значуще краща;
    інакше inconclusive (p_gof ≥ threshold саме по собі — «модель не відхилено», а не
    підтвердження).
    """
    exp = comps.get("exponential")
    if exp is None or not np.isfinite(exp.R):
        heavy = "inconclusive"
    elif exp.p < threshold:
        heavy = "accepted" if exp.R > 0 else "rejected"
    else:
        heavy = "inconclusive"
    if not np.isfinite(p_gof):
        sf = "inconclusive"
    elif p_gof < threshold:
        sf = "rejected"
    elif heavy != "accepted" or any(c.R < 0 and c.p < threshold for c in comps.values() if np.isfinite(c.R)):
        sf = "inconclusive"
    else:
        sf = "accepted"
    return heavy, sf
