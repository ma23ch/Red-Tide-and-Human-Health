"""Negative-binomial distributed lag nonlinear model and sensitivities."""

import numpy as np
import pandas as pd

from red_tide_tables import COUNTY, Y, ZIP, log_time


def spline(values, name):
    from patsy import build_design_matrices, dmatrix

    vals = np.asarray(values, dtype=float)
    if np.unique(vals).size < 5:
        raise ValueError(f"Insufficient unique {name} values for a 3-df natural cubic spline.")
    basis = dmatrix("cr(x, df=3, constraints='center') - 1", {"x": vals})

    def evaluate(x):
        return np.asarray(build_design_matrices([basis.design_info], {"x": np.asarray(x)})[0])

    return evaluate


def columns(prefix, matrix, rows):
    return pd.DataFrame(matrix, index=rows, columns=[prefix + str(i + 1) for i in range(matrix.shape[1])])


def design(frame, basis, kind, adjusters, wind=False):
    x = pd.DataFrame({"intercept": 1.0, "temp_c": frame.temp_c,
                      "precip_100mm": frame.precip_mm / 100.0}, index=frame.index)
    if frame.pandemic.nunique() > 1:
        x["pandemic"] = frame.pandemic
    for col in adjusters:
        x[col] = frame[col]
    effects = pd.get_dummies(frame[[ZIP, "quarter"]].astype(str), drop_first=True, dtype=float)
    time = columns("time_", spline(frame.time, "time")(frame.time), frame.index)
    x = pd.concat([x, effects, time], axis=1)
    if kind == "linear":
        x["lag0_linear"] = frame.lag0
        x["lag1_linear"] = frame.lag1
    else:
        x = pd.concat([x, columns("lag0_", basis(frame.lag0), frame.index)], axis=1)
        if kind != "same_q":
            x = pd.concat([x, columns("lag1_", basis(frame.lag1), frame.index)], axis=1)
    if wind:
        centered = frame.onshore_wind_ms - frame.onshore_wind_ms.median()
        x["wind_centered"] = centered
        for col in (c for c in x if c.startswith("lag0_")):
            x["wind_x_" + col] = x[col] * centered
    return x


def fit_model(frame, x, poisson_only):
    import statsmodels.api as sm

    y = frame[Y]
    off = log_time(frame)
    if len(frame) <= x.shape[1] + 5 or np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
        raise ValueError("The lag and adjustment design is rank deficient or has too few observations.")
    groups = frame[COUNTY].nunique()
    if groups < 5:
        raise ValueError("At least five observed counties are required for approximate county-clustered inference.")
    poisson = sm.GLM(y, x, family=sm.families.Poisson(), offset=off)
    cov = {"cov_type": "cluster", "cov_kwds": {"groups": frame[COUNTY].to_numpy()}}
    if poisson_only:
        fitted = poisson.fit(maxiter=200, **cov)
        alpha = np.nan
    else:
        initial = poisson.fit(maxiter=200)
        if not initial.converged or not np.isfinite(initial.fittedvalues).all():
            raise ValueError("Poisson initialization did not converge.")
        mu = initial.fittedvalues.to_numpy()
        alpha = max(1e-6, float(np.sum((y.to_numpy() - mu) ** 2 - mu) / np.sum(mu ** 2)))
        fitted = sm.GLM(y, x, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(
            maxiter=200, **cov)
    if not fitted.converged or not np.isfinite(fitted.params).all():
        raise ValueError("Count-model fitting failed to converge.")
    return fitted, alpha


def rr_curve(fitted, frame, basis, kind, grid, reference, wind=None):
    from scipy.stats import t

    names = list(fitted.params.index)
    delta = (np.asarray(grid) - reference)[:, None] if kind == "linear" else (
        basis(grid) - basis([reference]))
    quantile = t.ppf(0.975, frame[COUNTY].nunique() - 1)
    covariance = fitted.cov_params().to_numpy()
    outputs = []
    lag_terms = ("lag0",) if kind == "same_q" or wind is not None else ("lag0", "lag1", "joint")
    for term in lag_terms:
        weights = np.zeros((len(grid), len(names)))
        targets = ("lag0", "lag1") if term == "joint" else (term,)
        for lag in targets:
            labels = [lag + "_linear"] if kind == "linear" else [lag + "_" + str(i + 1)
                                                                  for i in range(delta.shape[1])]
            weights[:, [names.index(n) for n in labels]] = delta
            if wind is not None:
                weights[:, [names.index("wind_x_" + n) for n in labels]] = (
                    delta * (wind - frame.onshore_wind_ms.median()))
        eta = weights @ fitted.params.to_numpy()
        variance = np.einsum("ij,jk,ik->i", weights, covariance, weights)
        if not np.isfinite(variance).all() or (variance < -1e-9).any():
            raise ValueError("The clustered covariance is not valid for these contrasts.")
        err = quantile * np.sqrt(np.maximum(variance, 0))
        with np.errstate(over="ignore", under="ignore"):
            estimates = [np.exp(v) for v in (eta, eta - err, eta + err)]
        if not np.isfinite(estimates).all() or np.min(estimates) <= 0:
            raise ValueError("Estimated rate ratios or interval bounds are out of range.")
        outputs.append(pd.DataFrame({"contrast": term, "bloom_log": grid, "reference_log": reference,
                                     "rr": estimates[0], "ci95_low": estimates[1], "ci95_high": estimates[2],
                                     "onshore_wind_ms": np.nan if wind is None else wind}))
    return pd.concat(outputs, ignore_index=True)


def choose_concentrations(reference, frame):
    lower = max(frame.lag0.min(), frame.lag1.min())
    upper = min(frame.lag0.max(), frame.lag1.max())
    if lower >= upper:
        raise ValueError("The two lags have no common exposure range.")
    available = reference[(reference >= lower) & (reference <= upper)]
    if len(available) < 10:
        raise ValueError("Too few outcome-independent concentrations within common support.")
    ref, hi = np.quantile(available, [.25, .75])
    if hi <= ref:
        positive = available[available > ref]
        if not len(positive):
            raise ValueError("The reference and higher concentrations cannot be distinguished.")
        hi = np.median(positive)
    low_grid, high_grid = np.quantile(available, [.10, .90])
    grid = np.unique(np.r_[np.linspace(min(ref, low_grid), max(hi, high_grid), 81), ref, hi])
    return float(ref), float(hi), grid


def fit_models(frame, reference_pool, out, threads, adjusters):
    from threadpoolctl import threadpool_limits

    has_events = frame.groupby(ZIP)[Y].transform("sum").gt(0)
    dropped = frame.loc[~has_events]
    pd.DataFrame([{"all_zero_zip_rows": len(dropped), "all_zero_zips": dropped[ZIP].nunique()}]).to_csv(
        out / "dlnm_zero_event_zip_audit.csv", index=False)
    frame = frame.loc[has_events].copy()
    frame[Y] = frame[Y].astype(float)
    # Keep the two lag spline bases identical before assigning separate lag coefficients.
    basis = spline(frame[["lag0", "lag1"]].to_numpy().ravel(), "bloom")
    ref, high, grid = choose_concentrations(reference_pool, frame)
    support = frame[["lag0", "lag1"]].describe(percentiles=[.1, .25, .5, .75, .9])
    support.to_csv(out / "lag_exposure_support.csv")
    frame[["lag0", "lag1"]].corr().to_csv(out / "lag_correlation.csv")
    support_counts = {
        "reference_log": ref, "higher_log": high,
        "both_at_or_below_reference": int((frame.lag0.le(ref) & frame.lag1.le(ref)).sum()),
        "both_at_or_above_higher": int((frame.lag0.ge(high) & frame.lag1.ge(high)).sum()),
    }
    pd.DataFrame([support_counts]).to_csv(out / "joint_lag_support.csv", index=False)
    specs = [
        ("negative_binomial_dlnm", "dlnm", False),
        ("same_quarter_spline", "same_q", False),
        ("two_lag_linear", "linear", False),
        ("poisson_quasi_likelihood_dlnm", "dlnm", True),
    ]
    rows = []
    curves = []
    with threadpool_limits(limits=threads, user_api="blas"):
        for label, kind, is_poisson in specs:
            print("Fitting", label, flush=True)
            try:
                x = design(frame, basis, kind, adjusters)
                fit, alpha = fit_model(frame, x, is_poisson)
                result = rr_curve(fit, frame, basis, kind, grid, ref).assign(model=label)
                curves.append(result)
                rows.append({"model": label, "status": "ok", "n": len(frame), "nb2_alpha": alpha,
                             "pearson_per_df": fit.pearson_chi2 / fit.df_resid})
                if label == "negative_binomial_dlnm":
                    resid = frame[[ZIP, COUNTY, "year", "quarter", "time"]].copy()
                    resid["pearson"] = fit.resid_pearson
                    prev = resid[[ZIP, "time", "pearson"]].assign(time=lambda data: data.time + 1)
                    adjacent = resid.merge(prev, on=[ZIP, "time"], suffixes=("", "_previous"))
                    (resid.groupby([COUNTY, "year"]).pearson.agg(["size", "mean"])
                     .to_csv(out / "county_year_residuals.csv"))
                    (adjacent[["pearson", "pearson_previous"]].corr()
                     .to_csv(out / "adjacent_quarter_residual_correlation.csv"))
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append({"model": label, "status": str(exc), "n": len(frame)})
        if "onshore_wind_ms" in frame:
            label = "wind_modifier_lag0"
            sub = frame.dropna(subset=["onshore_wind_ms"]).copy()
            try:
                if len(sub) < 50 or sub.onshore_wind_ms.nunique() < 5:
                    raise ValueError("Too few rows with varying onshore wind.")
                low, high_wind = sub.onshore_wind_ms.quantile([.25, .75])
                if low >= high_wind:
                    raise ValueError("The wind quartiles coincide.")
                support_low = sub.loc[sub.onshore_wind_ms.le(sub.onshore_wind_ms.median()), "lag0"]
                support_high = sub.loc[sub.onshore_wind_ms.gt(sub.onshore_wind_ms.median()), "lag0"]
                common = grid[(grid >= max(support_low.min(), support_high.min()))
                              & (grid <= min(support_low.max(), support_high.max()))]
                if not np.isin(ref, common) or len(common) < 2:
                    raise ValueError("Insufficient common bloom support across wind strata.")
                fit, alpha = fit_model(sub, design(sub, basis, "dlnm", adjusters, wind=True), False)
                for level in (low, high_wind):
                    curves.append(rr_curve(fit, sub, basis, "dlnm", common, ref, wind=level).assign(model=label))
                rows.append({"model": label, "status": "ok", "n": len(sub), "nb2_alpha": alpha})
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append({"model": label, "status": str(exc), "n": len(sub)})
    pd.DataFrame(rows).to_csv(out / "model_fit_status.csv", index=False)
    if curves:
        results = pd.concat(curves, ignore_index=True)
        results.to_csv(out / "rate_ratio_curves.csv", index=False)
        results.loc[results.bloom_log.eq(high)].to_csv(out / "rate_ratio_contrasts.csv", index=False)
    if rows[0]["status"] != "ok":
        raise RuntimeError("Primary DLNM failed. See model_fit_status.csv.")
