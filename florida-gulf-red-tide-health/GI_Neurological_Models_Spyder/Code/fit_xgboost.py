"""Retrospective Poisson XGBoost with a population-time offset."""

import json

import numpy as np
import pandas as pd

from red_tide_tables import BLOOM, COUNTY, KEY, POP, TIME, Y, ZIP, log_time


VALIDATION_YEARS = (2017, 2018, 2019, 2020, 2021)
GRID = (
    {"max_depth": 2, "min_child_weight": 8, "eta": .05, "rounds": 250},
    {"max_depth": 3, "min_child_weight": 12, "eta": .05, "rounds": 350},
    {"max_depth": 4, "min_child_weight": 20, "eta": .04, "rounds": 400},
)
SEED = 20261129
DEMO = ["pct_age65", "pct_female", "pct_hispanic", "pct_poverty"]


def encoded(train, predict, features):
    train_matrix, predict_matrix = [], []
    layout = {}
    for name in features:
        if name in {COUNTY, "coastal_zone", "quarter"}:
            levels = sorted(train[name].dropna().astype(str).unique())
            layout[name] = levels
            train_matrix.extend(train[name].astype(str).eq(k).to_numpy() for k in levels)
            predict_matrix.extend(predict[name].astype(str).eq(k).to_numpy() for k in levels)
        else:
            layout[name] = None
            train_matrix.append(train[name].to_numpy())
            predict_matrix.append(predict[name].to_numpy())
    return (np.column_stack(train_matrix).astype(np.float32),
            np.column_stack(predict_matrix).astype(np.float32), layout)


def matrices(train, predict, features, threads):
    import xgboost as xgb

    x_train, x_test, layout = encoded(train, predict, features)
    train_mat = xgb.DMatrix(x_train, label=train[Y].to_numpy(), base_margin=log_time(train),
                            missing=np.nan, nthread=threads)
    eval_mat = xgb.DMatrix(x_test, base_margin=log_time(predict), missing=np.nan, nthread=threads)
    return train_mat, eval_mat, layout


def train_booster(matrix, configuration, threads):
    import xgboost as xgb

    params = dict(configuration)
    rounds = params.pop("rounds")
    params.update(objective="count:poisson", tree_method="hist", device="cpu",
                  eval_metric="poisson-nloglik", seed=SEED, nthread=threads,
                  subsample=.9, colsample_bytree=.9)
    return xgb.train(params, matrix, num_boost_round=rounds)


def poisson_deviance(y, prediction):
    from scipy.special import xlogy

    y = np.asarray(y, dtype=float)
    estimate = np.maximum(np.asarray(prediction, dtype=float), 1e-8)
    return 2 * (xlogy(y, y / estimate) - y + estimate)


def season_counts(train, test):
    scaled = test[[ZIP, COUNTY, "quarter", POP]].copy()
    for name, fields in (("zip_rate", [ZIP, "quarter"]), ("county_rate", [COUNTY, "quarter"]),
                         ("quarter_rate", ["quarter"])):
        totals = train.groupby(fields)[[Y, POP]].sum()
        rates = (totals[Y] / totals[POP]).rename(name).reset_index()
        scaled = scaled.merge(rates, on=fields, how="left", validate="many_to_one")
    rate = scaled.zip_rate.fillna(scaled.county_rate).fillna(scaled.quarter_rate)
    rate = rate.fillna(train[Y].sum() / train[POP].sum())
    return np.maximum(rate.to_numpy() * scaled[POP].to_numpy(), 1e-8)


def metrics(rows):
    truth, predicted = rows[Y].to_numpy(), rows.predicted.to_numpy()
    error = truth - predicted
    return {"n": len(rows), "mae": np.mean(np.abs(error)), "rmse": np.sqrt(np.mean(error ** 2)),
            "mean_poisson_deviance": np.mean(poisson_deviance(truth, predicted)),
            "observed_to_predicted": truth.sum() / predicted.sum()}


def annual_tuning(development, features, label, threads):
    prepared = []
    for year in VALIDATION_YEARS:
        history = development.loc[development.year.lt(year)]
        validation = development.loc[development.year.eq(year)]
        if len(history) < 30 or history[Y].sum() <= 0 or validation.empty:
            continue
        train, test, _ = matrices(history, validation, features, threads)
        prepared.append((year, train, test, validation[Y].to_numpy()))
    if len(prepared) < 2:
        raise ValueError(f"{label}: need at least two usable rolling validation years.")
    scores = []
    for candidate, par in enumerate(GRID):
        for year, train, test, y in prepared:
            predicted = train_booster(train, par, threads).predict(test)
            deviance = float(np.mean(poisson_deviance(y, predicted)))
            if not np.isfinite(deviance):
                raise ValueError(f"{label}: nonfinite validation deviance.")
            scores.append({"candidate": candidate, "validation_year": year, "deviance": deviance})
    tuning = pd.DataFrame(scores)
    best = int(tuning.groupby("candidate").deviance.mean().idxmin())
    return GRID[best], tuning.assign(model=label, chosen=tuning.candidate.eq(best))


def fit_comparison(development, test, out, threads, numeric_fields):
    calendar = ["time", "quarter", COUNTY, "pandemic"]
    if "coastal_zone" in development:
        calendar.append("coastal_zone")
    baseline = calendar + [c for c in DEMO if c in development and development[c].notna().any()]
    indicators = {"bloom_sample_days", "bloom_paired_days", "onshore_wind_ms"}
    environment = baseline + [c for c in numeric_fields if c not in {BLOOM, "bloom_onshore", *DEMO}
                              and c in development and (c in indicators or development[c].notna().any())]
    sets = {"baseline": baseline, "environment": environment,
            "environment_plus_bloom": environment + [BLOOM, "bloom_onshore"]}
    keys = [*KEY, COUNTY, Y] + (["coastal_zone"] if "coastal_zone" in test else [])
    rows = [test[keys].assign(model="seasonal_rate", predicted=season_counts(development, test))]
    tuning = []
    for name, features in sets.items():
        print("Tuning", name, flush=True)
        configuration, summary = annual_tuning(development, features, name, threads)
        a, b, layout = matrices(development, test, features, threads)
        model = train_booster(a, configuration, threads)
        predicted = model.predict(b)
        if not np.isfinite(predicted).all():
            raise ValueError(f"{name} produced nonfinite predictions.")
        model.save_model(out / f"{name}.json")
        (out / f"{name}_encoding.json").write_text(json.dumps(
            {"columns_in_order": features, "levels": layout, "parameters": configuration,
             "base_margin": "log(quarter_person_years_estimate / 1000)"}, indent=2),
            encoding="utf-8")
        tuning.append(summary.assign(scenario="temporal"))
        rows.append(test[keys].assign(model=name, predicted=np.maximum(predicted, 1e-8)))
    return pd.concat(rows, ignore_index=True), pd.concat(tuning, ignore_index=True)


def write_prediction_outputs(out, pooled, tuning, status, write_predictions):
    tuning.to_csv(out / "rolling_validation.csv", index=False)
    pd.DataFrame(status).to_csv(out / "prediction_status.csv", index=False)
    metrics_rows = []
    for dimensions in ([], ["year"], ["coastal_zone"]):
        if any(c not in pooled for c in dimensions):
            continue
        group = ["scenario", "model", *dimensions]
        for values, rows in pooled.groupby(group):
            metrics_rows.append({**dict(zip(group, values)), **metrics(rows)})
    pd.DataFrame(metrics_rows).to_csv(out / "heldout_metrics.csv", index=False)
    calibration = []
    improvements = []
    for scenario, rows in pooled.groupby("scenario"):
        for name, data in rows.groupby("model"):
            bins = pd.qcut(data.predicted, 10, labels=False, duplicates="drop")
            bins = bins.fillna(0)
            for k, band in data.groupby(bins):
                calibration.append({"scenario": scenario, "model": name, "bin": int(k)+1,
                                    "n": len(band), "mean_observed": band[Y].mean(),
                                    "mean_predicted": band.predicted.mean()})
        paired = rows.loc[rows.model.isin(["environment", "environment_plus_bloom"])].pivot(
            index=KEY + [Y], columns="model", values="predicted").reset_index()
        if len(paired) * 2 != rows.model.isin(["environment", "environment_plus_bloom"]).sum() or (
            paired[["environment", "environment_plus_bloom"]].isna().any().any()
        ):
            raise ValueError(f"{scenario}: environmental models did not predict identical held-out observations.")
        after = paired.environment_plus_bloom.to_numpy()
        before = paired.environment.to_numpy()
        y = paired[Y].to_numpy()
        improvements.append({"scenario": scenario, "identical_test_rows": len(paired),
                             "mae_difference": np.mean(np.abs(after-y) - np.abs(before-y)),
                             "deviance_difference": np.mean(poisson_deviance(y, after)
                                                            - poisson_deviance(y, before))})
    pd.DataFrame(improvements).to_csv(out / "bloom_added_predictive_value.csv", index=False)
    pd.DataFrame(calibration).to_csv(out / "heldout_calibration.csv", index=False)
    if write_predictions:
        pooled.to_csv(out / "heldout_predictions.csv", index=False)


def fit_models(frame, out, threads, numeric_fields, write_predictions=False):
    development = frame.loc[frame.year.le(2021)].copy()
    test = frame.loc[frame.year.ge(2022)].copy()
    if len(development) < 50 or test[TIME].drop_duplicates().shape[0] != 8:
        raise ValueError("Expected development data and eligible observations in all eight 2022–2023 test quarters.")
    if development[Y].sum() <= 0:
        raise ValueError("No selected records in development data.")
    predicted, tuning = fit_comparison(development, test, out, threads, numeric_fields)
    status = [{"scenario": "temporal", "status": "ok", "test_rows": len(test)}]
    write_prediction_outputs(out, predicted.assign(scenario="temporal"), tuning, status, write_predictions)
