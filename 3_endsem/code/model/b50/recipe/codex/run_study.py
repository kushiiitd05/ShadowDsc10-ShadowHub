"""Isolated Rossmann experiments; never reads any DSC/Solari files or hidden targets.

Compare the legacy daily-cutoff recipe with 48-day historical forecast blocks.
All candidate choices/rounds are fixed; an earlier fold supplies each model's scalar
for a later fold. Later-fold optimal scalars are diagnostics, not adopted settings.
Run with the Rossmann venv. --root locates the untouched rossmann_real_run folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def rmspe(y, p):
    y, p = np.asarray(y), np.asarray(p)
    keep = y > 0
    return float(np.sqrt(np.mean(np.square(p[keep] / y[keep] - 1))))


def scalar(y, p):
    y, p = np.asarray(y), np.asarray(p)
    q = p[y > 0] / y[y > 0]
    denominator = np.square(q).sum()
    if not len(q) or denominator <= 0:
        raise ValueError('Scalar requires positive actuals and nonzero predictions')
    return float(q.sum() / denominator)


def frozen(frame, raw, origin, horizon, api):
    """One implementation for training blocks and held-out forecasts.

    Sales/Customers history is physically truncated, not merely masked afterwards.
    Scheduled covariates are bounded by the supplied forecast horizon.
    """
    hist = raw.loc[raw.Date <= origin].copy()
    out = api['add_target_lags'](frame, api['build_calendar'](hist), origin)
    out = api['add_rolling_frozen_origin'](out, api['build_calendar'](hist), origin)
    out = api['add_hist_dow_frozen_origin'](out, hist, origin)
    out = api['add_renovation_flag_frozen_origin'](out, hist, origin)
    schedule_raw = raw.loc[raw.Date <= origin + pd.Timedelta(days=horizon)]
    schedule = api['add_schedule_runlength'](schedule_raw)
    out = out.merge(schedule, on=['Store', 'Date'], how='left', validate='one_to_one')
    history_fe = api['engineer'](hist, api['store'])
    history_fe = history_fe.loc[history_fe.Open == 1]
    clusters = api['fit_store_clusters'](api['build_store_profiles'](history_fe), k=12, seed=42)
    out = api['add_store_cluster_features'](out, clusters)
    means = history_fe.assign(LogSales=np.log1p(history_fe.Sales)).groupby('Store').LogSales.mean()
    out['Store_TE'] = out.Store.map(means).fillna(np.log1p(history_fe.Sales).mean())
    out['Horizon'] = (out.Date - origin).dt.days
    assert out.Horizon.between(1, horizon).all()
    return out


def original(frame, raw, origin, api):
    """Historical recipe, including its daily-vs-frozen training mismatch."""
    fit = frame.loc[frame.Date <= origin].copy()
    hold = frame.loc[frame.Date > origin].copy()
    cal = api['build_calendar'](raw)
    fit = api['add_target_lags'](fit, cal, None)
    fit = api['add_rolling_training'](fit, cal)
    fit = api['add_hist_dow_training'](fit, raw)
    fit = api['add_renovation_flag_training'](fit, raw)
    hold = api['add_target_lags'](hold, cal, origin)
    hold = api['add_rolling_frozen_origin'](hold, cal, origin)
    hold = api['add_hist_dow_frozen_origin'](hold, raw, origin)
    hold = api['add_renovation_flag_frozen_origin'](hold, raw, origin)
    schedule = api['add_schedule_runlength'](raw)
    fit = fit.merge(schedule, on=['Store', 'Date'], how='left', validate='one_to_one')
    hold = hold.merge(schedule, on=['Store', 'Date'], how='left', validate='one_to_one')
    clusters = api['fit_store_clusters'](api['build_store_profiles'](fit), k=12, seed=42)
    fit = api['add_store_cluster_features'](fit, clusters)
    hold = api['add_store_cluster_features'](hold, clusters)
    te_fit, te_hold = api['cross_fit_store_te'](fit.Store, fit.LogSales, hold.Store, seed=1)
    fit['Store_TE'], hold['Store_TE'] = te_fit, te_hold
    return fit, hold


def score_slices(hold, p, cohort, c):
    y = hold.Sales.to_numpy()
    result = {'raw_rmspe': rmspe(y, p), 'prior_calibrated_rmspe': rmspe(y, p*c),
              'applied_scalar': c, 'same_fold_oracle_scalar': scalar(y, p),
              'same_fold_oracle_rmspe': rmspe(y, p*scalar(y, p))}
    masks = {'test_store_cohort': hold.Store.isin(cohort).to_numpy(),
             'days_1_14': (hold.Horizon <= 14).to_numpy(),
             'days_15_48': (hold.Horizon > 14).to_numpy()}
    for name, mask in masks.items():
        result[name] = {'n': int(mask.sum()), 'raw_rmspe': rmspe(y[mask], p[mask]),
                        'prior_calibrated_rmspe': rmspe(y[mask], p[mask]*c)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--rounds', type=int, default=1000)
    parser.add_argument('--origins', nargs='+', default=['2015-04-26', '2015-06-13'])
    args = parser.parse_args()
    origins = [pd.Timestamp(value) for value in args.origins]
    if len(origins) < 2 or any(b < a + pd.Timedelta(days=48)
                               for a, b in zip(origins, origins[1:])):
        parser.error('Supply at least two increasing, non-overlapping 48-day origins')
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.root / 'scripts'))
    import features, gap_features, lag_features, schedule_features, store_cluster
    import lightgbm as lgb

    api = {}
    for module in (features, gap_features, lag_features, schedule_features, store_cluster):
        api.update(vars(module))
    raw = pd.read_csv(args.root / 'data/train.csv', parse_dates=['Date'], low_memory=False)
    store = pd.read_csv(args.root / 'data/store.csv')
    api['store'] = store
    cohort = set(pd.read_csv(args.root / 'data/test.csv', usecols=['Store']).Store.unique())
    states = pd.read_csv(args.root / 'external/store_states.csv').set_index('Store').State
    state_codes = {s: i for i, s in enumerate(sorted(states.unique()))}
    state_ids = states.map(state_codes)
    feature_cols = (features.FEATURE_COLUMNS + lag_features.NEW_FEATURE_COLUMNS +
                    gap_features.GAP_FEATURE_COLUMNS + schedule_features.SCHEDULE_FEATURE_COLUMNS +
                    store_cluster.STORE_CLUSTER_FEATURE_COLUMNS + ['Store_TE'])
    params = dict(n_estimators=args.rounds, learning_rate=0.025, num_leaves=255,
                  min_child_samples=160, subsample=0.85, subsample_freq=1,
                  colsample_bytree=0.15, reg_lambda=24.1, extra_trees=False,
                  n_jobs=args.threads, verbosity=-1, random_state=1, deterministic=True,
                  force_col_wise=True)
    report = {'protocol': '48-day blocks, seed 1 screening only; no leaderboard selection',
              'origins': args.origins, 'params': params, 'horizon': 48,
              'training_start': '2013-07-01', 'cohort_stores': len(cohort),
              'scalar_protocol': 'analytic RMSPE optimum from earlier fold only; first fold c=1',
              'state_encoding': 'categorical, ordered code mapping only for storage',
              'state_codes': state_codes,
              'limitations': ['one seed; historical development screening, not independent confirmation',
                             'origin-consistent pipeline also changes TE, clusters and adds Horizon',
                             'exact RMSPE candidate excludes zero targets as required by inverse-square weighting',
                             'legacy matched-row control starts July 2013, not an exact reproduction of old D'],
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'variants': {}, 'versions': {'python': sys.version, 'lightgbm': lgb.__version__,
                                          'pandas': pd.__version__, 'numpy': np.__version__},
              'sha256': {name: hashlib.sha256((args.root/'data'/name).read_bytes()).hexdigest()
                         for name in ('train.csv', 'store.csv', 'test.csv')}}
    prior_scalars = {}
    for origin_text in args.origins:
        started = time.time()
        origin = pd.Timestamp(origin_text)
        end = origin + pd.Timedelta(days=48)
        assert end <= raw.Date.max(), (end, raw.Date.max())
        # Physically hide later rows, and never load the real test's targets (none exist here).
        fold_raw = raw.loc[raw.Date <= end].copy()
        frame = features.engineer(fold_raw, store)
        frame = frame.loc[(frame.Open == 1) & (frame.Date >= '2013-07-01')].copy()
        frame['LogSales'] = np.log1p(frame.Sales)
        legacy_fit, legacy_hold = original(frame, fold_raw, origin, api)
        legacy_hold['Horizon'] = (legacy_hold.Date - origin).dt.days
        print(f'{origin_text} legacy prepared {len(legacy_fit)} / {len(legacy_hold)}', flush=True)
        # Anchor adjacent 48-day training blocks at each evaluation origin.
        fit_base = frame.loc[frame.Date <= origin].copy()
        offsets = ((origin - fit_base.Date).dt.days // 48 + 1) * 48
        fit_base['ForecastOrigin'] = origin - pd.to_timedelta(offsets, unit='D')
        pieces = []
        for block_origin, block in fit_base.groupby('ForecastOrigin', sort=True):
            block = block.drop(columns='ForecastOrigin')
            pieces.append(frozen(block, fold_raw, block_origin, 48, api))
            print(f'  origin block {block_origin.date()} rows={len(block)}', flush=True)
        fixed_fit = pd.concat(pieces, ignore_index=True)
        fixed_hold = frozen(frame.loc[frame.Date > origin].copy(), fold_raw, origin, 48, api)
        key = ['Store', 'Date']
        for df in (legacy_fit, legacy_hold, fixed_fit, fixed_hold):
            df.sort_values(key, inplace=True)
            df.reset_index(drop=True, inplace=True)
            df['StateCode'] = df.Store.map(state_ids).astype('int16')
        pd.testing.assert_frame_equal(legacy_fit[key], fixed_fit[key])
        pd.testing.assert_frame_equal(legacy_hold[key], fixed_hold[key])
        variants = [('legacy_D_matched_rows', legacy_fit, legacy_hold, feature_cols, 'log'),
                    ('origin_consistent_D', fixed_fit, fixed_hold, feature_cols+['Horizon'], 'log'),
                    ('origin_plus_state', fixed_fit, fixed_hold, feature_cols+['Horizon','StateCode'], 'log'),
                    ('origin_state_exact_rmspe', fixed_fit, fixed_hold, feature_cols+['Horizon','StateCode'], 'rmspe')]
        for name, train, hold, cols, objective in variants:
            start_fit = time.time()
            model = lgb.LGBMRegressor(objective='regression', **params)
            categorical = ['StateCode'] if 'StateCode' in cols else []
            if objective == 'rmspe':
                positive = train.Sales > 0
                target = train.loc[positive, 'Sales'] / 10000.
                weights = 1 / np.square(target.to_numpy())
                weights /= weights.mean()
                model.fit(train.loc[positive, cols], target, sample_weight=weights,
                          categorical_feature=categorical)
                pred = np.clip(model.predict(hold[cols])*10000., 0, None)
            else:
                model.fit(train[cols], train.LogSales, categorical_feature=categorical)
                pred = np.clip(np.expm1(model.predict(hold[cols])), 0, None)
            c = prior_scalars.get(name, 1.0)
            metrics = score_slices(hold, pred, cohort, c)
            metrics.update({'train_rows': len(train), 'hold_rows': len(hold), 'features': len(cols),
                            'fit_seconds': time.time()-start_fit, 'positive_training_only': objective=='rmspe'})
            report['variants'].setdefault(name, {})[origin_text] = metrics
            prior_scalars[name] = scalar(hold.Sales, pred)
            prediction = hold[['Store','Date','Sales','Horizon']].copy()
            prediction['Prediction'] = pred
            prediction['PriorCalibratedPrediction'] = pred*c
            prediction.to_csv(args.out/f'{origin_text}_{name}.csv.gz', index=False)
            (args.out/'report.json').write_text(json.dumps(report, indent=2))
            print(name, json.dumps(metrics), flush=True)
        print(f'{origin_text} total_seconds={time.time()-started:.1f}', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
