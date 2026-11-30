"""Build shared origin-frozen feature blocks once for three aligned Rossmann folds."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import winner_features


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weather_features(root):
    states = pd.read_csv(root/'external/store_states.csv')
    names = pd.read_csv(root/'external/state_names.csv')
    weather = pd.read_csv(root/'external/weather.csv', parse_dates=['Date'])
    source = ['Max_TemperatureC', 'Mean_TemperatureC', 'Min_TemperatureC',
              'Mean_Humidity', 'Max_Wind_SpeedKm_h', 'Precipitationmm', 'CloudCover']
    for column in source:
        weather[column] = pd.to_numeric(weather[column].replace({'T': 0.0}), errors='coerce')
    for flag in ['Rain', 'Snow', 'Fog', 'Thunderstorm', 'Hail']:
        weather['Weather_'+flag] = weather.Events.fillna('').str.contains(flag, regex=False).astype('int8')
    columns = source+['Weather_'+flag for flag in ['Rain', 'Snow', 'Fog', 'Thunderstorm', 'Hail']]
    weather = weather[['file', 'Date']+columns].rename(columns={'file':'StateName'})
    mapped = states.merge(names, on='State', how='left', validate='many_to_one')
    if mapped.StateName.isna().any() or weather.duplicated(['StateName', 'Date']).any():
        raise ValueError('External weather keys or state mapping are invalid')
    return mapped[['Store','StateName']], weather, columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--study-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.study_dir))
    sys.path.insert(0, str(args.root/'scripts'))
    import run_study, features, gap_features, lag_features, schedule_features, store_cluster
    modules = (features,gap_features,lag_features,schedule_features,store_cluster)
    api = {}
    for module in modules:
        api.update(vars(module))
    raw = pd.read_csv(args.root/'data/train.csv', parse_dates=['Date'], low_memory=False)
    store = pd.read_csv(args.root/'data/store.csv')
    api['store'] = store
    frame = features.engineer(raw, store)
    frame = frame.loc[(frame.Open == 1) & (frame.Date >= '2013-07-01')].copy()
    frame['LogSales'] = np.log1p(frame.Sales)
    anchor = raw.Date.max()
    offsets = ((anchor-frame.Date).dt.days//48+1)*48
    frame['ForecastOrigin'] = anchor-pd.to_timedelta(offsets,unit='D')
    pieces, timings = [], []
    for origin, block in frame.groupby('ForecastOrigin', sort=True):
        started = time.time()
        query = block.drop(columns='ForecastOrigin')
        base = run_study.frozen(query,raw,origin,48,api)
        extra = winner_features.add_winner_features(query,raw,origin,store)
        base = base.merge(extra,on=['Store','Date'],how='left',validate='one_to_one')
        base['ForecastOrigin'] = origin
        pieces.append(base)
        timings.append({'origin':str(origin.date()),'rows':len(block),'seconds':time.time()-started})
        print('Cached block',timings[-1],flush=True)
    data = pd.concat(pieces,ignore_index=True).sort_values(['Store','Date']).reset_index(drop=True)
    states = pd.read_csv(args.root/'external/store_states.csv').set_index('Store').State
    state_codes = {s:i for i,s in enumerate(sorted(states.unique()))}
    data['StateCode'] = data.Store.map(states.map(state_codes)).astype('int16')
    base_columns = (features.FEATURE_COLUMNS+lag_features.NEW_FEATURE_COLUMNS+
                    gap_features.GAP_FEATURE_COLUMNS+schedule_features.SCHEDULE_FEATURE_COLUMNS+
                    store_cluster.STORE_CLUSTER_FEATURE_COLUMNS+['Store_TE','Horizon','StateCode'])
    mapped,weather,weather_columns = weather_features(args.root)
    data = data.merge(mapped,on='Store',how='left',validate='many_to_one')
    data = data.merge(weather,on=['StateName','Date'],how='left',validate='many_to_one').drop(columns='StateName')
    data.sort_values(['Store','Date'],inplace=True)
    data.reset_index(drop=True,inplace=True)
    if len(data)!=len(frame) or data.duplicated(['Store','Date']).any():
        raise ValueError('Feature assembly changed target coverage')
    expected = frame.sort_values(['Store','Date']).reset_index(drop=True)
    pd.testing.assert_frame_equal(data[['Store','Date','Sales']],expected[['Store','Date','Sales']])
    if not (data.ForecastOrigin < data.Date).all() or not data.Horizon.between(1,48).all():
        raise ValueError('Invalid historical-origin availability')
    cache_path = args.out/'dataframe.pkl'
    temporary = args.out/'dataframe.pkl.tmp'
    data.to_pickle(temporary)
    temporary.replace(cache_path)
    metadata = {'complete':True,'base_features':base_columns,
                'conditional_features':winner_features.CONDITIONAL_COLUMNS,
                'ridge_features':winner_features.RIDGE_COLUMNS,
                'winner_features':winner_features.NEW_COLUMNS,
                'weather_features':weather_columns,
                'categorical_features':['Store','StateCode','DayOfWeek','Month','StoreTypeCat','AssortmentCat','Promo'],
                'origins':['2015-03-09','2015-04-26','2015-06-13'],'horizon':48,
                'target_start':'2013-07-01','cache_rows':len(data),'blocks':timings,
                'state_codes':state_codes,
                'test_store_cohort':sorted(int(s) for s in pd.read_csv(args.root/'data/test.csv').Store.unique()),
                'baseline_oof':str(args.out.parent/'boosters'/'baseline_oof.csv.gz'),
                'weather_policy':'Realised date-specific weather, retrospective Rossmann-only covariates; not origin-safe and not eligible for Solari',
                'availability':{'base':'origin-frozen except static publicly shared state metadata',
                                'winner':'strictly past Sales/Customers plus supplied schedule',
                                'weather':'hindsight; separate experiment'},
                'sha256':{'data':{p.name:sha(p) for p in (args.root/'data/train.csv',args.root/'data/store.csv',args.root/'data/test.csv')},
                          'external':{p.name:sha(p) for p in (args.root/'external/store_states.csv',args.root/'external/state_names.csv',args.root/'external/weather.csv')},
                          'sources':{Path(m.__file__).name:sha(m.__file__) for m in (*modules,run_study,winner_features)},
                          'build_cache.py':sha(Path(__file__)),'cache':sha(cache_path)},
                'versions':{'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__}}
    (args.out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print('CACHE COMPLETE',len(data),'rows',cache_path.stat().st_size,'bytes',flush=True)


if __name__=='__main__':
    main()
