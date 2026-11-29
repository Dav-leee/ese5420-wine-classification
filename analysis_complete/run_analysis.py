"""Final Wine experiments. Run this file in PyCharm, or python run_analysis.py.

Default: 20 noise draws x 7 levels, 20 repeats of nested 5-fold CV.
Each completed condition is checkpointed; rerunning resumes automatically.
No held-out labels are used for scaling, neighbor selection or tuning.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import hashlib
import io
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CV_SEED = 5420
NOISE_SEEDS = list(range(5421, 5441))
LEVELS = [0, 5, 10, 25, 50, 100, 200]
KS = list(range(1, 32, 2))
CS = np.logspace(-3, 3, 7).tolist()
REPEATS = 20
NEIGHBORS = 10  # Fixed diagnostic size, independent of the tuned classifier k.
DATA_HASH = '6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659'


def load_data():
    paths = [ROOT / 'wine.zip', ROOT.parent / 'wine.zip',
             ROOT.parent / 'baseline_checkpoint' / 'wine.zip']
    archive = next((p for p in paths if p.exists()), None)
    if archive is None:
        raise FileNotFoundError('Place the original UCI wine.zip beside this script.')
    with ZipFile(archive) as z:
        raw = z.read('wine.data')
    assert hashlib.sha256(raw).hexdigest() == DATA_HASH, 'Unexpected data version'
    frame = pd.read_csv(io.BytesIO(raw), header=None)
    X, y = frame.iloc[:, 1:].to_numpy(float), frame.iloc[:, 0].to_numpy(int)
    assert X.shape == (178, 13) and np.isfinite(X).all()
    assert np.array_equal(np.bincount(y)[1:], [59, 71, 48])
    assert not frame.duplicated().any()
    return X, y


def design(X, seed, q):
    # Generate the full matrix once per seed; levels use nested prefixes.
    # Unlike the old 178x100 draw, this is a new, documented 178x200 draw.
    noise = np.random.default_rng(seed).normal(size=(len(X), 200))
    return np.column_stack((X, noise[:, :q]))


def outer_splits(X, y):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS,
                                      random_state=CV_SEED).split(X, y))


def scaled_pair(train, test, scale):
    if not scale:
        return train, test
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(test)


def neighbor_order(train, query):
    # Stable row-ID tie breaking. With continuous wine/noise values the checked
    # experiments have no ambiguous distance ties at the neighbor boundary.
    return np.argsort(cdist(query, train, metric='sqeuclidean'), axis=1, kind='stable')


def votes(neighbor_labels, k):
    # Classes sorted 1,2,3: argmax gives the same class tie rule as sklearn.
    return np.argmax(np.stack([(neighbor_labels[:, :k] == c).sum(axis=1)
                               for c in (1, 2, 3)], axis=1), axis=1) + 1


def fit_knn(train, labels, test, inner, scale=True):
    # Sorting once per fold serves all 16 k values, without changing the search.
    scores = []
    for a, b in inner:
        A, B = scaled_pair(train[a], train[b], scale)
        neighbors = labels[a][neighbor_order(A, B)]
        scores.append([np.mean(votes(neighbors, k) == labels[b]) for k in KS])
    means = np.mean(scores, axis=0)
    selected = KS[int(np.argmax(means))]
    A, B = scaled_pair(train, test, scale)
    prediction = votes(labels[neighbor_order(A, B)], selected)
    return prediction, selected, means


def logistic(C):
    return LogisticRegression(C=C, solver='lbfgs', max_iter=5000, tol=1e-6,
                              random_state=CV_SEED, multi_class='multinomial')


def fit_logistic(train, labels, test, inner):
    scores = []
    for a, b in inner:
        A, B = scaled_pair(train[a], train[b], True)
        scores.append([logistic(C).fit(A, labels[a]).score(B, labels[b]) for C in CS])
    means = np.mean(scores, axis=0)
    selected = CS[int(np.argmax(means))]
    A, B = scaled_pair(train, test, True)
    prediction = logistic(selected).fit(A, labels).predict(B)
    return prediction, selected, means


def run_condition(seed, q, directory):
    started = time.perf_counter()
    X, y = load_data()
    Z = design(X, seed, q)
    names = ['knn', 'logistic'] + (['knn_unscaled'] if q == 0 else [])
    pred = np.full((len(names), REPEATS, len(y)), -1, dtype=np.int16)
    chosen = np.zeros((len(names), REPEATS * 5))
    best = np.zeros_like(chosen)
    knn_scores = np.zeros((REPEATS * 5, len(KS)))
    lr_scores = np.zeros((REPEATS * 5, len(CS)))
    diagnostics = np.full((3, REPEATS, len(y)), np.nan)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for s, (train, test) in enumerate(outer_splits(X, y)):
            assert not np.intersect1d(train, test).size
            inner = list(StratifiedKFold(5, shuffle=True, random_state=6420+s)
                         .split(Z[train], y[train]))
            for m, name in enumerate(names):
                if name == 'logistic':
                    p, parameter, scores = fit_logistic(Z[train], y[train], Z[test], inner)
                    lr_scores[s] = scores
                else:
                    p, parameter, scores = fit_knn(Z[train], y[train], Z[test], inner,
                                                   scale=name != 'knn_unscaled')
                    if name == 'knn':
                        knn_scores[s] = scores
                pred[m, s//5, test] = p
                chosen[m, s], best[m, s] = parameter, scores.max()
            if q == 100:
                A0, B0 = scaled_pair(X[train], X[test], True)
                A1, B1 = scaled_pair(Z[train], Z[test], True)
                n0 = neighbor_order(A0, B0)[:, :NEIGHBORS]
                n1 = neighbor_order(A1, B1)[:, :NEIGHBORS]
                overlap = np.array([len(set(a) & set(b)) / NEIGHBORS
                                    for a, b in zip(n0, n1)])
                purity0 = (y[train][n0] == y[test, None]).mean(axis=1)
                purity1 = (y[train][n1] == y[test, None]).mean(axis=1)
                diagnostics[:, s//5, test] = np.stack([overlap, purity0, purity1])
    assert np.isin(pred, [1, 2, 3]).all()
    if q == 100:
        assert np.isfinite(diagnostics).all()
    path = Path(directory) / f'seed_{seed}_noise_{q}.npz'
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, predictions=pred, names=np.array(names), selected=chosen,
                        best_inner=best, knn_grid_scores=knn_scores,
                        logistic_grid_scores=lr_scores, diagnostics=diagnostics,
                        truth=y, noise_seed=seed, noise=q)
    temp.replace(path)
    accuracy = (pred == y).mean(axis=(1, 2))
    return f'seed={seed} noise={q}: ' + ', '.join(
        f'{name}={a:.4f}' for name, a in zip(names, accuracy)) + \
        f' ({time.perf_counter()-started:.1f}s)'


def validate():
    """Compare the efficient search with sklearn Pipeline/GridSearchCV."""
    X, y = load_data()
    splits = outer_splits(X, y)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for q, s in [(0, 0), (100, 17), (200, 63)]:
            Z = design(X, NOISE_SEEDS[0], q)
            train, test = splits[s]
            inner = list(StratifiedKFold(5, shuffle=True, random_state=6420+s)
                         .split(Z[train], y[train]))
            for name in ['knn', 'logistic', 'knn_unscaled']:
                scale = name != 'knn_unscaled'
                estimator = logistic(1) if name == 'logistic' else KNeighborsClassifier(algorithm='kd_tree')
                param = 'C' if name == 'logistic' else 'n_neighbors'
                grid = CS if name == 'logistic' else KS
                pipeline = Pipeline([('scale', StandardScaler() if scale else 'passthrough'),
                                     ('model', estimator)])
                reference = GridSearchCV(pipeline, {'model__'+param: grid}, cv=inner,
                                         scoring='accuracy', error_score='raise').fit(Z[train], y[train])
                if name == 'logistic':
                    p, selected, scores = fit_logistic(Z[train], y[train], Z[test], inner)
                else:
                    p, selected, scores = fit_knn(Z[train], y[train], Z[test], inner, scale)
                np.testing.assert_allclose(scores, reference.cv_results_['mean_test_score'], atol=1e-14)
                assert selected == reference.best_params_['model__'+param]
                np.testing.assert_array_equal(p, reference.predict(Z[test]))
                print(f'PASS reference equivalence: q={q}, split={s}, model={name}', flush=True)
    print('All 9 reference comparisons passed.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=min(8, max(1, (os.cpu_count() or 2)//2)))
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--pilot', action='store_true', help='Run only the shared zero-noise condition')
    args = parser.parse_args()
    if args.validate:
        validate()
        return
    results = ROOT / 'results'
    results.mkdir(exist_ok=True)
    X, y = load_data()
    config = dict(version=1, cv_seed=CV_SEED, repeats=REPEATS, folds=5,
                  noise_seeds=NOISE_SEEDS, noise_levels=LEVELS, k_grid=KS, C_grid=CS,
                  neighbors_diagnostic=NEIGHBORS, data_sha256=DATA_HASH,
                  numpy=np.__version__, sklearn=sklearn.__version__,
                  algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    manifest = results / 'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise RuntimeError('Configuration/code changed. Use a fresh results folder; do not mix runs.')
    else:
        manifest.write_text(json.dumps(config, indent=2), encoding='utf-8')
    pd.DataFrame([dict(outer_fold=s, repeat=s//5, sample_id=int(i))
                  for s, (_, test) in enumerate(outer_splits(X, y)) for i in test]).to_csv(
                      results / 'outer_test_assignments.csv', index=False)
    jobs = [(NOISE_SEEDS[0], 0)]
    if not args.pilot:
        jobs += [(seed, q) for seed in NOISE_SEEDS for q in LEVELS if q]
    pending = [(seed, q) for seed, q in jobs
               if not (results / f'seed_{seed}_noise_{q}.npz').exists()]
    print(f'{len(jobs)-len(pending)}/{len(jobs)} conditions already saved; workers={args.workers}', flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_condition, seed, q, str(results)) for seed, q in pending]
        for i, future in enumerate(as_completed(futures), 1):
            print(f'[{i}/{len(pending)}] {future.result()}', flush=True)
    print(f'Finished in {(time.perf_counter()-started)/60:.1f} minutes.', flush=True)
    if not args.pilot:
        from summarize_analysis import main as summarize
        summarize()


if __name__ == '__main__':
    main()
