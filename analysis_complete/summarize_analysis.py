"""Audit completed predictions, then produce paired intervals, tables and figures.

All wine intervals condition on fitted models and the 20 saved noise draws.
Across-noise SD is reported separately; it is not a confidence interval.
"""
from pathlib import Path
import json
import os
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from run_analysis import load_data, outer_splits, LEVELS, NOISE_SEEDS, REPEATS, KS, CS

RESULTS = ROOT / 'results'
OUT = ROOT / 'outputs'
BOOT_SEED = 5422
BOOT_N = 10000


def interval(per_wine, ids):
    return np.quantile(np.asarray(per_wine)[ids].mean(axis=1), [.025, .975])


def summary_row(values, ids):
    # values: noise draw x wine, after averaging the 20 CV repeats.
    seed_means = values.mean(axis=1)
    low, high = interval(values.mean(axis=0), ids)
    return dict(mean=float(values.mean()), wine_low=float(low), wine_high=float(high),
                noise_sd=float(seed_means.std(ddof=1)),
                noise_min=float(seed_means.min()), noise_max=float(seed_means.max()))


def main():
    OUT.mkdir(exist_ok=True)
    X, y = load_data()
    config = json.loads((RESULTS / 'config.json').read_text())
    assert config['noise_levels'] == LEVELS and config['noise_seeds'] == NOISE_SEEDS
    paths = [RESULTS / f'seed_{NOISE_SEEDS[0]}_noise_0.npz'] + [
        RESULTS / f'seed_{seed}_noise_{q}.npz' for seed in NOISE_SEEDS for q in LEVELS if q]
    missing = [str(p.name) for p in paths if not p.exists()]
    if missing:
        raise RuntimeError(f'{len(missing)} unfinished conditions. First: {missing[0]}')
    rng = np.random.default_rng(BOOT_SEED)
    ids = np.concatenate([rng.choice(np.flatnonzero(y == c),
                          size=(BOOT_N, np.sum(y == c)), replace=True)
                          for c in np.unique(y)], axis=1)
    np.save(OUT / 'bootstrap_wine_ids.npy', ids)
    # Axis order: seed, level, model, CV repeat, wine.
    predictions = np.full((20, len(LEVELS), 2, REPEATS, len(y)), -1, dtype=np.int16)
    neighbor = np.empty((20, 3, REPEATS, len(y)))
    tuning, fold_rows = [], []
    splits = outer_splits(X, y)
    assert all(np.bincount(y[train]).argmax() == 2 for train, _ in splits)
    for seed_index, seed in enumerate(NOISE_SEEDS):
        for level_index, q in enumerate(LEVELS):
            file_seed = NOISE_SEEDS[0] if q == 0 else seed
            with np.load(RESULTS / f'seed_{file_seed}_noise_{q}.npz') as data:
                np.testing.assert_array_equal(data['truth'], y)
                assert int(data['noise']) == q and int(data['noise_seed']) == file_seed
                p = data['predictions']
                assert p.shape == (3 if q == 0 else 2, REPEATS, len(y))
                assert np.isin(p, [1, 2, 3]).all()
                np.testing.assert_array_equal(data['names'][:2], ['knn', 'logistic'])
                predictions[seed_index, level_index] = p[:2]
                if q == 100:
                    neighbor[seed_index] = data['diagnostics']
                if q == 0 and seed_index:
                    continue  # The zero-noise result is shared, not 20 new fits.
                for m, name in enumerate(data['names']):
                    grid = CS if name == 'logistic' else KS
                    assert np.isin(data['selected'][m], grid).all()
                    for s, (_, test) in enumerate(splits):
                        fold_rows.append(dict(noise_seed=file_seed, noise=q, model=name,
                            outer_fold=s, repeat=s//5,
                            accuracy=float(np.mean(p[m, s//5, test] == y[test])),
                            selected_parameter=float(data['selected'][m, s]),
                            inner_accuracy=float(data['best_inner'][m, s])))
                    for value, count in zip(*np.unique(data['selected'][m], return_counts=True)):
                        tuning.append(dict(noise_seed=file_seed, noise=q, model=name,
                                           parameter=float(value), count=int(count)))
    assert np.isfinite(neighbor).all() and np.all((neighbor >= 0) & (neighbor <= 1))
    # Check original q=0 outputs when available; a portable copy need not contain them.
    previous = ROOT.parent / 'baseline_checkpoint' / 'out_of_fold_predictions.csv'
    old_match = None
    if previous.exists():
        old = pd.read_csv(previous)
        for m, name in enumerate(['kNN_scaled', 'logistic_scaled']):
            expected = old[(old.noise == 0) & (old.model == name)].pivot(
                index='repeat', columns='sample_id', values='prediction').to_numpy()
            np.testing.assert_array_equal(predictions[0, 0, m], expected)
        old_match = True
    correct = (predictions == y).astype(float)
    by_wine = correct.mean(axis=3)  # seed, level, model, wine
    seed_accuracy = correct.mean(axis=(3, 4))
    accuracy_rows, paired_rows, seed_rows, paired_seed_rows = [], [], [], []
    for j, q in enumerate(LEVELS):
        for m, name in enumerate(['knn', 'logistic']):
            row = dict(noise=q, model=name, **summary_row(by_wine[:, j, m], ids))
            row['mean_cv_repeat_sd'] = float(correct[:, j, m].mean(axis=2).std(axis=1, ddof=1).mean())
            accuracy_rows.append(row)
        gap = by_wine[:, j, 1] - by_wine[:, j, 0]
        drop_k = by_wine[:, 0, 0] - by_wine[:, j, 0]
        drop_l = by_wine[:, 0, 1] - by_wine[:, j, 1]
        quantities = {'logistic_minus_knn': gap, 'knn_drop': drop_k,
                      'logistic_drop': drop_l, 'difference_in_drops': drop_k-drop_l}
        for metric, values in quantities.items():
            paired_rows.append(dict(noise=q, metric=metric, **summary_row(values, ids)))
            for i, seed in enumerate(NOISE_SEEDS):
                lo, hi = interval(values[i], ids)
                paired_seed_rows.append(dict(noise_seed=seed, noise=q, metric=metric,
                    mean=float(values[i].mean()), wine_low=float(lo), wine_high=float(hi)))
        for i, seed in enumerate(NOISE_SEEDS):
            seed_rows.append(dict(noise_seed=seed, noise=q,
                knn_accuracy=seed_accuracy[i, j, 0], logistic_accuracy=seed_accuracy[i, j, 1],
                model_gap=gap[i].mean(), knn_drop=drop_k[i].mean(),
                logistic_drop=drop_l[i].mean(), difference_in_drops=(drop_k-drop_l)[i].mean()))
    with np.load(paths[0]) as base:
        unscaled = (base['predictions'][2] == y).astype(float)
    accuracy_rows.append(dict(noise=0, model='knn_unscaled',
        **summary_row(np.tile(unscaled.mean(axis=0), (20, 1)), ids),
        mean_cv_repeat_sd=float(unscaled.mean(axis=1).std(ddof=1))))
    paired_rows.append(dict(noise=0, metric='scaling_gain', **summary_row(
        by_wine[:, 0, 0] - unscaled.mean(axis=0), ids)))
    neighbor_rows, neighbor_seed = [], []
    for m, name in enumerate(['retention_0_to_100', 'same_cultivar_0', 'same_cultivar_100']):
        values = neighbor[:, m].mean(axis=1)
        neighbor_rows.append(dict(metric=name, **summary_row(values, ids)))
        for i, seed in enumerate(NOISE_SEEDS):
            neighbor_seed.append(dict(noise_seed=seed, metric=name, mean=values[i].mean()))
    neighbor_rows.append(dict(metric='same_cultivar_drop', **summary_row(
        (neighbor[:, 1] - neighbor[:, 2]).mean(axis=1), ids)))
    accuracy = pd.DataFrame(accuracy_rows)
    paired = pd.DataFrame(paired_rows)
    seed_frame = pd.DataFrame(seed_rows)
    diag = pd.DataFrame(neighbor_rows)
    for name, table in [('accuracy_summary', accuracy), ('paired_summary', paired),
                        ('seed_results', seed_frame), ('paired_by_seed', pd.DataFrame(paired_seed_rows)),
                        ('neighbor_summary', diag), ('neighbor_by_seed', pd.DataFrame(neighbor_seed)),
                        ('fold_results', pd.DataFrame(fold_rows)), ('tuning_counts', pd.DataFrame(tuning))]:
        table.to_csv(OUT / f'{name}.csv', index=False)
    np.savez_compressed(OUT / 'all_predictions.npz', predictions=predictions, truth=y,
                        noise_seeds=NOISE_SEEDS, noise_levels=LEVELS,
                        axis_order='seed,level,model,repeat,wine', models=['knn', 'logistic'])
    np.savez_compressed(OUT / 'neighbor_per_wine.npz', values=neighbor, truth=y,
                        metrics=['retention_0_to_100', 'same_cultivar_0', 'same_cultivar_100'])
    # Secondary, descriptive class-specific recall; no extra fitting or selection.
    class_rows = []
    for j, q in enumerate(LEVELS):
        for m, name in enumerate(['knn', 'logistic']):
            for c in (1, 2, 3):
                class_rows.append(dict(noise=q, model=name, cultivar=c,
                                      recall=correct[:, j, m, :, y == c].mean()))
    pd.DataFrame(class_rows).to_csv(OUT / 'class_recall.csv', index=False)
    audit = dict(complete_conditions=len(paths), outer_fits=len(fold_rows),
                 total_prediction_records=int(predictions.size),
                 unique_zero_noise_fits=300, majority_rate=71/178,
                 old_zero_noise_predictions_match=old_match,
                 bootstrap_samples=BOOT_N, bootstrap_seed=BOOT_SEED,
                 note='Zero-noise predictions are broadcast across seeds only to form paired differences. '
                      'Wine intervals are conditional percentile intervals without refitting. '
                      'Noise SD is across 20 draw-level means, not 400 independent experiments.')
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    draw(accuracy, paired, seed_frame, diag)
    latex_tables(accuracy, paired, diag)
    print('AUDIT', audit, flush=True)
    print('HEADLINE at 100 noise inputs:\n', paired[paired.noise == 100].to_string(index=False), flush=True)
    print('NEIGHBORS:\n', diag.to_string(index=False), flush=True)


def draw(accuracy, paired, seeds, diag):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'knn': '#137c9b', 'logistic': '#bd6120'}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for model in ['knn', 'logistic']:
        rows = accuracy[accuracy.model == model]
        for _, group in seeds.groupby('noise_seed'):
            axes[0].plot(group.noise, group[model+'_accuracy']*100, color=colors[model], alpha=.12, lw=.7)
        axes[0].errorbar(rows.noise, rows['mean']*100, yerr=rows.noise_sd*100,
                         fmt='o-', capsize=3, color=colors[model], label=model)
    axes[0].axhline(71/178*100, color='gray', ls='--', lw=1, label='Majority: 39.89%')
    axes[0].set(xlabel='Added noise inputs', ylabel='Held-out accuracy (%)',
                ylim=(35, 102), title='Mean +/- one noise-draw SD')
    axes[0].legend(fontsize=8, frameon=False)
    rows = paired[paired.metric == 'logistic_minus_knn']
    mean = rows['mean'].to_numpy()*100
    axes[1].errorbar(rows.noise, mean,
        yerr=[mean-rows.wine_low.to_numpy()*100, rows.wine_high.to_numpy()*100-mean],
        fmt='o-', capsize=3, color='#66458a')
    axes[1].axhline(0, color='gray', ls='--', lw=1)
    axes[1].set(xlabel='Added noise inputs', ylabel='Logistic - kNN (percentage points)',
                title='Paired conditional 95% wine intervals')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_xticks([0, 25, 50, 100, 200])
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'accuracy_and_gap.{extension}', dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), layout='constrained')
    endpoint = seeds[seeds.noise == 100]
    for _, row in endpoint.iterrows():
        axes[0].plot([0, 1], [row.knn_drop*100, row.logistic_drop*100], 'o-',
                     color='#8296a4', alpha=.5, lw=.8, ms=3)
    for i, key in enumerate(['knn_drop', 'logistic_drop']):
        values = endpoint[key]*100
        axes[0].errorbar(i, values.mean(), yerr=values.std(ddof=1), color='black',
                         fmt='s', capsize=5, ms=6)
    axes[0].set(xticks=[0, 1], xticklabels=['kNN', 'Logistic'],
                ylabel='Accuracy drop, 0 to 100 (points)', title='20 noise draws; mean +/- SD')
    for i, row in diag.iloc[:3].iterrows():
        value = row['mean']*100
        axes[1].bar(i, value, color=['#66458a', '#137c9b', '#bd6120'][i], alpha=.8)
        axes[1].errorbar(i, value, yerr=[[value-row.wine_low*100],
                                        [row.wine_high*100-value]], color='black', capsize=4)
        axes[1].text(i, value+3, f'{value:.1f}%', ha='center', fontsize=9)
    axes[1].set(xticks=[0, 1, 2], xticklabels=['Neighbors\nretained', 'Same cultivar\n0 noise',
                'Same cultivar\n100 noise'], ylabel='Share (%)', ylim=(0, 110),
                title='10 training neighbors per held-out wine')
    for extension in ['png', 'pdf']:
        fig.savefig(OUT / f'drops_and_neighbors.{extension}', dpi=200)
    plt.close(fig)


def latex_tables(accuracy, paired, diag):
    def cell(row):
        return f"{row['mean']*100:.2f} [{row.wine_low*100:.2f}, {row.wine_high*100:.2f}]"
    lines = []
    for q in LEVELS:
        a = accuracy[(accuracy.noise == q) & (accuracy.model == 'knn')].iloc[0]
        b = accuracy[(accuracy.noise == q) & (accuracy.model == 'logistic')].iloc[0]
        g = paired[(paired.noise == q) & (paired.metric == 'logistic_minus_knn')].iloc[0]
        lines.append(f'{q} & {cell(a)} & {cell(b)} & {cell(g)} \\\\')
    (OUT / 'accuracy_rows.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    table = '\\begin{tabular}{rccc}\n\\toprule\n'
    table += 'Noise & $k$NN & Logistic & Logistic $-$ $k$NN \\\\\n\\midrule\n'
    table += '\n'.join(lines)+'\n\\bottomrule\n\\end{tabular}\n'
    (OUT / 'accuracy_table.tex').write_text(table, encoding='utf-8')
    lines = []
    for metric, label in [('knn_drop', '$k$NN drop'), ('logistic_drop', 'Logistic drop'),
                           ('difference_in_drops', 'Difference in drops')]:
        row = paired[(paired.noise == 100) & (paired.metric == metric)].iloc[0]
        lines.append(f'{label} & {cell(row)} & {row.noise_sd*100:.2f} & '
                     f'[{row.noise_min*100:.2f}, {row.noise_max*100:.2f}] \\\\')
    (OUT / 'drop_rows.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    table = '\\begin{tabular}{lccc}\n\\toprule\n'
    table += 'Quantity & Mean [wine interval] & Noise SD & Noise range \\\\\n\\midrule\n'
    table += '\n'.join(lines)+'\n\\bottomrule\n\\end{tabular}\n'
    (OUT / 'drop_table.tex').write_text(table, encoding='utf-8')


if __name__ == '__main__':
    main()
