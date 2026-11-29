"""Independent checks of completed experiment records; no model refitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from run_analysis import load_data, outer_splits, KS, CS

ROOT = Path(__file__).resolve().parent


def main():
    X, y = load_data()
    data = np.load(ROOT / 'outputs/all_predictions.npz')
    correct = data['predictions'] == y
    accuracy = correct.mean(axis=(3, 4))
    j = list(data['noise_levels']).index(100)
    gap = (accuracy[:, 0, 0] - accuracy[:, j, 0]) - (accuracy[:, 0, 1] - accuracy[:, j, 1])
    paired = pd.read_csv(ROOT / 'outputs/paired_summary.csv')
    row = paired[(paired.noise == 100) & (paired.metric == 'difference_in_drops')].iloc[0]
    np.testing.assert_allclose([gap.mean(), gap.std(ddof=1)], [row['mean'], row.noise_sd])
    ids = np.load(ROOT / 'outputs/bootstrap_wine_ids.npy')
    per_wine = ((correct[:, 0, 0].astype(float) - correct[:, j, 0])
                - (correct[:, 0, 1].astype(float) - correct[:, j, 1])).mean(axis=(0, 1))
    # Independent bootstrap calculation via multinomial wine weights.
    weights = np.stack([np.bincount(sample, minlength=len(y)) for sample in ids]) / len(y)
    interval = np.quantile(weights @ per_wine, [.025, .975])
    np.testing.assert_allclose(interval, [row.wine_low, row.wine_high], atol=1e-14)
    folds = pd.read_csv(ROOT / 'outputs/fold_results.csv')
    assert len(folds) == 24300
    assert np.isfinite(folds.select_dtypes('number')).all().all()
    # Saved candidate scores must select the stored winning hyperparameter.
    for path in (ROOT / 'results').glob('*.npz'):
        with np.load(path) as condition:
            np.testing.assert_array_equal(condition['selected'][0],
                np.asarray(KS)[condition['knn_grid_scores'].argmax(axis=1)])
            np.testing.assert_array_equal(condition['selected'][1],
                np.asarray(CS)[condition['logistic_grid_scores'].argmax(axis=1)])
    original = ROOT.parent / 'baseline_checkpoint/outer_test_assignments.csv'
    if original.exists():
        np.testing.assert_array_equal(pd.read_csv(original),
                                      pd.read_csv(ROOT / 'results/outer_test_assignments.csv'))
    for train, test in outer_splits(X, y):
        assert len(set(train) & set(test)) == 0
        assert np.bincount(y[train]).argmax() == 2
    print(f'Independent difference in drops: {gap.mean()*100:.4f} points; '
          f'noise SD {gap.std(ddof=1)*100:.4f}; positive in {(gap > 0).sum()}/20 draws.')
    print(f'Paired wine interval: {interval*100}')
    print('PASS: 24,300 outer fits; stored tuning choices; split separation; '
          'independent endpoint arithmetic and paired-bootstrap calculation.')


if __name__ == '__main__':
    main()
