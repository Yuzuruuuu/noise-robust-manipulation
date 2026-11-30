"""I/H/B statistics: jointly resample paired scenes, retaining all nine conditions."""
import numpy as np

from .h_statistics import wilson


def paired_statistics(values, condition_ids):
    if set(values) != {'I', 'H', 'B'}:
        raise ValueError('Require all three audited cohorts I, H, B')
    if len(condition_ids) != 9 or len(set(condition_ids)) != 9 or condition_ids[0] != 'clean':
        raise ValueError('Require nine distinct conditions with clean first')
    data = {name: np.asarray(rows, dtype=float) for name, rows in values.items()}
    if any(rows.shape != (20, 9) or not np.isin(rows, [0, 1]).all() for rows in data.values()):
        raise ValueError('Require complete paired 20x9 binary outcomes, including policy failures')
    indices = np.random.default_rng(42).integers(0, 20, (10000, 20))
    differences = {name: data['I'] - data[name] for name in ('H', 'B')}
    bootstrap = {name: difference[indices].mean(axis=1) * 100 for name, difference in differences.items()}
    rows = []
    for j, condition in enumerate(condition_ids):
        row = {'condition': condition, 'episodes_each': 20}
        for name in ('I', 'H', 'B'):
            count = int(data[name][:, j].sum())
            row[name] = {'successes': count, 'rate': count / 20, 'wilson_95': wilson(count, 20)}
        for name in ('H', 'B'):
            row[f'I_minus_{name}'] = {'pp': float(differences[name][:, j].mean() * 100),
                                      'paired_95_pp': np.quantile(bootstrap[name][:, j], [.025, .975]).tolist()}
        rows.append(row)

    def macro(columns):
        result = {name: float(array[:, columns].mean()) for name, array in data.items()}
        for name in ('H', 'B'):
            # First average conditions *within each resampled scene set*.
            draws = bootstrap[name][:, columns].mean(axis=1)
            result[f'I_minus_{name}'] = {'pp': float(differences[name][:, columns].mean() * 100),
                                        'paired_95_pp': np.quantile(draws, [.025, .975]).tolist()}
        return result
    return {'comparison': rows, 'noise_macro': macro(slice(1, None)),
            'all_conditions_macro': macro(slice(None)), 'bootstrap_replicates': 10000,
            'bootstrap_seed': 42, 'bootstrap_unit': 'paired scene, all models and conditions jointly',
            'primary_endpoint': 'eight_noise_equal_weight_macro_I_minus_H_pp',
            'limitation': 'One training seed; scene bootstrap does not cover training randomness',
            'distribution_scope': 'seen corruption distributions on new scenes; not unseen corruption OOD'}
