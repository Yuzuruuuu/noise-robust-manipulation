"""Success/coverage intervals and paired differences against pusht_lowrank."""
from collections import Counter
import math
import numpy as np
from .common import EXP, ROOT, CONDITIONS, STEPS, read_json, write_json, sha256, run_dir


def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    denom = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denom
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denom
    return [100 * (center - half), 100 * (center + half)]


def arrays(rows):
    keyed = {(r['initial_seed'], r['condition']): r for r in rows}
    expected = {(s, c) for s in range(200000, 200100) for c in CONDITIONS}
    if len(rows) != 300 or set(keyed) != expected:
        raise ValueError('Expected exactly 100 paired states x 3 conditions, no duplicates')
    success, coverage = [], []
    for seed in range(200000, 200100):
        sr, cv = [], []
        for condition in CONDITIONS:
            row = keyed[seed, condition]
            if row['appearance_seed'] != 300000 + seed or row['policy_seed'] != 400000 + seed:
                raise ValueError('Unpaired appearance or policy seed')
            sr.append(float(row['success_reach']))
            cv.append(float(row['max_coverage']))
        success.append(sr)
        coverage.append(cv)
    return np.array(success), np.array(coverage)


def interval(values, draws):
    return np.quantile(values[draws].mean(1), [.025, .975], axis=0).T.tolist()


def differences(sr, cv, ref_sr, ref_cv, draws):
    ds, dc = (sr - ref_sr) * 100, cv - ref_cv
    sr_ci, cv_ci = interval(ds, draws), interval(dc, draws)
    result = {c: {'success_difference_pp': float(ds[:, i].mean()),
                  'success_ci95_pp': sr_ci[i], 'coverage_difference': float(dc[:, i].mean()),
                  'coverage_ci95': cv_ci[i]} for i, c in enumerate(CONDITIONS)}
    result['ood'] = {'success_difference_pp': float(ds[:, 1:].mean()),
                     'success_ci95_pp': interval(ds[:, 1:].mean(1), draws)}
    return result


def report():
    acceptance = read_json(EXP / 'evaluation/acceptance.json')
    episodes_path = EXP / 'evaluation/episodes.json'
    if not acceptance['complete'] or sha256(episodes_path) != acceptance['episodes_sha256']:
        raise RuntimeError('Formal evaluation is missing or has changed')
    selection = read_json(run_dir() / 'selection.json')
    assert selection['epoch'] == 100 and selection['step'] == STEPS
    assert acceptance['checkpoint_sha256'] == selection['sha256']
    rows = read_json(episodes_path)
    assert all(r['checkpoint_hash'] == selection['sha256'] for r in rows)
    sr, cv = arrays(rows)
    draws = np.random.default_rng(42).integers(0, 100, (10000, 100))
    cov_ci = interval(cv, draws)
    metrics = {c: {'success_rate_percent': float(sr[:, i].mean() * 100),
                   'success_ci95_percent': wilson(int(sr[:, i].sum()), 100),
                   'mean_max_coverage': float(cv[:, i].mean()), 'coverage_ci95': cov_ci[i]}
               for i, c in enumerate(CONDITIONS)}
    paired, unavailable = {}, []
    reference = ROOT / 'experiments/pusht_lowrank'
    # Protocol hashes must match before comparing existing results.
    for relative in ['configs/evaluation.json', 'configs/initial_states.json', 'envs/pusht.py', 'envs/adapter.py', 'scripts/rollout.py']:
        if sha256(EXP / relative) != sha256(reference / relative):
            raise RuntimeError(f'Reference protocol differs: {relative}')
    for group in ['A_full', 'B_lowrank', 'C_consistency', 'D_lowrank_consistency']:
        path = reference / f'evaluation/{group}/episodes.json'
        accepted = reference / f'evaluation/{group}/acceptance.json'
        if not path.is_file() or not accepted.is_file() or not read_json(accepted)['complete']:
            unavailable.append(group)
            continue
        ref_rows = read_json(path)
        ref_selection = read_json(reference / f'runs/{group}/seed_42/selection.json')
        assert ref_selection['epoch'] == 100 and ref_selection['step'] == STEPS
        assert all(r['checkpoint_hash'] == ref_selection['sha256'] for r in ref_rows)
        ref_sr, ref_cv = arrays(ref_rows)
        paired[f'IB-Adapter - {group}'] = {
            'metrics': differences(sr, cv, ref_sr, ref_cv, draws),
            'reference_episodes_sha256': sha256(path), 'reference_checkpoint': ref_selection}
    appearance = {}
    for i, c in enumerate(CONDITIONS[1:], 1):
        ds, dc = (sr[:, i] - sr[:, 0]) * 100, cv[:, i] - cv[:, 0]
        appearance[f'{c} - original'] = {
            'success_difference_pp': float(ds.mean()), 'success_ci95_pp': interval(ds, draws),
            'coverage_difference': float(dc.mean()), 'coverage_ci95': interval(dc, draws)}
    history = read_json(run_dir() / 'history.json')
    assert len(history) == 100 and history[-1]['step'] == STEPS
    result = {'complete': True, 'method': 'StableVLA IB-Adapter on DINOv3 + ACT',
              'metrics': metrics, 'ood_success_percent': float(sr[:, 1:].mean() * 100),
              'ood_success_ci95_percent': interval(sr[:, 1:].mean(1) * 100, draws),
              'paired_differences': paired, 'unavailable_references': unavailable,
              'appearance_differences': appearance,
              'execution_failures': sum(not r['valid_run'] for r in rows),
              'termination_reasons': dict(Counter(r['termination_reason'] for r in rows)),
              'training_hours': sum(r['train_seconds'] for r in history) / 3600,
              'peak_cuda_gib': max(r['peak_cuda_bytes'] for r in history) / 2**30,
              'checkpoint': selection, 'episodes_sha256': sha256(episodes_path)}
    write_json(EXP / 'results.json', result)
    lines = ['# StableVLA IB-Adapter / DINOv3 + ACT', '',
             'IB-Adapter 移植实验；不是完整 StableVLA VLA。seed 42，batch 64，100 epoch / 36,200 updates，FP32，1e-4→1e-5 cosine，epoch-100 last。',
             '沿用 185 条训练轨迹，无训练验证集、best 选模或背景增强。', '',
             '| 条件 | 成功率 % [Wilson 95% CI] | 平均最大覆盖率 [bootstrap 95% CI] |',
             '| --- | --- | --- |']
    for c, m in metrics.items():
        lo, hi = m['success_ci95_percent']
        a, b = m['coverage_ci95']
        lines.append(f'| {c} | {m["success_rate_percent"]:.1f} [{lo:.1f}, {hi:.1f}] | {m["mean_max_coverage"]:.4f} [{a:.4f}, {b:.4f}] |')
    lines += ['', f'平均 OOD 成功率 {result["ood_success_percent"]:.1f}%；策略执行异常 {result["execution_failures"]} 次，均保留在分母。', '',
              '| 比较（百分点） | original | color_native | texture_native | OOD |',
              '| --- | --- | --- | --- | --- |']
    for name, comparison in paired.items():
        cells = []
        for c in [*CONDITIONS, 'ood']:
            m = comparison['metrics'][c]
            lo, hi = m['success_ci95_pp']
            cells.append(f'{m["success_difference_pp"]:+.1f} [{lo:+.1f}, {hi:+.1f}]')
        lines.append('| ' + name + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '按相同初态共同 bootstrap 10,000 次，seed 42。单训练种子及既有开发初态，区间不代表训练种子不确定性。',
              f'不可用的参考组：{unavailable}。完整覆盖率差值、外观差值和训练代价见 results.json。', '']
    (EXP / 'REPORT.md').write_text('\n'.join(lines))
    print(result, flush=True)


if __name__ == '__main__':
    report()
