"""Validate a completed group's fixed evaluation without claiming the five-group experiment is complete."""
import argparse
import math
import time
import numpy as np
from .common import EXP, ROOT, CONDITIONS, read_json, write_json, sha256
from .h_model import GROUPS
from .h_statistics import summarize
from .rollout import summarize_coverage


def check(group):
    root = EXP / 'evaluation' / group
    signature = read_json(root / 'evaluation_config.json')
    selection = read_json(EXP / 'runs' / group / 'seed_42/selection.json')
    done = read_json(root / 'completed.json')
    exit_record = read_json(root / 'exit.json')
    assert done['episodes'] == 300 and exit_record['exit_code'] == 0 and not exit_record['limited']
    for path, digest in signature['files'].items():
        assert sha256(ROOT / path) == digest
    scenes = read_json(EXP / 'configs/initial_states.json')['seeds']
    expected = {root / f'episodes/{c}/{s}.json' for s in range(200000, 200100) for c in CONDITIONS}
    assert set((root / 'episodes').glob('*/*.json')) == expected
    records = {}
    for seed in range(200000, 200100):
        for condition in CONDITIONS:
            data = read_json(root / f'episodes/{condition}/{seed}.json')
            row, steps = data['summary'], data['steps']
            assert row['checkpoint_hash'] == selection['sha256'] == done['checkpoint_sha256']
            assert row['evaluation_config_sha256'] == sha256(root / 'evaluation_config.json')
            assert row['initial_seed'] == seed and row['condition'] == condition
            np.testing.assert_allclose(row['actual_initial_state'], scenes[str(seed)]['state'], atol=1e-10, rtol=0)
            assert row['executed_steps'] == len(steps) <= 300
            assert row['appearance_seed'] == 300000 + seed and row['policy_seed'] == 400000 + seed
            metrics = summarize_coverage([s['coverage'] for s in steps], row['valid_run'], row['initial_coverage'])
            for key, value in metrics.items():
                assert row[key] == value
            if row['valid_run']:
                assert row['model_forward_count'] == math.ceil(len(steps) / 4)
            if row['termination_reason'] == 'time_limit':
                assert len(steps) == 300
            for index, step in enumerate(steps):
                assert step['env_step'] == index + 1 and step['chunk_index'] == index % 4 and step['inference_id'] == index // 4
                np.testing.assert_array_equal(np.clip(step['action_raw'], 0, 512), step['action_executed'])
                assert 0 <= step['coverage'] <= 1.0000001
            records[seed, condition] = row
    result = dict(passed=True, scope=f'{group} fixed evaluation only, not full experiment', episodes=len(records),
                  checkpoint_sha256=selection['sha256'], timestamp=time.time(), summary=summarize(records))
    write_json(root / 'records_check.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=GROUPS, required=True)
    check(parser.parse_args().group)
