"""Decode completed fixed-evaluation videos and verify deterministic example selection."""
import argparse
import time
from pathlib import Path
import av
from .common import EXP, CONDITIONS, read_json, write_json, sha256
from .h_model import GROUPS


def check(group):
    root = EXP / 'evaluation' / group
    done = read_json(root / 'completed.json')
    exit_record = read_json(root / 'exit.json')
    assert done['episodes'] == 300 and exit_record['exit_code'] == 0 and not exit_record['limited']
    expected_examples = {}
    checks = []
    for condition in CONDITIONS:
        selected = {}
        for seed in range(200000, 200100):
            record = read_json(root / f'episodes/{condition}/{seed}.json')
            summary = record['summary']
            assert summary['checkpoint_hash'] == done['checkpoint_sha256']
            assert summary['initial_seed'] == seed and summary['condition'] == condition
            path = Path(summary['video_path'])
            assert sha256(path) == summary['video_sha256']
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                rate = float(stream.average_rate)
                frames = sum(1 for _ in container.decode(video=0))
            assert frames == len(record['steps']) + 1 == summary['video_frames']
            assert rate == 10
            outcome = 'success' if summary['success_reach'] else 'failure'
            selected.setdefault(outcome, dict(seed=seed, video_path=str(path), sha256=summary['video_sha256']))
            checks.append(dict(condition=condition, seed=seed, frames=frames, fps=rate,
                               sha256=summary['video_sha256']))
        expected_examples[condition] = selected
    assert read_json(root / 'examples.json') == expected_examples
    result = dict(passed=True, group=group, videos=len(checks), checkpoint_sha256=done['checkpoint_sha256'],
                  first_success_failure_selection_exact=True, script_sha256=sha256(Path(__file__)),
                  timestamp=time.time(), checks=checks)
    write_json(root / 'video_decode_check.json', result)
    print(dict(passed=True, group=group, videos=len(checks)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=GROUPS, required=True)
    check(parser.parse_args().group)
