"""I environment admission against frozen B native code/assets/packages and H backbone."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .i_protocol import ROOT, EXP, read_config, digest, validate_config
from .io_utils import sha256, write_json


def audit(b_root, simulation_python):
    c = read_config('experiment.json'); validate_config(c)
    assert c['method'] == 'I_lowrank_augmentation_bbox' and c['evaluation']['denoiser'] == 'optix'
    original = json.loads((b_root / 'provenance.json').read_text())
    native = (ROOT / c['agentic_root'] / 'third_party/RoboTwin').resolve()
    commit = subprocess.check_output(['git', '-C', str(native), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == c['robotwin_commit']
    for name, expected in original['native_source'].items():
        assert sha256(native / name) == expected, name
    for entry in original['assets']['members']:
        assert sha256(native / 'assets' / entry['path']) == entry['sha256'], entry['path']
    for name, expected in original['backbone'].items():
        assert sha256(ROOT / c['backbone'] / name) == expected, name
    for name, expected in original['lerobot_source'].items():
        assert sha256(ROOT / c['lerobot_source'] / name) == expected, name
    code = 'import importlib.metadata as m,json;print(json.dumps({d.metadata["Name"]:d.version for d in m.distributions()}))'
    packages = {name: json.loads(subprocess.check_output([python, '-c', code], text=True))
                for name, python in [('policy', sys.executable), ('robotwin', simulation_python)]}
    expected_packages = json.loads((b_root / 'evaluation_packages.json').read_text())
    assert packages == expected_packages, 'Frozen server package inventory changed'
    return {'status': 'passed', 'config_sha256': digest(c), 'robotwin_commit': commit,
            'native_source_sha256_verified': True, 'assets_sha256_verified': True,
            'backbone_sha256_verified': True, 'lerobot_sources_verified': True,
            'denoiser': 'optix', 'packages': packages, 'B_provenance_sha256': sha256(b_root / 'provenance.json'),
            'audit_code_sha256': sha256(Path(__file__)),
            'gpu_driver': subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,driver_version,name',
                                                  '--format=csv,noheader'], text=True)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--b-root', type=Path, required=True)
    p.add_argument('--simulation-python', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    write_json(a.output, audit(a.b_root, a.simulation_python))


if __name__ == '__main__':
    main()
