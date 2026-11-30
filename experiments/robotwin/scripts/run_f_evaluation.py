"""Run F's 180 new episodes and frozen-model diagnostics after verified training."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .audit_f_logging import audit as logging_audit
from .io_utils import sha256, write_json
from .protocol import EXP, ROOT, digest, read_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--b-root', type=Path, required=True)
    p.add_argument('--d-root', type=Path, required=True)
    p.add_argument('--d-source', type=Path, required=True)
    p.add_argument('--gpus', type=int, nargs='+', required=True)
    p.add_argument('--e-root', type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    lock = (root/'evaluation_job.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    read = lambda path: json.loads(path.read_text())
    config = read_config('experiment.json')
    training = read(root/'training_job_status.json')
    if training['status'] != 'completed' or training.get('exit_code') != 0:
        raise ValueError('Formal F training has not completed normally')
    final = root/'run/final.pt'
    assert sha256(final) == training['checkpoint_sha256']
    run = read(root/'run/run.json')
    assert run['config'] == config
    assert sha256(EXP/'scripts/model.py') == run['fingerprint']['model_sha256']
    assert sha256(EXP/'scripts/visual_vae.py') == run['fingerprint']['visual_vae_sha256']
    preflight = read(root/'closed_loop_check_v2/status.json')
    if preflight['status'] != 'passed' or not preflight['diagnostic'] or preflight['formal_rollouts'] != 0:
        raise ValueError('F IPC/logging preflight missing')
    for name, expected in preflight['source_sha256'].items():
        if sha256(EXP/'scripts'/name) != expected: raise ValueError(f'Preflight source drift: {name}')
    dependency = (ROOT/config['lerobot_source']).resolve()
    for name, expected in run['fingerprint']['lerobot_sources'].items():
        if sha256(dependency/name) != expected: raise ValueError(f'Model dependency drift: {name}')
    audit = logging_audit(args.d_source)
    write_json(root/'evaluation_source_audit.json', {**audit, 'd_source': str(args.d_source.resolve())})
    # Reject native simulator drift since the original paired protocol.
    provenance = read(args.b_root/'provenance.json')
    native = (ROOT/config['agentic_root']/'third_party/RoboTwin').resolve()
    assert subprocess.check_output(['git', '-C', str(native), 'rev-parse', 'HEAD'], text=True).strip() == config['robotwin_commit']
    for name, expected in provenance['native_source'].items():
        if sha256(native/name) != expected: raise ValueError(f'Native source drift: {name}')
    for name, expected in provenance['backbone'].items():
        if sha256((ROOT/config['backbone'])/name) != expected: raise ValueError(f'Initial backbone drift: {name}')
    manifest = {str(path): sha256(path) for folder in ('scripts', 'configs')
                for path in sorted((EXP/folder).glob('*')) if path.is_file()}
    manifest.update({str(native/name): expected for name,expected in provenance['native_source'].items()})
    manifest.update({str(dependency/name): expected for name,expected in run['fingerprint']['lerobot_sources'].items()})
    package_command = 'import importlib.metadata as m,json;print(json.dumps({d.metadata["Name"]:d.version for d in m.distributions()}))'
    packages = {key:json.loads(subprocess.check_output([python,'-c',package_command],text=True))
                for key,python in (('policy',config['training_python']),('robotwin',config['simulation_python']))}
    reference_packages = read(args.b_root/'evaluation_packages.json')
    if packages != reference_packages:
        differences = {key:{name:[old,packages[key].get(name)] for name,old in reference_packages[key].items()
                            if packages[key].get(name)!=old} for key in packages}
        raise ValueError(f'Historical B/D package inventory changed: {differences}')
    write_json(root/'evaluation_packages.json',packages)
    manifest['runtime_config_digest'] = digest(config)
    path = root/'evaluation_source_manifest.json'
    if path.exists() and read(path) != manifest: raise ValueError('Frozen F evaluation sources changed')
    write_json(path, manifest)
    # A selected card must have no compute process at admission (not just spare memory).
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    hardware = {int(line.split(',')[0]): line.split(',')[1].strip() for line in hardware.splitlines()}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if any(hardware[i] in apps for i in args.gpus): raise RuntimeError('Selected evaluation GPU is occupied')
    os.environ['CUDA_VISIBLE_DEVICES'] = hardware[args.gpus[0]]
    status = {'status': 'running', 'phase': 'evaluation', 'pid': os.getpid(), 'gpus': args.gpus,
              'checkpoint_sha256': training['checkpoint_sha256'], 'started_unix': time.time()}

    def update(**fields):
        status.update(fields, updated_unix=time.time()); write_json(root/'job_status.json', status)

    def run_module(module, arguments, logname):
        command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.'+module, *map(str, arguments)]
        with (root/logname).open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(child_pid=child.pid, command=command)
            code = child.wait()
        if code: raise RuntimeError(f'{module} exited {code}; see {logname}')

    try:
        update(phase='final_checkpoint_audit')
        run_module('audit_f_checkpoint', ['--checkpoint', final, '--output', root/'final_checkpoint_audit.json'], 'final_checkpoint_audit.log')
        final_audit = read(root/'final_checkpoint_audit.json')
        assert final_audit['completed_epochs'] == 50 and final_audit['step'] == 28200
        assert final_audit['sha256'] == training['checkpoint_sha256']
        update(phase='evaluation')
        run_module('prepare_f_scenes', ['--d-root', args.d_root, '--output', root/'initial_states.json'], 'evaluation_prepare.log')
        run_module('evaluate_parallel', ['--scenes', root/'initial_states.json', '--checkpoint', final,
                   '--output', root/'evaluation_20', '--gpus', *args.gpus], 'evaluation.log')
        update(phase='result_audit', evaluation_exit_code=0)
        run_module('audit_f_results', ['--root', root, '--b-root', args.b_root, '--d-root', args.d_root, '--e-root', args.e_root], 'result_audit.log')
        update(phase='latent_diagnostics')
        run_module('diagnose_f_latent', ['--root', root], 'latent_diagnostics.log')
        for path, expected in manifest.items():
            assert (digest(config) if path == 'runtime_config_digest' else sha256(path)) == expected
        for key,python in (('policy',config['training_python']),('robotwin',config['simulation_python'])):
            assert json.loads(subprocess.check_output([python,'-c',package_command],text=True)) == packages[key]
        update(status='completed', phase='experiments_completed', child_pid=None, exit_code=0,
               next='Publish and verify F report with B/E paired references')
    except BaseException:
        update(status='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__': main()
