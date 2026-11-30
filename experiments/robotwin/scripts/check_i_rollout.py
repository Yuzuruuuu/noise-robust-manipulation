"""Two-command I IPC/render/logging smoke; outcomes are explicitly diagnostic."""
import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .evaluate_parallel import stop_process
from .io_utils import sha256, write_json
from .i_protocol import ROOT, digest, read_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenes', type=Path, required=True)
    p.add_argument('--statistics', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    args = p.parse_args()
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    config = read_config('experiment.json')
    devices = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id,memory.free',
                                      '--format=csv,noheader,nounits'], text=True)
    device = next([x.strip() for x in line.split(',')] for line in devices.splitlines() if int(line.split(',')[0])==args.gpu)
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if device[1] in apps or float(device[3]) < 10000: raise RuntimeError('Diagnostic GPU is occupied')
    env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = device[1]
    temp = Path(env.get('TMPDIR','/tmp'))/f'i-log-check-{os.getpid()}'; temp.mkdir(mode=0o700)
    auth = temp/'auth'; auth.write_bytes(secrets.token_bytes(32)); auth.chmod(0o600)
    address, ready = str(temp/'policy.sock'), temp/'ready.json'
    server = child = None
    try:
        with (output/'policy.log').open('w') as log:
            server = subprocess.Popen([sys.executable,'-u','-m','experiments.robotwin.scripts.i_policy_server',
                '--address',address,'--auth-file',str(auth),'--ready',str(ready),
                '--initial-model','--statistics',str(args.statistics.resolve())],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(output/'status.json', {'status':'running','pid':os.getpid(),'server_pid':server.pid,'gpu':args.gpu})
        deadline = time.monotonic()+180
        while not ready.exists():
            if server.poll() is not None or time.monotonic()>deadline: raise RuntimeError('I diagnostic policy did not start')
            time.sleep(.2)
        simulation_env = env.copy()
        if simulation_env.get('TORCH_EXTENSIONS_DIR'):
            simulation_env['TORCH_EXTENSIONS_DIR'] = str(Path(simulation_env['TORCH_EXTENSIONS_DIR']).with_name('robotwin'))
        with (output/'rollout.log').open('w') as log:
            child = subprocess.Popen([os.environ['I_SIMULATION_PYTHON'],'-u','-m','experiments.robotwin.scripts.i_rollout_device',
                '--render-pci',device[2],'--gpu-index',str(args.gpu),'--scenes',str(args.scenes.resolve()),
                '--seed','200000','--output',str(output),'--address',address,'--auth-file',str(auth),
                '--checkpoint-sha256','untrained-I-diagnostic','--conditions','clean','lens_dirt_s2_all_cameras',
                '--diagnostic-max-commands','2'], cwd=ROOT, env=simulation_env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
            code = child.wait(timeout=600)
        if code: raise RuntimeError(f'I diagnostic rollout exited {code}')
        records = []
        for condition in ('clean','lens_dirt_s2_all_cameras'):
            folder = output/condition/'200000'
            outcome = json.loads((folder/'outcome.json').read_text())
            assert outcome['diagnostic'] and outcome['status']=='valid' and outcome['queries']==1
            assert outcome['commands']<=2 and outcome['method']=='I_lowrank_augmentation_bbox'
            attempt = folder/outcome['attempt']
            prediction = json.loads((attempt/'predictions.jsonl').read_text())
            actions=np.asarray(prediction['actions'])
            assert actions.shape==(8,14) and np.isfinite(actions).all()
            with np.load(attempt/'trajectory.npz') as data:
                assert data['action'].shape==(outcome['commands'],14) and np.isfinite(data['action']).all()
            import cv2
            from .observations import ObservationAdapter
            from .corruptions import RGBCorruptor
            from .i_protocol import conditions
            from .backend import assert_same_snapshot
            frozen=json.loads(args.scenes.read_text())['scenes'][0]
            assert_same_snapshot(json.loads((attempt/'initial_state.json').read_text()),frozen['initial_state'])
            adapter=ObservationAdapter(config,json.loads(args.statistics.read_text()),'cpu')
            raw=cv2.cvtColor(cv2.imread(str(attempt/'initial_raw.png')),cv2.COLOR_BGR2RGB)
            observed=cv2.cvtColor(cv2.imread(str(attempt/'initial_policy_input.png')),cv2.COLOR_BGR2RGB)
            spec=read_config('corruptions.json'); c=next(c for c in conditions(spec) if c['id']==condition)
            views={name:adapter.simulator_frame(frame) for name,frame in zip(config['cameras'],np.split(raw,3,axis=1))}
            expected=np.concatenate(list(RGBCorruptor(c,500000,spec).apply_views(views,0).values()),axis=1)
            np.testing.assert_array_equal(observed,expected)
            from .audit_i_execution import verify_execution
            execution = verify_execution(attempt, outcome)
            records.append({'execution':execution, 'condition':condition,'queries':1,'commands':outcome['commands'],
                            'initial_input_sha256':sha256(attempt/'initial_policy_input.png'),
                            'actual_noise_pixels_verified':True,'frozen_initial_state_verified':True})
        write_json(output/'status.json', {'status':'passed','diagnostic':True,'formal_rollouts':0,
                   'config_sha256':digest(config),
                   'gpu':args.gpu,'gpu_uuid':device[1],'records':records,'updated_unix':time.time(),
                   'source_sha256': {name:sha256(Path(__file__).with_name(name)) for name in (
                       'i_model.py','i_policy_server.py','i_rollout.py','i_rollout_device.py',
                       'observations.py','corruptions.py','backend.py','i_protocol.py')}})
    finally:
        stop_process(child); stop_process(server)
        for path in temp.iterdir(): path.unlink()
        temp.rmdir()


if __name__ == '__main__': main()
