"""Two-command E IPC/render/logging smoke; outcomes are explicitly diagnostic."""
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
from .protocol import ROOT, read_config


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
    temp = Path(env.get('TMPDIR','/tmp'))/f'e-log-check-{os.getpid()}'; temp.mkdir(mode=0o700)
    auth = temp/'auth'; auth.write_bytes(secrets.token_bytes(32)); auth.chmod(0o600)
    address, ready = str(temp/'policy.sock'), temp/'ready.json'
    server = child = None
    try:
        with (output/'policy.log').open('w') as log:
            server = subprocess.Popen([sys.executable,'-u','-m','experiments.robotwin.scripts.f_policy_server',
                '--address',address,'--auth-file',str(auth),'--ready',str(ready),
                '--initial-model','--statistics',str(args.statistics.resolve())],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_json(output/'status.json', {'status':'running','pid':os.getpid(),'server_pid':server.pid,'gpu':args.gpu})
        deadline = time.monotonic()+180
        while not ready.exists():
            if server.poll() is not None or time.monotonic()>deadline: raise RuntimeError('E diagnostic policy did not start')
            time.sleep(.2)
        simulation_env = env.copy()
        if simulation_env.get('TORCH_EXTENSIONS_DIR'):
            simulation_env['TORCH_EXTENSIONS_DIR'] = str(Path(simulation_env['TORCH_EXTENSIONS_DIR']).with_name('robotwin'))
        with (output/'rollout.log').open('w') as log:
            child = subprocess.Popen([config['simulation_python'],'-u','-m','experiments.robotwin.scripts.f_rollout_device',
                '--render-pci',device[2],'--gpu-index',str(args.gpu),'--scenes',str(args.scenes.resolve()),
                '--seed','200000','--output',str(output),'--address',address,'--auth-file',str(auth),
                '--checkpoint-sha256','untrained-F-diagnostic','--conditions','clean','lens_dirt_s2_all_cameras',
                '--diagnostic-max-commands','2'], cwd=ROOT, env=simulation_env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
            code = child.wait(timeout=600)
        if code: raise RuntimeError(f'E diagnostic rollout exited {code}')
        records = []
        for condition in ('clean','lens_dirt_s2_all_cameras'):
            folder = output/condition/'200000'
            outcome = json.loads((folder/'outcome.json').read_text())
            assert outcome['diagnostic'] and outcome['status']=='valid' and outcome['queries']==1
            assert outcome['commands']<=2 and outcome['method']=='F_vae_latent128'
            attempt = folder/outcome['attempt']; query = attempt/'query_0000.npz'
            prediction = json.loads((attempt/'predictions.jsonl').read_text())
            with np.load(query) as data:
                diagnostics = json.loads((attempt/'visual_vae_first_query.json').read_text())
                assert set(diagnostics) == set(config['cameras'])
                assert all(v['latent_shape'] == [1,128,14,14] and np.isfinite(v['reconstruction_mse']) for v in diagnostics.values())
                assert data['policy_rgb'].shape==(3,224,224,3)
                np.testing.assert_array_equal(data['actions'],prediction['actions'])
                np.testing.assert_array_equal(data['state'],np.asarray(prediction['state'],np.float32))
                assert data['cameras'].tolist()==config['cameras'] and str(data['condition'])==condition
                assert all('raw_'+c in data for c in config['cameras'])
            records.append({'condition':condition,'queries':1,'commands':outcome['commands'],'query_sha256':sha256(query)})
        write_json(output/'status.json', {'status':'passed','diagnostic':True,'formal_rollouts':0,
                   'gpu':args.gpu,'gpu_uuid':device[1],'records':records,'updated_unix':time.time(),
                   'source_sha256': {name:sha256(Path(__file__).with_name(name)) for name in (
                       'model.py','visual_vae.py','f_policy_server.py','f_rollout.py','f_rollout_device.py',
                       'observations.py','corruptions.py','backend.py','protocol.py')}})
    finally:
        stop_process(child); stop_process(server)
        for path in temp.iterdir(): path.unlink()
        temp.rmdir()


if __name__ == '__main__': main()
