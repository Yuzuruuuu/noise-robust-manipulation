"""V2: clean + all-camera L1/L2，复用匹配结果并跨 GPU 按场景动态调度。"""
import argparse
import concurrent.futures
import fcntl
import json
import os
import queue
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from .evaluate import summarize
from .io_utils import sha256, write_json
from .i_protocol import EXP, ROOT, conditions, digest, read_config

CORE_FILES = ('i_evaluate.py', 'i_protocol.py', 'i_rollout_device.py', 'i_rollout.py', 'i_policy_server.py', 'corruptions.py', 'observations.py', 'i_model.py', 'i_act_forward.py', 'i_bbox.py', 'backend.py')


def select_conditions(plan, noise):
    if plan.get('kind') == 'native_background':
        from .native_background import native_conditions
        return native_conditions(plan)
    if plan['scope'] != 'all_cameras' or plan['severities'] != [1, 2] or not plan['include_clean']:
        raise ValueError('V2 requires clean plus all-camera L1/L2 only')
    selected = [c for c in conditions(noise) if c['id'] == 'clean' or (
        c['scope'] == plan['scope'] and c['severity'] in plan['severities'] and c['family'] in plan['families'])]
    if plan['scene_count'] < 1 or len(selected) != 9 or plan['scene_count'] * len(selected) != plan['rollout_count']:
        raise ValueError('Requires 9 conditions and scene_count × 9 rollouts')
    return selected


def validate_outcome(record, condition, seed, signature):
    if record['status'] != 'valid' or record['diagnostic'] or type(record['success']) is not bool:
        raise ValueError('Invalid/diagnostic rollout cannot be reused or summarized')
    if record['checkpoint_sha256'] != signature['checkpoint_sha256'] or record['condition'] != condition or record['seed'] != seed:
        raise ValueError('Rollout checkpoint/condition/seed mismatch')
    ev = signature['config']['evaluation']
    if record['corruption_seed'] != ev['corruption_seed_offset'] + seed or record['policy_seed'] != ev['policy_seed_offset'] + seed:
        raise ValueError('Rollout RNG protocol mismatch')


def import_matching(legacy, output, signature, scenes):
    original = json.loads((legacy / 'evaluation_config.json').read_text())
    for key in ('config', 'checkpoint_sha256', 'scene_sha256', 'corruption_sha256', 'code_sha256', 'policy_device'):
        if original[key] != signature[key]:
            raise ValueError(f'Cannot reuse legacy results with different {key}')
    old_conditions = {c['id']: c for c in original['conditions']}
    from .backend import assert_same_snapshot
    reused = []
    for condition in signature['conditions']:
        if old_conditions.get(condition['id']) != condition:
            raise ValueError('Legacy condition parameters differ')
        for scene in scenes:
            source = legacy / condition['id'] / str(scene['seed'])
            target = output / condition['id'] / str(scene['seed'])
            if not (source / 'outcome.json').exists():
                continue
            record = json.loads((source / 'outcome.json').read_text())
            validate_outcome(record, condition, scene['seed'], signature)
            attempt = source / record['attempt']
            assert_same_snapshot(json.loads((attempt / 'initial_state.json').read_text()), scene['initial_state'])
            for artifact in ('initial_policy_input.png', 'policy_input.mp4', 'trajectory.npz', 'final_state.json'):
                if not (attempt / artifact).is_file():
                    raise ValueError(f'Missing legacy artifact: {attempt/artifact}')
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(source.resolve(), target_is_directory=True)
            elif target.resolve() != source.resolve():
                raise ValueError('Reuse destination is already populated by another result')
            reused.append({'seed': scene['seed'], 'condition': condition['id'], 'source': str(source.resolve()),
                           'outcome_sha256': sha256(source / 'outcome.json')})
    write_json(output / 'reuse_manifest.json', {'policy': 'all completed matching conditions regardless of success',
               'count': len(reused), 'legacy_signature_sha256': sha256(legacy / 'evaluation_config.json'), 'records': reused})
    return reused


def progress(output, scenes, selected, signature):
    count, paired, pending = 0, 0, []
    for scene in scenes:
        n = 0
        for condition in selected:
            path = output / condition['id'] / str(scene['seed']) / 'outcome.json'
            if path.exists():
                validate_outcome(json.loads(path.read_text()), condition, scene['seed'], signature)
                n += 1
        count += n
        if n == len(selected):
            paired += 1
        else:
            pending.append(scene)
    return count, paired, pending


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reuse-from', type=Path)
    parser.add_argument('--plan', type=Path, default=EXP / 'configs/evaluation_v2.json')
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--import-only', action='store_true')
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        raise ValueError('Duplicate GPU selection')
    config, noise = read_config('experiment.json'), read_config('corruptions.json')
    if config['method'] != 'I_lowrank_augmentation_bbox' or args.reuse_from:
        raise ValueError('I requires new final-checkpoint rollouts; legacy reuse forbidden')
    if json.loads(args.plan.read_text()) != read_config('evaluation_v2.json'):
        raise ValueError('I requires the frozen 180-episode evaluation plan')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'coordinator.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    is_e = config['method'] == 'E_lowrank_patch_weight'
    is_f = config['method'] == 'F_vae_latent128'
    is_g = config['method'] == 'G_full_dinov3_large'
    if (is_e or is_f or is_g) and args.reuse_from:
        raise ValueError('E requires new rollouts; --reuse-from is forbidden')
    plan = json.loads(args.plan.read_text())
    if config['evaluation']['scene_count'] != plan['scene_count']:
        raise ValueError('Evaluation plan and runtime scene counts differ')
    selected = select_conditions(plan, noise)
    if (is_e or is_f or is_g) and (plan['scene_count'] != 20 or plan['rollout_count'] != 180 or plan.get('kind')):
        raise ValueError('E requires the frozen 20-scene, 9-condition D protocol')
    frozen = json.loads(args.scenes.read_text()); scenes = frozen['scenes']
    seeds = list(range(config['evaluation']['scene_seed_start'], config['evaluation']['scene_seed_start'] + plan['scene_count']))
    if frozen['config_sha256'] != digest(config) or [s['seed'] for s in scenes] != seeds:
        raise ValueError('Frozen initial states mismatch')
    signature = {'config': config, 'checkpoint_sha256': sha256(args.checkpoint), 'scene_sha256': sha256(args.scenes),
                 'conditions': selected, 'diagnostic_max_commands': None, 'policy_device': 'cuda', 'scene_seeds': seeds,
                 'corruption_sha256': digest(noise), 'code_sha256': {n: sha256(Path(__file__).with_name(n)) for n in CORE_FILES},
                 'evaluation_protocol': plan}
    if is_e:
        for name in ('e_policy_server.py', 'e_rollout.py', 'e_rollout_device.py', 'patch_weight.py', 'i_protocol.py'):
            signature['code_sha256'][name] = sha256(Path(__file__).with_name(name))
    if is_f:
        for name in ('f_policy_server.py', 'f_rollout.py', 'f_rollout_device.py', 'visual_vae.py', 'i_protocol.py'):
            signature['code_sha256'][name] = sha256(Path(__file__).with_name(name))
    if is_g:
        for name in ('g_policy_server.py', 'g_rollout.py', 'g_rollout_device.py', 'i_protocol.py'):
            signature['code_sha256'][name] = sha256(Path(__file__).with_name(name))
    if plan.get('kind') == 'native_background':
        ev = config['evaluation']
        for k in ('scene_seed_start', 'scene_count', 'policy_seed_offset', 'bootstrap_replicates', 'bootstrap_seed'):
            if ev[k] != plan[k]:
                raise ValueError(f'Native plan and runtime differ: {k}')
        if ev['corruption_seed_offset'] != plan['appearance_seed_offset']:
            raise ValueError('Native appearance seed offset differs')
        signature['code_sha256']['native_background.py'] = sha256(Path(__file__).with_name('native_background.py'))
    sig_path = output / 'evaluation_config.json'
    if sig_path.exists() and json.loads(sig_path.read_text()) != signature:
        raise ValueError('Existing V2 output has a different scientific protocol')
    write_json(sig_path, signature)

    def check_sources():
        for name, pin in signature['code_sha256'].items():
            if sha256(Path(__file__).with_name(name)) != pin:
                raise RuntimeError(f'Frozen evaluation source changed: {name}')

    reused = import_matching(args.reuse_from.resolve(), output, signature, scenes) if args.reuse_from else []
    total = len(scenes) * len(selected)
    count, paired, pending = progress(output, scenes, selected, signature)
    status = {'phase': 'prepared', 'status': 'prepared', 'protocol': plan['version'], 'pid': os.getpid(),
              'total': total, 'completed': count, 'scenes_total': len(scenes), 'scenes_completed': paired,
              'reused_rollouts': len(reused), 'started_unix': time.time(), 'workers': {}}
    write_json(output / 'status.json', {**status, 'updated_unix': time.time()})
    print(json.dumps({'reused': len(reused), 'completed': count, 'total': total, 'pending_scenes': len(pending)}), flush=True)
    if args.import_only:
        return
    hardware = {}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True)
    occupied = {line.split(',')[0].strip() for line in apps.splitlines() if line.strip()}
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,memory.free', '--format=csv,noheader,nounits'], text=True)
    for line in result.splitlines():
        index, uuid, pci, free = [s.strip() for s in line.split(',')]
        if int(index) in args.gpus:
            if uuid in occupied or float(free) < 10000:
                raise RuntimeError(f'GPU {index} has less than 10000 MiB free; refusing to crowd another job')
            hardware[int(index)] = {'index': int(index), 'uuid': uuid, 'pci': pci, 'free_mib_before_start': float(free)}
    if set(hardware) != set(args.gpus):
        raise ValueError('Requested GPU missing from inventory')
    write_json(output / f'execution_{int(time.time())}.json', {'hardware': hardware, 'protocol': plan,
               'wrapper_sha256': sha256(Path(__file__).with_name('i_rollout_device.py')), 'coordinator_sha256': sha256(Path(__file__))})
    jobs = queue.Queue()
    for scene in pending: jobs.put(scene)
    cancel = threading.Event(); mutex = threading.Lock()

    def update_worker(index, **fields):
        with mutex:
            status['workers'].setdefault(str(index), dict(hardware[index])).update(**fields)

    def worker(index):
        device = hardware[index]
        env = os.environ.copy(); env['CUDA_VISIBLE_DEVICES'] = device['uuid']
        temporary = Path(env.get('TMPDIR', '/tmp')) / f'rwb-v2-{os.getpid()}-{index}'
        temporary.mkdir(mode=0o700)
        auth = temporary / 'auth'; auth.write_bytes(secrets.token_bytes(32)); auth.chmod(0o600)
        address, ready = str(temporary / 'policy.sock'), temporary / 'ready.json'
        logdir = output / 'workers' / f'gpu{index}'; logdir.mkdir(parents=True, exist_ok=True)
        server = child = None
        try:
            with (logdir / 'policy.log').open('a') as log:
                command = [sys.executable, '-u', '-m', 'experiments.robotwin.scripts.i_policy_server', '--address', address,
                           '--auth-file', str(auth), '--ready', str(ready), '--checkpoint', str(args.checkpoint.resolve())]
                if is_e:
                    command[3] = 'experiments.robotwin.scripts.e_policy_server'
                if is_f:
                    command[3] = 'experiments.robotwin.scripts.f_policy_server'
                if is_g:
                    command[3] = 'experiments.robotwin.scripts.g_policy_server'
                if plan.get('kind') == 'native_background':
                    command += ['--native-plan', str(args.plan.resolve())]
                check_sources()
                server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            update_worker(index, status='starting', server_pid=server.pid)
            deadline = time.monotonic() + 180
            while not ready.exists():
                if cancel.is_set(): return
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f'GPU {index} policy failed to start')
                time.sleep(.2)
            ready_data = json.loads(ready.read_text())
            for name, pin in ready_data['policy_sources'].items():
                if signature['code_sha256'][name] != pin:
                    raise RuntimeError(f'Policy server source mismatch: {name}')
            simulation_env = env.copy()
            if simulation_env.get('TORCH_EXTENSIONS_DIR'):
                simulation_env['TORCH_EXTENSIONS_DIR'] = str(Path(simulation_env['TORCH_EXTENSIONS_DIR']).with_name('robotwin'))
            while not cancel.is_set():
                try: scene = jobs.get_nowait()
                except queue.Empty: break
                update_worker(index, status='evaluating', scene_seed=scene['seed'])
                command = [os.environ['I_SIMULATION_PYTHON'], '-u', '-m', 'experiments.robotwin.scripts.i_rollout_device',
                           '--render-pci', device['pci'], '--gpu-index', str(index), '--scenes', str(args.scenes.resolve()),
                           '--seed', str(scene['seed']), '--output', str(output), '--address', address, '--auth-file', str(auth),
                           '--checkpoint-sha256', signature['checkpoint_sha256'], '--conditions', *[c['id'] for c in selected]]
                if is_e:
                    command[3] = 'experiments.robotwin.scripts.e_rollout_device'
                if is_f:
                    command[3] = 'experiments.robotwin.scripts.f_rollout_device'
                if is_g:
                    command[3] = 'experiments.robotwin.scripts.g_rollout_device'
                if plan.get('kind') == 'native_background':
                    command += ['--native-plan', str(args.plan.resolve())]
                for retry in range(3):
                    with (logdir / f"scene_{scene['seed']}_retry{retry}.log").open('a') as log:
                        check_sources()
                        child = subprocess.Popen(command, cwd=ROOT, env=simulation_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        update_worker(index, worker_pid=child.pid, retry=retry)
                        deadline = time.monotonic() + 3600
                        while child.poll() is None and not cancel.is_set() and time.monotonic() < deadline:
                            time.sleep(1)
                        if child.poll() is None:
                            stop_process(child)
                        code = child.returncode
                    if cancel.is_set(): return
                    if code == 0: break
                    if server.poll() is not None:
                        raise RuntimeError(f'GPU {index} policy exited unexpectedly')
                else:
                    raise RuntimeError(f"GPU {index}, scene {scene['seed']} failed 3 infrastructure attempts")
                jobs.task_done()
                update_worker(index, last_completed_scene=scene['seed'], worker_pid=None)
            update_worker(index, status='complete', worker_pid=None)
        except BaseException as error:
            update_worker(index, status='failed', error=repr(error))
            cancel.set()
            raise
        finally:
            stop_process(child); stop_process(server)
            for path in temporary.iterdir(): path.unlink()
            temporary.rmdir()

    def terminate(signum, frame):
        cancel.set()
        raise KeyboardInterrupt(f'Signal {signum}')

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=len(args.gpus))
    try:
        futures = [executor.submit(worker, i) for i in args.gpus]
        while True:
            for future in futures:
                if future.done() and future.exception() is not None:
                    raise future.exception()
            count, paired, _ = progress(output, scenes, selected, signature)
            with mutex:
                status.update(phase='evaluation', status='evaluating', completed=count, scenes_completed=paired, updated_unix=time.time())
                write_json(output / 'status.json', status)
            if all(f.done() for f in futures):
                # A worker may finish after this iteration's progress scan.
                count, paired, _ = progress(output, scenes, selected, signature)
                status.update(completed=count, scenes_completed=paired)
                break
            time.sleep(10)
        if count != total:
            raise RuntimeError(f'Only {count}/{total} valid rollouts after workers exited')
        check_sources()
        summary = summarize(output, scenes, selected, config)
        summary['evaluation_protocol'] = plan
        summary['reused_rollouts'] = len(reused)
        write_json(output / 'summary.json', summary)
        status.update(phase='complete', status='complete', updated_unix=time.time())
        write_json(output / 'status.json', status)
    except BaseException as error:
        cancel.set()
        status.update(phase='failed', status='failed', error=repr(error), traceback=traceback.format_exc(), updated_unix=time.time())
        write_json(output / 'status.json', status)
        raise
    finally:
        cancel.set(); executor.shutdown(wait=True); lock.close()


if __name__ == '__main__':
    main()
