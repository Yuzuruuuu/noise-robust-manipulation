"""Matched PushT A/G training; no validation or checkpoint selection."""
import argparse
import os
import platform
import time
import torch
from .common import EXP, ROOT, configure, seed_all, sha256, read_json, write_json, lock
from .g_model import GROUPS, output, EPOCHS, BATCHES, STEPS, g_config, training_data, make_model, lr_at, grad_stats, training_loss
from .model import loader, processors, optimizer_for
from .train import save_checkpoint, restore_checkpoint


def manifest(create=False):
    path = OUT / 'source_manifest.json'
    if create and not path.exists():
        historical = read_json(EXP / 'manifest.json')['locked_files']
        inputs = {k: v for k, v in historical.items() if k.startswith(('data/pusht_lerobot/train/', 'cache/dinov3-'))
                  or k in ['experiments/pusht_lowrank/configs/common_initialization.pt', 'experiments/pusht_lowrank/configs/train.json']}
        for k, v in inputs.items():
            assert sha256(ROOT / k) == v, k
        paths = [EXP / 'scripts' / n for n in ['g_model.py', 'g_train.py', 'g_check.py', 'e_model.py', 'model.py', 'common.py', 'architecture.py', 'train.py']]
        paths += [EXP / 'configs/G_full_dinov3_large.json']
        paths += [p for p in (ROOT / 'cache/dinov3-vitl16-pretrain-lvd1689m').glob('*') if p.is_file()]
        paths += list((ROOT / 'third_party/lerobot/src/lerobot/policies/dinoact').glob('*.py'))
        paths += list((ROOT / 'third_party/lerobot/src/lerobot/policies/act').glob('*.py'))
        for p in paths:
            inputs[str(p.relative_to(ROOT))] = sha256(p)
        write_json(path, {'locked_files': inputs, 'torch': torch.__version__, 'python': platform.python_version(),
                         'dataset_note': 'B training data only, no validation object or evaluation-based selection'})
    frozen = read_json(path)
    for p, digest in frozen['locked_files'].items():
        assert sha256(ROOT / p) == digest, f'Frozen input changed: {p}'
    return sha256(path)


def train(resume=False):
    configure()
    digest = manifest(create=True)
    preflight = read_json(OUT / 'preflight.json')
    assert preflight['passed'] and preflight['manifest_hash'] == digest
    cfg = g_config()
    cfg.policy.device = 'cuda'
    dataset = training_data(cfg)
    pre, post = processors(cfg, dataset)
    pre.save_pretrained(OUT / 'processors')
    post.save_pretrained(OUT / 'processors')
    cfg.policy.device = 'cpu'
    model = make_model(cfg, GROUP)
    optimizer = optimizer_for(model)
    noise = torch.Generator().manual_seed(42)
    seed_all(42)
    latest = OUT / 'checkpoints/latest.pt'
    if latest.exists() and not resume:
        raise RuntimeError('Existing A/G run: verify old process exit and use --resume')
    state = dict(group=GROUP, manifest_hash=digest, epoch=1, next_batch=0, step=0, history=[], totals={}, source_frames=0)
    if resume:
        state = restore_checkpoint(latest, model, optimizer, noise, digest, GROUP)
    write_json(OUT / 'runtime.json', dict(pid=os.getpid(), start_time=time.time(), resume=resume,
               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, batch_size=64, epochs=EPOCHS, total_steps=STEPS, validation=False,
               manifest_hash=digest))
    with (OUT / 'updates.jsonl').open('a', buffering=1) as log:
        def emit(metrics):
            import json
            row = dict(run_id=RUN_ID, total_steps=STEPS, total_epochs=EPOCHS, timestamp=time.time(), **metrics)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            write_json(OUT / 'status.json', row)
            print(row, flush=True)
        emit(dict(step=state['step'], epoch=state['step']/BATCHES, status='running'))
        while state['epoch'] <= EPOCHS:
            epoch = state['epoch']
            start = time.monotonic()
            permutation = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42 + epoch))
            if 'permutation' in state:
                assert torch.equal(state['permutation'], permutation)
            state['permutation'] = permutation
            batches = loader(dataset, cfg, indices=permutation[state['next_batch']*64:].tolist(), seed=42+epoch)
            model.train()
            torch.cuda.reset_peak_memory_stats()
            for batch_id, batch in enumerate(batches, state['next_batch']):
                lr = lr_at(state['step'])
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
                optimizer.zero_grad(set_to_none=True)
                loss, values = training_loss(model, pre(batch), 'A_full', state['step'], epoch, noise)
                assert torch.isfinite(loss)
                loss.backward()
                norms = grad_stats(model) if (state['step']+1) % 50 == 0 or state['step'] < 4 else None
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
                optimizer.step()
                state['step'] += 1
                state['next_batch'] = batch_id+1
                state['source_frames'] += len(batch['index'])
                for k, v in {**values, 'grad_norm':float(norm)}.items():
                    state['totals'][k] = state['totals'].get(k, 0.) + v
                if norms is not None or state['next_batch'] == BATCHES:
                    emit(dict(step=state['step'], epoch=state['step']/BATCHES, status='running', lr=lr,
                              batch_source_frames=len(batch['index']), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                              gradients=norms, **values))
                if state['step'] % 500 == 0:
                    save_checkpoint(latest, model, optimizer, state, noise)
            assert state['step'] == epoch*BATCHES and state['source_frames'] == len(dataset)
            row = dict(epoch=epoch, step=state['step'], source_frames=state['source_frames'], final_batch_source_frames=len(batch['index']),
                       wall_seconds=time.monotonic()-start, lr_end=lr,
                       **{k:v/BATCHES for k,v in state['totals'].items()})
            state['history'].append(row)
            state.update(epoch=epoch+1, next_batch=0, totals={}, source_frames=0)
            state.pop('permutation')
            save_checkpoint(latest, model, optimizer, state, noise)
            if epoch % 10 == 0:
                os.link(latest, OUT / f'checkpoints/epoch_{epoch:03d}.pt')
            write_json(OUT / 'history.json', state['history'])
        assert state['step'] == STEPS and len(state['history']) == EPOCHS
        final = OUT / 'checkpoints/epoch_050.pt'
        write_json(OUT / 'selection.json', dict(epoch=50, step=STEPS, selection='last', checkpoint='checkpoints/epoch_050.pt', sha256=sha256(final)))
        emit(dict(step=STEPS, epoch=50, status='completed', checkpoint=str(final)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--group', choices=GROUPS, required=True)
    args = parser.parse_args()
    GROUP = args.group
    OUT = output(GROUP)
    RUN_ID = 'pusht-g-' + GROUP + '-seed42-v1'
    with lock(OUT / 'train.lock'):
        train(args.resume)
