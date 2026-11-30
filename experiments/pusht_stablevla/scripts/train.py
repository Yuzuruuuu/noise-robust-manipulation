"""100-epoch FP32 training with exact resume, no validation or best selection."""
import argparse
import os
from pathlib import Path
import time
import torch
from .common import (EXP, METHOD, EPOCHS, BATCHES, STEPS, configure, seed_all,
                     rng_state, restore_rng, preserve_rng, run_dir, learning_rate,
                     write_json, read_json, lock, sha256)
from .model import (config, dataset, loader, processors, build_model, optimizer_for,
                    training_loss, Predictor)
from .prepare import verify_manifest


def save_checkpoint(path, model, optimizer, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save({**state, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'rng': rng_state()}, tmp)
    os.replace(tmp, path)


def restore_checkpoint(path, model, optimizer, manifest_hash):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['manifest_hash'] != manifest_hash or state['method'] != METHOD:
        raise RuntimeError('Checkpoint method/manifest mismatch')
    model.load_state_dict(state.pop('model'), strict=True)
    optimizer.load_state_dict(state.pop('optimizer'))
    restore_rng(state.pop('rng'))
    return state


def train(resume=False, target_epochs=EPOCHS, stop_step=None, device='cuda'):
    if not 1 <= target_epochs <= EPOCHS:
        raise ValueError('Target epochs must be 1..100; the LR schedule always spans 100')
    if stop_step is not None and not 1 <= stop_step <= STEPS:
        raise ValueError('stop-step must be within the fixed training budget')
    configure()
    manifest_hash = verify_manifest()
    cfg = config(device)
    method = read_json(EXP / 'configs/method.json')
    train_set = dataset(cfg)
    pre, post = processors(cfg)
    out = run_dir()
    latest = out / 'checkpoints/latest.pt'
    if latest.exists() and not resume:
        raise RuntimeError('Existing training; pass --resume')
    if resume and not latest.is_file():
        raise FileNotFoundError(latest)
    model = build_model(cfg)
    optimizer = optimizer_for(model)
    seed_all(42)
    state = {'method': METHOD, 'manifest_hash': manifest_hash, 'epoch': 1, 'next_batch': 0,
             'step': 0, 'history': [], 'totals': {}, 'epoch_train_seconds': 0.,
             'train_seconds': 0., 'epoch_peak_cuda_bytes': 0, 'epoch_source_frames': 0}
    if resume:
        state = restore_checkpoint(latest, model, optimizer, manifest_hash)
    if stop_step is not None and stop_step <= state['step']:
        raise ValueError('stop-step must exceed the restored global step')
    cuda = torch.device(device).type == 'cuda'
    write_json(out / 'runtime.json', {
        'pid': os.getpid(), 'device': device, 'torch': torch.__version__, 'start_time': time.time(),
        'gpu': torch.cuda.get_device_name(device) if cuda else None,
        'resume': resume, 'manifest_hash': manifest_hash, 'batch_size': cfg.batch_size,
        'gradient_accumulation_steps': 1, 'updates_per_epoch': BATCHES, 'total_updates': STEPS,
        'validation_enabled': False, 'precision': 'float32', 'deterministic_algorithms': True,
    })
    while state['epoch'] <= target_epochs:
        epoch = state['epoch']
        permutation = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(42 + epoch))
        if 'permutation' in state and not torch.equal(state['permutation'], permutation):
            raise RuntimeError('Resume permutation mismatch')
        state['permutation'] = permutation
        offset = state['next_batch'] * cfg.batch_size
        batches = loader(train_set, cfg, permutation[offset:].tolist(), seed=42 + epoch)
        model.train()
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        for batch_number, batch in enumerate(batches, state['next_batch']):
            begin = time.monotonic()
            lr = learning_rate(state['step'])
            for group in optimizer.param_groups:
                group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = training_loss(model, pre(batch))
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {state["step"]}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            if cuda:
                torch.cuda.synchronize(device)
                state['epoch_peak_cuda_bytes'] = max(state['epoch_peak_cuda_bytes'],
                                                     torch.cuda.max_memory_allocated(device))
            seconds = time.monotonic() - begin
            state['epoch_train_seconds'] += seconds
            state['train_seconds'] += seconds
            state['step'] += 1
            state['epoch_source_frames'] += len(batch['index'])
            state['next_batch'] = batch_number + 1
            for key, value in {**metrics, 'grad_norm': float(norm)}.items():
                state['totals'][key] = state['totals'].get(key, 0.) + value
            if state['step'] % 50 == 0 or state['step'] <= 2:
                progress = {'stage': 'training', 'epoch': epoch, 'batch': state['next_batch'],
                            'step': state['step'], 'total_steps': STEPS, 'lr': lr,
                            'timestamp': time.time(), 'update_seconds': seconds,
                            'peak_cuda_bytes': state['epoch_peak_cuda_bytes'], **metrics}
                write_json(out / 'status.json', progress)
                print(progress, flush=True)
            if state['step'] % 500 == 0 or state['step'] == stop_step:
                save_checkpoint(latest, model, optimizer, state)
            if state['step'] == stop_step:
                write_json(out / 'status.json', {'stage': 'stopped_at_requested_step',
                           'epoch': epoch, 'step': state['step'], 'total_steps': STEPS})
                return
        assert state['next_batch'] == BATCHES and state['step'] == epoch * BATCHES
        assert state['epoch_source_frames'] == len(train_set)
        row = {'epoch': epoch, 'step': state['step'], 'train_seconds': state['epoch_train_seconds'],
               'source_frames': state['epoch_source_frames'], 'final_batch_source_frames': len(train_set) % cfg.batch_size or cfg.batch_size,
               'peak_cuda_bytes': state['epoch_peak_cuda_bytes'],
               'lr_start': learning_rate((epoch - 1) * BATCHES), 'lr_end': learning_rate(epoch * BATCHES - 1),
               **{k: v / BATCHES for k, v in state['totals'].items()}}
        # Simulation monitoring is diagnostic only. There is no validation dataset.
        if epoch % method['monitor_every_epochs'] == 0:
            with preserve_rng():
                from .rollout import run_episode
                predictor = Predictor(model, pre, post)
                start = method['monitor_seed_start']
                monitor = [run_episode(predictor, seed, 'original',
                           record_path=out / f'monitor/epoch_{epoch:03d}/{seed}.json')
                           for seed in range(start, start + method['monitor_count'])]
                row['monitor_original_success_rate'] = sum(r['success_reach'] for r in monitor) / len(monitor)
        state['history'].append(row)
        state.update(epoch=epoch + 1, next_batch=0, totals={}, epoch_train_seconds=0.,
                     epoch_peak_cuda_bytes=0, epoch_source_frames=0)
        state.pop('permutation')
        save_checkpoint(latest, model, optimizer, state)
        if epoch == 2 or epoch % 10 == 0:
            retained = out / f'checkpoints/epoch_{epoch:03d}.pt'
            if not retained.exists():
                os.link(latest, retained)
        write_json(out / 'history.json', state['history'])
        print(row, flush=True)
    if state['step'] == STEPS and state['epoch'] == EPOCHS + 1:
        final = out / 'checkpoints/epoch_100.pt'
        write_json(out / 'selection.json', {'epoch': EPOCHS, 'step': STEPS, 'selection': 'last',
                   'checkpoint': str(final.relative_to(out)), 'sha256': sha256(final)})
        write_json(out / 'status.json', {'stage': 'trained', 'epoch': EPOCHS, 'step': STEPS})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--epochs', type=int, default=EPOCHS, help='Stop after this epoch, retain the 100-epoch LR schedule')
    p.add_argument('--stop-step', type=int)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    with lock(run_dir() / 'train.lock'):
        train(args.resume, args.epochs, args.stop_step, args.device)
