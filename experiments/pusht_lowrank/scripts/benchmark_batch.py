"""Compare real training throughput without writing any training state."""
import argparse
import gc
import json
import os
from pathlib import Path
import time

import torch

from .common import EXP, GROUPS, configure, restore_rng, run_dir, write_json
from .model import config, datasets, loader, processors, build_model, optimizer_for, training_loss


def benchmark(group, batch_size, repeat, barrier, checkpoint_root=None):
    configure()
    output = Path(barrier).parent / f'round_{repeat}_{group}_bs{batch_size}.json'
    result = {'group': group, 'batch_size': batch_size, 'repeat': repeat,
              'pid': os.getpid(), 'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
              'warmup_samples': 256, 'measured_samples': 2048,
              'scope': 'Disposable training copy; existing checkpoints are read-only',
              'started_at': time.time(),
              'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}
    free, total = torch.cuda.mem_get_info()
    # Keep at least 2 GiB available for the already running shared GPU jobs.
    budget = free - 2 * 1024**3
    assert budget > 4 * 1024**3
    torch.cuda.set_per_process_memory_fraction(min(.95, budget / total))
    result['memory_budget_bytes'] = budget
    try:
        cfg = config()
        cfg.batch_size = batch_size
        train_set, _ = datasets(cfg)
        pre, _ = processors(cfg, train_set)
        checkpoint = (Path(checkpoint_root)/group/'seed_42' if checkpoint_root else run_dir(group)) / 'checkpoints/latest.pt'
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        result['checkpoint'] = str(checkpoint)
        result['checkpoint_step'] = state['step']
        result['checkpoint_epoch'] = state['epoch']
        model = build_model(cfg, group, initialize=False)
        model.load_state_dict(state.pop('model'))
        optimizer = optimizer_for(model)
        optimizer.load_state_dict(state.pop('optimizer'))
        noise = torch.Generator()
        noise.set_state(state['noise_rng'])
        restore_rng(state['rng'])
        gc.collect()
        order = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(42 + state['epoch']))
        batches = loader(train_set, cfg, indices=order[:2304].tolist(), seed=42+state['epoch'])
        model.train()
        barrier = Path(barrier)
        write_json(barrier / f'{group}.ready.json', {'pid': os.getpid()})
        wait_begin = time.monotonic()
        while not (barrier / 'release.json').exists():
            if time.monotonic()-wait_begin > 300:
                raise TimeoutError('Benchmark release barrier timeout')
            time.sleep(.1)
        iterator = iter(batches)
        warmup_updates = 256 // batch_size
        measured_updates = 2048 // batch_size
        result['measured_updates'] = measured_updates
        update_seconds = []
        for i in range(warmup_updates + measured_updates):
            if i == warmup_updates:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                measured_start = time.monotonic()
            batch = next(iterator)
            begin = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = training_loss(model, pre(batch), group, state['step'], state['epoch'], noise)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite benchmark loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            if i >= warmup_updates:
                update_seconds.append(time.monotonic() - begin)
        elapsed = time.monotonic() - measured_start
        result.update(complete=True, elapsed_seconds=elapsed,
                      samples_per_second=2048/elapsed,
                      training_seconds=sum(update_seconds),
                      data_wait_seconds=max(0., elapsed-sum(update_seconds)),
                      mean_update_seconds=sum(update_seconds)/len(update_seconds),
                      estimated_training_epoch_seconds=23136/(2048/elapsed),
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    except torch.OutOfMemoryError as error:
        result.update(complete=False, error_type='CUDA_OOM', error=str(error))
    except Exception as error:
        result.update(complete=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result['finished_at'] = time.time()
        write_json(output, result)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True, choices=GROUPS)
    parser.add_argument('--batch-size', type=int, required=True, choices=[8, 64])
    parser.add_argument('--repeat', type=int, required=True)
    parser.add_argument('--barrier', required=True)
    parser.add_argument('--checkpoint-root')
    args = parser.parse_args()
    benchmark(args.group, args.batch_size, args.repeat, args.barrier, args.checkpoint_root)
