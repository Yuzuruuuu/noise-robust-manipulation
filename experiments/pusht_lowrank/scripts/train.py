"""100-epoch, FP32, cosine-scheduled training; exact mid-epoch recovery state."""
import argparse
import os
from pathlib import Path
import time
import torch
from .common import (EXP, GROUPS, BATCH_SIZE, BATCHES, STEPS, configure, seed_all, rng_state, restore_rng,
                     preserve_rng, run_dir, learning_rate, write_json, lock, sha256)
from .model import (config, datasets, loader, processors, build_model, optimizer_for,
                    training_loss, Predictor, validate)
from .prepare import verify_manifest

def save_checkpoint(path, model, optimizer, state, noise_generator):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save({**state, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'rng': rng_state(), 'noise_rng': noise_generator.get_state()}, tmp)
    os.replace(tmp, path)

def restore_checkpoint(path, model, optimizer, noise_generator, manifest_hash, group):
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['manifest_hash'] == manifest_hash and state['group'] == group
    model.load_state_dict(state.pop('model'))
    optimizer.load_state_dict(state.pop('optimizer'))
    noise_generator.set_state(state.pop('noise_rng'))
    restore_rng(state.pop('rng'))
    return state

def train(group, resume=False, target_epochs=100, stop_step=None, barrier=None):
    configure()
    manifest_hash = verify_manifest()
    cfg = config()
    assert cfg.batch_size == BATCH_SIZE and cfg.steps == STEPS
    train_set, val = datasets(cfg)
    pre, post = processors(cfg, train_set)
    out = run_dir(group)
    latest = out / 'checkpoints/latest.pt'
    if latest.exists() and not resume:
        raise RuntimeError('Existing training; pass --resume')
    model = build_model(cfg, group)
    optimizer = optimizer_for(model)
    noise_generator = torch.Generator().manual_seed(42)
    # Same model RNG at first update in all groups, independent of SVD/build.
    seed_all(42)
    state = {'group':group, 'manifest_hash':manifest_hash, 'epoch':1, 'next_batch':0,
             'step':0, 'history':[], 'totals':{}, 'epoch_train_seconds':0.,
             'train_seconds':0., 'epoch_peak_cuda_bytes':0, 'epoch_source_frames':0}
    if resume:
        state = restore_checkpoint(latest, model, optimizer, noise_generator, manifest_hash, group)
    write_json(out / 'runtime.json', {'pid':os.getpid(),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
               'gpu':torch.cuda.get_device_name(),'torch':torch.__version__, 'start_time':time.time(),
               'resume':resume, 'manifest_hash':manifest_hash, 'batch_size':cfg.batch_size,
               'gradient_accumulation_steps':1, 'updates_per_epoch':BATCHES, 'total_updates':STEPS,
               'deterministic_algorithms':torch.are_deterministic_algorithms_enabled()})
    if barrier:
        barrier = Path(barrier)
        write_json(barrier / f'{group}.ready.json', {'pid':os.getpid(),'time':time.time()})
        wait_begin = time.monotonic()
        while not (barrier / 'release.json').exists():
            if time.monotonic()-wait_begin > 600:
                raise TimeoutError('Parallel launch barrier was not released')
            time.sleep(.1)
    while state['epoch'] <= target_epochs:
        epoch_wall_begin = time.monotonic()
        epoch = state['epoch']
        # Stateless per-epoch permutation, persisted in the checkpoint for audit.
        permutation = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(42 + epoch))
        if 'permutation' in state:
            assert torch.equal(state['permutation'], permutation)
        state['permutation'] = permutation
        offset = state['next_batch'] * cfg.batch_size
        batches = loader(train_set, cfg, indices=permutation[offset:].tolist(), seed=42+epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        start_batch = state['next_batch']
        for batch_number, batch in enumerate(batches, start_batch):
            begin = time.monotonic()
            lr = learning_rate(state['step'])
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = training_loss(model, pre(batch), group, state['step'], epoch, noise_generator)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {state["step"]}')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            seconds = time.monotonic()-begin
            state['epoch_train_seconds'] += seconds
            state['train_seconds'] += seconds
            state['epoch_peak_cuda_bytes'] = max(state['epoch_peak_cuda_bytes'], torch.cuda.max_memory_allocated())
            state['step'] += 1
            state['epoch_source_frames'] += len(batch['index'])
            state['next_batch'] = batch_number+1
            for key,value in {**metrics,'grad_norm':float(norm)}.items():
                state['totals'][key] = state['totals'].get(key,0.) + value
            if state['step'] % 50 == 0 or state['step'] <= 2:
                progress = {'stage':'training','group':group,'epoch':epoch,'batch':state['next_batch'],
                            'step':state['step'],'total_steps':STEPS,'lr':lr,'timestamp':time.time(),
                            'update_seconds':seconds,'peak_cuda_bytes':state['epoch_peak_cuda_bytes'],
                            'batch_size':cfg.batch_size,'batch_source_frames':len(batch['index']), **metrics}
                write_json(out / 'status.json',progress)
                print(progress,flush=True)
            if state['step'] % 500 == 0 or (stop_step and state['step'] == stop_step):
                save_checkpoint(latest,model,optimizer,state,noise_generator)
            if stop_step and state['step'] >= stop_step:
                return
        assert state['next_batch'] == BATCHES and state['step'] == epoch*BATCHES
        assert state['epoch_source_frames'] == len(train_set)
        row = {'epoch':epoch,'step':state['step'], 'train_seconds':state['epoch_train_seconds'],
               'source_frames':state['epoch_source_frames'],'final_batch_source_frames':len(batch['index']),
               'peak_cuda_bytes':state['epoch_peak_cuda_bytes'],
               'lr_start':learning_rate((epoch-1)*BATCHES), 'lr_end':learning_rate(epoch*BATCHES-1),
               **{k:v/BATCHES for k,v in state['totals'].items()}}
        begin = time.monotonic()
        with preserve_rng():
            predictor = Predictor(model,pre,post)
            row['validation_mae_pixels'] = validate(predictor,val,cfg)
            if epoch % 10 == 0:
                from .rollout import run_episode
                monitor = [run_episode(predictor,seed,'original',record_path=out / f'monitor/epoch_{epoch:03d}/{seed}.json')
                           for seed in range(110000,110010)]
                row['monitor_original_success_rate'] = sum(r['success_reach'] for r in monitor)/10
        row['validation_monitor_seconds'] = time.monotonic()-begin
        row['segment_wall_seconds'] = time.monotonic()-epoch_wall_begin
        state['history'].append(row)
        state.update(epoch=epoch+1,next_batch=0,totals={},epoch_train_seconds=0.,epoch_peak_cuda_bytes=0,epoch_source_frames=0)
        state.pop('permutation')
        save_checkpoint(latest,model,optimizer,state,noise_generator)
        # Retain the engineering check (epoch 2) and final model; never select best.
        if epoch in (2,100):
            retained = out / f'checkpoints/epoch_{epoch:03d}.pt'
            if not retained.exists():
                os.link(latest,retained)
        write_json(out / 'history.json',state['history'])
        print(row,flush=True)
    if target_epochs == 100:
        assert state['step'] == STEPS
        write_json(out / 'selection.json', {'epoch':100,'step':STEPS,'selection':'last',
                   'checkpoint':'checkpoints/epoch_100.pt','sha256':sha256(out / 'checkpoints/epoch_100.pt')})
        write_json(out / 'status.json', {'stage':'trained','epoch':100,'step':STEPS,'timestamp':time.time()})

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',required=True,choices=GROUPS)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--stop-step',type=int)
    parser.add_argument('--barrier')
    args = parser.parse_args()
    with lock(run_dir(args.group) / 'train.lock'):
        train(args.group,args.resume,args.epochs,args.stop_step,args.barrier)
