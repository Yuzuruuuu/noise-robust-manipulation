"""Resume the frozen E epoch50 state and extend to 100 at the terminal LR."""
import argparse
import os
import platform
import time
import torch
from .common import EXP, ROOT, configure, seed_all, sha256, read_json, write_json, lock
from .e_model import GROUP, OUT as PARENT, BATCHES, e_config, training_data, make_e, weight_stats, grad_stats
from .e_train import manifest as parent_manifest

OUT = PARENT / 'extend100'
EPOCHS, STEPS = 100, 36200
RUN_ID = 'pusht-e-seed42-extend100-v1'
CONFIG = EXP / 'configs/E_epoch100_continuation.json'


def lr_at(step):
    assert 18100 <= step < STEPS
    return 1e-5
from .model import loader, processors, optimizer_for, training_loss
from .train import save_checkpoint, restore_checkpoint


def manifest(create=False):
    path = OUT / 'source_manifest.json'
    parent_digest = parent_manifest()
    selection = read_json(PARENT / 'selection.json')
    assert selection['epoch'] == 50 and selection['step'] == 18100
    assert read_json(PARENT / 'training_exit.json')['returncode'] == 0
    checkpoint = PARENT / selection['checkpoint']
    assert sha256(checkpoint) == selection['sha256']
    if create and not path.exists():
        inputs = dict(read_json(PARENT / 'source_manifest.json')['locked_files'])
        for p in [CONFIG, EXP / 'scripts/e_extend_train.py']:
            inputs[str(p.relative_to(ROOT))] = sha256(p)
        write_json(path, {'locked_files': inputs, 'parent_manifest_sha256': parent_digest,
                         'parent_checkpoint_sha256': selection['sha256'],
                         'parent_checkpoint': str(checkpoint), 'config': read_json(CONFIG),
                         'torch': torch.__version__, 'python': platform.python_version()})
    frozen = read_json(path)
    for p, digest in frozen['locked_files'].items():
        assert sha256(ROOT / p) == digest, f'Frozen input changed: {p}'
    return sha256(path)


def train(resume=False):
    configure()
    assert read_json(PARENT / 'preflight.json')['passed']
    digest = manifest(create=True)
    cfg = e_config()
    cfg.steps = STEPS
    dataset = training_data(cfg)
    pre, post = processors(cfg, dataset)
    pre.save_pretrained(OUT / 'processors')
    post.save_pretrained(OUT / 'processors')
    model = make_e(cfg, initialize=False)
    optimizer = optimizer_for(model)
    noise = torch.Generator().manual_seed(42)
    seed_all(42)
    latest = OUT / 'checkpoints/latest.pt'
    if latest.exists() and not resume:
        raise RuntimeError('Existing E run: verify old process exit and use --resume')
    if resume:
        state = restore_checkpoint(latest, model, optimizer, noise, digest, GROUP)
    else:
        parent = read_json(OUT / 'source_manifest.json')
        state = restore_checkpoint(parent['parent_checkpoint'], model, optimizer, noise,
                                   parent['parent_manifest_sha256'], GROUP)
        assert state['epoch'] == 51 and state['step'] == 18100 and state['next_batch'] == 0
        assert len(state['history']) == 50 and state['history'] == read_json(PARENT / 'history.json')
        assert all(int(s['step']) == 18100 for s in optimizer.state.values())
        assert all(pg['lr'] == 1e-5 for pg in optimizer.param_groups)
        # Prove the actual in-memory model, AdamW and RNG match the parent state.
        original = torch.load(parent['parent_checkpoint'], map_location='cpu', weights_only=False)
        assert all(torch.equal(v.cpu(), original['model'][k]) for k, v in model.state_dict().items())
        opt = optimizer.state_dict()
        assert opt['param_groups'] == original['optimizer']['param_groups']
        for k, item in opt['state'].items():
            assert all(torch.equal(v.cpu(), original['optimizer']['state'][k][name]) for name, v in item.items())
        from .common import rng_state
        import numpy as np
        actual_rng = rng_state()
        assert actual_rng['python'] == original['rng']['python']
        assert actual_rng['numpy'][0] == original['rng']['numpy'][0]
        np.testing.assert_array_equal(actual_rng['numpy'][1], original['rng']['numpy'][1])
        assert actual_rng['numpy'][2:] == original['rng']['numpy'][2:]
        assert torch.equal(actual_rng['torch'], original['rng']['torch'])
        assert all(torch.equal(a, b) for a, b in zip(actual_rng['cuda'], original['rng']['cuda']))
        assert torch.equal(noise.get_state(), original['noise_rng'])
        del original
        state['parent_checkpoint_sha256'] = parent['parent_checkpoint_sha256']
        state['manifest_hash'] = digest
        write_json(OUT / 'resume_audit.json', dict(passed=True, parent_checkpoint_sha256=parent['parent_checkpoint_sha256'],
                   restored_epoch=50, restored_step=18100, model_exact=True, optimizer_exact=True,
                   random_states_exact=True, lr=1e-5, validation=False))
    write_json(OUT / 'runtime.json', dict(pid=os.getpid(), start_time=time.time(), resume=resume,
               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, batch_size=64, epochs=EPOCHS, total_steps=STEPS, validation=False,
               manifest_hash=digest))
    p = model.encoder_img_feat_input_proj
    p.capture = True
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
                loss, values = training_loss(model, pre(batch), 'B_lowrank', state['step'], epoch, noise)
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
                              weights=weight_stats(p), gradients=norms, **values))
                if state['step'] % 500 == 0:
                    save_checkpoint(latest, model, optimizer, state, noise)
            assert state['step'] == epoch*BATCHES and state['source_frames'] == len(dataset)
            row = dict(epoch=epoch, step=state['step'], source_frames=state['source_frames'], final_batch_source_frames=len(batch['index']),
                       wall_seconds=time.monotonic()-start, lr_end=lr, weights=weight_stats(p),
                       **{k:v/BATCHES for k,v in state['totals'].items()})
            state['history'].append(row)
            state.update(epoch=epoch+1, next_batch=0, totals={}, source_frames=0)
            state.pop('permutation')
            save_checkpoint(latest, model, optimizer, state, noise)
            if epoch % 10 == 0:
                os.link(latest, OUT / f'checkpoints/epoch_{epoch:03d}.pt')
            write_json(OUT / 'history.json', state['history'])
        assert state['step'] == STEPS and len(state['history']) == EPOCHS
        final = OUT / 'checkpoints/epoch_100.pt'
        write_json(OUT / 'selection.json', dict(epoch=100, step=STEPS, selection='last', checkpoint='checkpoints/epoch_100.pt', sha256=sha256(final)))
        emit(dict(step=STEPS, epoch=100, status='completed', checkpoint=str(final)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with lock(OUT / 'train.lock'):
        train(args.resume)
