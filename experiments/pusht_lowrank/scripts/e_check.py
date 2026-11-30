"""Real PushT batch64: identity initialization, learning, interventions, resume."""
import copy
import time
import torch
from .common import configure, seed_all, rng_state, restore_rng, write_json
from .model import build_model, loader, processors, training_loss, observation_batch, optimizer_for
from .e_model import OUT, GROUP, e_config, training_data, PatchWeightProjection, grad_stats, weight_stats
from .train import save_checkpoint, restore_checkpoint


def check():
    configure()
    cfg = e_config()
    data = training_data(cfg)
    pre, _ = processors(cfg, data)
    batch = pre(next(iter(loader(data, cfg))))
    b = build_model(cfg, 'B_lowrank')
    b.backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    e = copy.deepcopy(b)
    before = rng_state()
    e.encoder_img_feat_input_proj = PatchWeightProjection(e.encoder_img_feat_input_proj)
    after = rng_state()
    assert torch.equal(before['torch'], after['torch'])
    assert all(torch.equal(x,y) for x,y in zip(before['cuda'], after['cuda']))
    assert all(torch.equal(v, e.state_dict()[k]) for k,v in b.state_dict().items())
    p = e.encoder_img_feat_input_proj
    p.capture = True
    obs = observation_batch(batch)
    b.eval(); e.eval()
    with torch.no_grad():
        original = b(obs)[0]
        identity = e(obs)[0]
    action_error = float((original-identity).abs().max())
    assert action_error <= 1e-6 and torch.equal(p.last_weights, torch.ones_like(p.last_weights))
    noise = torch.Generator().manual_seed(42)
    b.train(); e.train()
    seed_all(42)
    with torch.no_grad():
        base_loss = training_loss(b, batch, 'B_lowrank', 0, 1, noise)[0]
    seed_all(42)
    with torch.no_grad():
        e_loss = training_loss(e, batch, 'B_lowrank', 0, 1, noise)[0]
    loss_error = abs(float(base_loss-e_loss))
    assert loss_error <= 1e-6
    del b
    torch.cuda.empty_cache()
    optimizer = optimizer_for(e)
    initial_gate = {k:v.clone() for k,v in p.gate.state_dict().items()}
    steps = []
    seed_all(42)
    torch.cuda.reset_peak_memory_stats()
    for step in range(4):
        begin = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = training_loss(e, batch, 'B_lowrank', step, 1, noise)
        loss.backward()
        norms = grad_stats(e)
        assert all(v > 0 for k,v in norms.items() if k != 'gate_hidden' or step > 0)
        assert all(torch.isfinite(v).all() for v in e.parameters())
        torch.nn.utils.clip_grad_norm_(e.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        steps.append(dict(step=step+1, seconds=time.monotonic()-begin, gradients=norms, weights=weight_stats(p), **metrics))
    assert not torch.equal(initial_gate['0.weight'], p.gate[0].weight)
    assert not torch.equal(initial_gate['2.weight'], p.gate[2].weight)
    e.eval()
    with torch.no_grad():
        normal = e(obs)[0]
        w = p.last_weights.clone()
        assert float(w.flatten(1).std(1).mean()) > 0
        assert float((w[0]-w[1]).abs().max()) > 0
        differences = {}
        for mode in ['ones','mean','shuffle']:
            p.intervention = mode
            differences[mode] = float((e(obs)[0]-normal).abs().max())
            assert differences[mode] > 1e-7
        p.intervention = 'normal'
    checkpoint = OUT / 'preflight_checkpoint.pt'
    save_checkpoint(checkpoint, e, optimizer, dict(group=GROUP, manifest_hash='preflight', step=4), noise)
    e.train()
    optimizer.zero_grad(set_to_none=True)
    loss = training_loss(e, batch, 'B_lowrank', 4, 1, noise)[0]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(e.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    expected = {k:v.detach().cpu().clone() for k,v in e.state_dict().items()}
    state = restore_checkpoint(checkpoint, e, optimizer, noise, 'preflight', GROUP)
    assert state['step'] == 4
    e.eval()
    with torch.no_grad():
        reload_error = float((e(obs)[0]-normal).abs().max())
    assert reload_error == 0
    e.train()
    optimizer.zero_grad(set_to_none=True)
    replay_loss = training_loss(e, batch, 'B_lowrank', 4, 1, noise)[0]
    replay_loss.backward()
    torch.nn.utils.clip_grad_norm_(e.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    replay_error = max(float((v.detach().cpu()-expected[k]).abs().max()) for k,v in e.state_dict().items())
    assert replay_error == 0 and float(replay_loss) == float(loss)
    result = dict(passed=True, batch_size=64, updates=4, action_identity_max_abs=action_error,
                  loss_identity_abs=loss_error, common_parameters_equal=True, rng_preserved=True,
                  gate_parameters=8321, steps=steps, intervention_action_max_abs=differences,
                  strict_reload_action_max_abs=reload_error, next_update_replay_parameter_max_abs=replay_error,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(), torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), timestamp=time.time())
    write_json(OUT / 'preflight.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    check()
