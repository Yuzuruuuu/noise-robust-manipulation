"""Real batch64 preflight; no formal training or validation dataset."""
import copy
import time
import torch
from .common import configure, seed_all, rng_state, write_json
from .model import build_model, loader, processors, observation_batch, optimizer_for
from .f_model import OUT, GROUP, f_config, training_data, training_loss, grad_stats, visual_stats
from .f_visual_vae import VisualVAEProjection
from .train import save_checkpoint, restore_checkpoint
from .f_train import manifest


def check():
    configure()
    digest = manifest(create=True)
    cfg = f_config()
    data = training_data(cfg)
    pre, _ = processors(cfg, data)
    batch = pre(next(iter(loader(data, cfg))))
    model = build_model(cfg, 'B_lowrank')
    common = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()
              if not k.startswith('encoder_img_feat_input_proj.')}
    before = rng_state()
    model.encoder_img_feat_input_proj = VisualVAEProjection().to(cfg.policy.device)
    after = rng_state()
    assert torch.equal(before['torch'], after['torch'])
    assert all(torch.equal(x,y) for x,y in zip(before['cuda'],after['cuda']))
    assert all(torch.equal(v, model.state_dict()[k].cpu()) for k,v in common.items())
    model.backbone.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    p = model.encoder_img_feat_input_proj
    optimizer = optimizer_for(model)
    noise = torch.Generator().manual_seed(42)
    seed_all(42)
    torch.cuda.reset_peak_memory_stats()
    steps = []
    def update(step):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        start = time.monotonic()
        loss, metrics = training_loss(model, batch, GROUP, step, 1, noise)
        assert torch.isfinite(loss)
        loss.backward()
        norms = grad_stats(model)
        assert all(v > 0 for v in norms.values()), norms
        torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        return dict(seconds=time.monotonic()-start, gradients=norms, visual=visual_stats(p), **metrics)
    for step in range(4):
        steps.append(update(step))
    assert p.records[0]['latent_shape'] == [64,128,14,14]
    assert p.records[0]['output_shape'] == [64,512,14,14]
    obs = observation_batch(batch)
    model.eval()
    with torch.no_grad():
        p.begin(True)
        normal = model(obs)[0]
        p.begin(False)
        repeat = model(obs)[0]
        assert torch.equal(normal,repeat)
        p.intervention = 'zero'
        difference = float((model(obs)[0]-normal).abs().max())
        assert difference > 1e-7
        p.intervention = 'normal'
    checkpoint = OUT/'preflight_checkpoint.pt'
    save_checkpoint(checkpoint,model,optimizer,dict(group=GROUP,manifest_hash=digest,step=4),noise)
    expected_loss = update(4)['loss']
    expected = copy.deepcopy(model.state_dict())
    restore_checkpoint(checkpoint,model,optimizer,noise,digest,GROUP)
    model.eval()
    with torch.no_grad():
        p.begin(False)
        assert torch.equal(normal,model(obs)[0])
    actual_loss = update(4)['loss']
    assert expected_loss == actual_loss
    for k,v in model.state_dict().items():
        if isinstance(v,dict):
            assert torch.equal(v['visual_rng'],expected[k]['visual_rng'])
        else:
            assert torch.equal(v,expected[k]), k
    result = dict(passed=True,manifest_hash=digest,batch_size=64,updates=4,
                  common_parameters_equal=True, common_state_entries=len(common),rng_preserved=True,
                  deterministic_inference=True,next_update_exact_replay=True,
                  zero_latent_action_max_abs=difference,steps=steps,
                  full_parameters=sum(v.numel() for v in model.parameters()),
                  inference_parameters=sum(v.numel() for n,v in model.named_parameters()
                      if not n.startswith(('vae_encoder','encoder_img_feat_input_proj.decoder','encoder_img_feat_input_proj.logvar'))),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),timestamp=time.time())
    write_json(OUT/'preflight.json',result)
    print(result,flush=True)

if __name__ == '__main__':
    check()
