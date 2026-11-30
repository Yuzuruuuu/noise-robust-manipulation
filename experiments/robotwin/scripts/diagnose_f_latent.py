"""Replay every first query with frozen F mu and offline mu->zero intervention."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .io_utils import sha256, write_json
from .model import build_policy
from .observations import ObservationAdapter
from .protocol import read_config, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(); root = args.root
    audit = json.loads((root/'F20_audit.json').read_text())
    assert audit['status'] == 'passed' and audit['rollout_count'] == 180
    config = read_config('experiment.json')
    checkpoint = root/'run/final.pt'
    assert sha256(checkpoint) == audit['checkpoint_sha256']
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert digest(payload['config']) == digest(config)
    policy = build_policy(config,'cuda'); policy.load_state_dict(payload['model'],strict=True); policy.eval()
    adapter = ObservationAdapter(config,payload['statistics'],'cuda'); del payload
    projection = policy.model.encoder_img_feat_input_proj
    output = root/'diagnostics'; output.mkdir(exist_ok=True)
    records=[]
    for record in audit['records']:
        folder = root/'evaluation_20'/record['condition']/str(record['seed'])
        outcome = json.loads((folder/'outcome.json').read_text()); attempt = folder/outcome['attempt']
        stored = json.loads((attempt/'visual_vae_first_query.json').read_text())
        with np.load(attempt/'query_0000.npz') as query:
            prepared = adapter.prepare(dict(zip(config['cameras'],query['policy_rgb'])),query['state'])
            actions={}
            with torch.inference_mode():
                rng = torch.cuda.get_rng_state().clone(); vrng = projection.generator.get_state().clone()
                for mode in ('normal','zero'):
                    projection.begin(capture=mode=='normal'); projection.intervention=mode
                    value=policy.predict_action_chunk(prepared)
                    actions[mode]=adapter.unnormalize_action(value)[0].cpu().numpy()
                    if mode=='normal':
                        diagnostic=dict(zip(config['cameras'],projection.records))
                        for camera in config['cameras']:
                            for key,value in stored[camera].items():
                                np.testing.assert_allclose(diagnostic[camera][key],value,rtol=1e-5,atol=1e-6)
                        if bool(query['valid_prediction']):
                            np.testing.assert_allclose(actions[mode],query['actions'],rtol=1e-5,atol=1e-6)
                assert torch.equal(rng,torch.cuda.get_rng_state()) and torch.equal(vrng,projection.generator.get_state())
                projection.intervention='normal'; projection.begin(False)
        difference=actions['normal']-actions['zero']
        name=f"actions_{record['seed']}_{record['condition']}.npz"
        np.savez_compressed(output/name,**actions)
        records.append({'seed':record['seed'],'condition':record['condition'],'cameras':diagnostic,
                        'mean_abs_action_difference':float(np.abs(difference).mean()),
                        'max_abs_action_difference':float(np.abs(difference).max()),
                        'actions':name,'actions_sha256':sha256(output/name)})
    assert len(records)==180
    # Autograd dependency tracks functional calls too (e.g. attention projections).
    # Eval mode retains deterministic mu/zero latents; do not update parameters.
    parameters = list(policy.parameters())
    with torch.enable_grad():
        value = policy.predict_action_chunk.__wrapped__(policy, prepared)
        gradients = torch.autograd.grad(value.sum(), parameters, allow_unused=True)
    inference_parameters = sum(p.numel() for p,g in zip(parameters,gradients) if g is not None)
    del gradients, value
    write_json(output/'mechanism.json',{'status':'passed','episodes':180,'records':records,
        'checkpoint_sha256':audit['checkpoint_sha256'],'parameters':sum(p.numel() for p in policy.parameters()),
        'inference_parameters':inference_parameters,
        'parameter_count_note':'Parameters connected to eval action outputs by autograd, including functional attention; full tensors counted even if only some entries are used.',
        'interpretation_scope':'Frozen-model offline mu->zero action differences only; no additional closed-loop trials.'})


if __name__=='__main__': main()
