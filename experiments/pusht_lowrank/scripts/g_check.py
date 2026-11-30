"""Real batch64 preflight with shared initialization, full backbone update and resume audit."""
import argparse
import time
import torch
from .common import configure, seed_all, write_json, sha256, ROOT
from .g_model import GROUPS, output, g_config, make_model, training_data, grad_stats, training_loss
from .model import loader, processors, optimizer_for
from .train import save_checkpoint, restore_checkpoint
from . import g_train


def check(group):
    configure()
    out = output(group)
    g_train.GROUP, g_train.OUT = group, out
    digest = g_train.manifest(create=True)
    cfg = g_config()
    model = make_model(cfg, group, 'cpu')
    common = torch.load(ROOT / 'experiments/pusht_lowrank/configs/common_initialization.pt', map_location='cpu', weights_only=True)
    matched = [n for n,v in model.state_dict().items() if not n.startswith(('backbone.', 'encoder_img_feat_input_proj.'))]
    assert all(torch.equal(model.state_dict()[n],common[n]) for n in matched)
    del common
    model.cuda().train()
    cfg.policy.device = 'cuda'
    data = training_data(cfg)
    pre,_ = processors(cfg, data)
    batch = pre(next(iter(loader(data,cfg,indices=list(range(64))))))
    optimizer = optimizer_for(model)
    assert {id(p) for pg in optimizer.param_groups for p in pg['params']} == {id(p) for p in model.parameters()}
    names = [n for n,p in model.named_parameters() if n.startswith('backbone.') and any(k in n for k in ['patch_embeddings.weight','layer.0.attention.q_proj.weight','layer.11.attention.q_proj.weight','layer.23.attention.q_proj.weight'])]
    assert len(names) >= 3, names
    before = {n:dict(model.named_parameters())[n].detach().cpu().clone() for n in names}
    noise = torch.Generator().manual_seed(42)
    seed_all(42)
    torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    def step():
        optimizer.zero_grad(set_to_none=True)
        loss,values=training_loss(model,batch,'A_full',0,1,noise)
        assert torch.isfinite(loss)
        loss.backward()
        gradients=grad_stats(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
        optimizer.step()
        return values, gradients
    rows=[]
    for _ in range(4):
        values,gradients=step()
        rows.append(values)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-begin
    changes={n:float((dict(model.named_parameters())[n].detach().cpu()-v).abs().max()) for n,v in before.items()}
    assert all(v>0 for v in changes.values()),changes
    ckpt=out/'preflight_checkpoint.pt'
    save_checkpoint(ckpt,model,optimizer,dict(group=group,manifest_hash=digest),noise)
    first,_=step()
    expected={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
    restore_checkpoint(ckpt,model,optimizer,noise,digest,group)
    second,_=step()
    diff=max(float((p.detach().cpu()-expected[n]).abs().max()) for n,p in model.named_parameters())
    assert diff==0 and first==second,(diff,first,second)
    ckpt.unlink()
    write_json(out/'preflight.json',dict(passed=True,manifest_hash=digest,common_tensors=len(matched),
        batch_size=64,updates=4,seconds=elapsed,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        parameters=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        representative_updates=changes,gradients=gradients,losses=rows,resume_max_abs=diff))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--group',choices=GROUPS,required=True)
    check(p.parse_args().group)
