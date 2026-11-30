"""Verify the preserved single-card parent and frozen DDP continuation sources."""
import json
from pathlib import Path
from .io_utils import sha256
from .protocol import digest


def audit(root):
    root=Path(root)
    read=lambda path:json.loads(path.read_text())
    run=read(root/'run/run.json');execution=run.get('execution')
    config=run['config']
    manifest=read(root/'source_manifest.json')
    for path,expected in manifest.items():
        observed=digest(config) if path=='runtime_config_digest' else sha256(path)
        assert observed==expected,f'Original frozen source drift: {path}'
    if execution is None:
        return dict(status='passed',mode='single_gpu',source_entries=len(manifest))
    assert execution['world_size']==2 and execution['global_batch']==64
    assert execution['batch_size_per_gpu']==32 and execution['tail_global_batch']==56 and execution['tail_per_gpu']==28
    assert execution['gradient_accumulation']==1 and execution['precision']=='float32_tf32_disabled'
    assert run['fingerprint']['execution']==execution
    deployment=read(root/'ddp_source/manifest.json')
    assert deployment['original_source_manifest_sha256']==sha256(root/'source_manifest.json')
    trainer_hash=sha256(root/'ddp_source/train_g_ddp.py')
    assert trainer_hash==deployment['trainer_sha256']==execution['trainer_sha256']==run['fingerprint']['trainer_sha256']
    parent=root/'single_gpu_before_ddp'
    parent_hash=sha256(parent/'latest.pt')
    assert parent_hash==execution['parent_checkpoint_sha256']==deployment['parent_checkpoint_sha256']
    original=read(parent/'run.json')
    assert original['config']==config
    for key,value in original['fingerprint'].items():
        if key!='trainer_sha256':assert run['fingerprint'][key]==value,key
    assert read(parent/'source_manifest.json')==manifest
    epochs=[json.loads(line) for line in (parent/'epochs.jsonl').read_text().splitlines()]
    assert epochs[-1]['epoch']==execution['resumed_completed_epochs']
    assert epochs[-1]['step']==execution['resumed_step']==564*execution['resumed_completed_epochs']
    resume=read(root/'run/ddp_resume_audit.json')
    assert resume['status']=='passed' and resume['execution']==execution
    assert all(resume[k] for k in ('model_restored_exact','optimizer_restored_exact','rng_restored_exact'))
    smoke=read(root/'ddp_resume_smoke/smoke_complete.json')
    assert smoke['status']=='passed' and smoke['parameters_synchronized'] and smoke['steps']==4
    assert smoke['execution']==execution and smoke['restored_step']==execution['resumed_step']
    return dict(status='passed',mode='single_gpu_then_ddp',source_entries=len(manifest),
                parent_checkpoint_sha256=parent_hash,trainer_sha256=trainer_hash,execution=execution)
