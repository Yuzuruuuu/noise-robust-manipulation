"""Reconstruct the original H untrained initialization and pin its SVD factor. Run locally from repository root."""
import json, torch
from pathlib import Path
from .model import build_policy
from .i_runtime import setup, model_hashes
from .protocol import read_config
from .io_utils import sha256,write_json
c=read_config('H_lowrank_augmentation.json');setup(c);p=build_policy(c,'cpu')
root=Path('experiments/robotwin')
actual=model_hashes(p);refpath=root/'runs/h_lowrank_augmentation_20_v1/initialization.json'
expected=json.loads(refpath.read_text())['parameter_hashes']
assert actual==expected
out=root/'reports/i_bbox/h_untrained_common_initialization.pt'
torch.save({'kind':'seed42_untrained_H_common_initialization_reference','seed':42,
 'parameter_hashes':actual,'down_weight':p.model.encoder_img_feat_input_proj.down.weight.detach().cpu(),
 'H_initialization_json_sha256':sha256(refpath),'backbone_model_sha256':sha256(Path(c['backbone'])/'model.safetensors')},out)
write_json(out.with_suffix('.json'),{'status':'passed','source':'reconstructed_from_pretrained_seed42_no_trained_checkpoint',
 'all_346_parameter_hashes_match_H':True,'tensor':'model.encoder_img_feat_input_proj.down.weight',
 'reference_sha256':sha256(out),'H_initialization_json_sha256':sha256(refpath)})
print(sha256(out))
