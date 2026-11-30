"""Verify H uses the exact original B actions, success rules, inputs and RNG paths."""
import argparse
import ast
import json
from pathlib import Path
from .io_utils import sha256,write_json
from .protocol import EXP


def audit(reference):
    reference=Path(reference)
    signature=json.loads((reference/'evaluation_v2/evaluation_config.json').read_text())
    records={}
    for name in ('rollout.py','policy_server.py','corruptions.py','observations.py','backend.py'):
        actual=('h_'+name) if name in ('rollout.py','policy_server.py') else name
        expected=signature['code_sha256'][name]
        assert sha256(EXP/'scripts'/actual)==expected,(name,'B evaluation semantics drift')
        records[actual]={'B_sha256':expected,'H_sha256':sha256(EXP/'scripts'/actual)}
    original=(EXP/'scripts/rollout_device.py').read_text()
    wrapped=(EXP/'scripts/h_rollout_device.py').read_text().replace('from . import backend, h_rollout as rollout','from . import backend, rollout')
    assert ast.dump(ast.parse(original))==ast.dump(ast.parse(wrapped))
    return {'status':'passed','exact_B_rollout_and_policy_sources':True,'unchanged_actions_success_rng_inputs':True,
            'gpu_wrapper_ast_equivalent':True,'files':records}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--b-reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();write_json(a.output,audit(a.b_reference))
