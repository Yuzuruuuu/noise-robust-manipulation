"""Verify I retains B/H closed-loop semantics after explicit instrumentation removal."""
import argparse
import ast
import json
from pathlib import Path
from .io_utils import sha256, write_json


def audit(b_root, scripts=None):
    scripts=Path(scripts) if scripts else Path(__file__).parent
    signature=json.loads((Path(b_root)/'evaluation_v2/evaluation_config.json').read_text())
    records={}
    for name in ('corruptions.py','observations.py','backend.py'):
        assert sha256(scripts/name)==signature['code_sha256'][name],name
        records[name]=sha256(scripts/name)
    for name in ('rollout.py','policy_server.py','rollout_device.py'):
        reference=scripts/('h_'+name)
        assert name=='rollout_device.py' or sha256(reference)==signature['code_sha256'][name]
        original=reference.read_text();actual=(scripts/('i_'+name)).read_text()
        actual=actual.replace('from .i_protocol import','from .protocol import').replace('from .i_model import','from .model import')
        actual=actual.replace('from . import backend, i_rollout as rollout','from . import backend, h_rollout as rollout')
        tree=ast.parse(actual)
        class Instrumentation(ast.NodeTransformer):
            def visit_ImportFrom(self,node):
                if node.module=='io_utils':node.names=[n for n in node.names if n.name!='sha256']
                if name=='rollout.py' and node.module=='protocol':node.names=[n for n in node.names if n.name!='digest']
                return node
            def visit_Dict(self,node):
                self.generic_visit(node)
                pairs=[(k,v) for k,v in zip(node.keys,node.values) if not (isinstance(k,ast.Constant) and k.value in ('config_sha256','source_sha256','policy_sources'))]
                node.keys=[k for k,v in pairs];node.values=[v for k,v in pairs];return node
            def visit_Assign(self,node):
                if len(node.targets)==1:
                    t=node.targets[0]
                    if isinstance(t,ast.Name) and t.id=='policy_sources':return None
                    if isinstance(t,ast.Subscript) and isinstance(t.value,ast.Name) and t.value.id=='status' and isinstance(t.slice,ast.Constant) and t.slice.value=='policy_source_sha256':return None
                return self.generic_visit(node)
            def visit_Expr(self,node):
                call=node.value
                if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='write_json' and call.args:
                    if ast.unparse(call.args[0])=="attempt / 'joint_limits.json'":return None
                return self.generic_visit(node)
            def visit_If(self,node):
                # Only the two fail-closed checks added for I metadata/GT isolation.
                if len(node.body)==1 and isinstance(node.body[0],ast.Raise):
                    exc=node.body[0].exc
                    if isinstance(exc,ast.Call) and exc.args and isinstance(exc.args[0],ast.Constant) and exc.args[0].value in (
                        'Policy/simulator source fingerprints differ','I inference accepts only three RGB views and robot state'):
                        return None
                return self.generic_visit(node)
        normalized=Instrumentation().visit(tree)
        assert ast.dump(normalized)==ast.dump(ast.parse(original)),(name,'closed-loop semantics changed')
        if name=='rollout_device.py':
            baseline=(scripts/'rollout_device.py').read_text()
            assert ast.dump(ast.parse(original.replace('from . import backend, h_rollout as rollout','from . import backend, rollout')))==ast.dump(ast.parse(baseline))
        records['i_'+name]={'sha256':sha256(scripts/('i_'+name)),'reference_sha256':sha256(reference),'normalized_ast_equal':True}
    return {'status':'passed','unchanged_actions_success_rng_inputs':True,
        'allowed_changes':'I model/protocol imports; metadata and limit logging; fail-closed fingerprint/input-key checks',
        'files':records}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--b-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();write_json(a.output,audit(a.b_root))
