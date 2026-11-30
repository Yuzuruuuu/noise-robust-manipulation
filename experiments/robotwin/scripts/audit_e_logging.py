"""Prove E's rollout/server differ from frozen D only in declared diagnostics."""
import argparse
import ast
import re
from pathlib import Path

from .io_utils import sha256, write_json


def strip_diagnostics(source):
    return re.sub(r'^ +# E_DIAGNOSTICS_BEGIN\n.*?^ +# E_DIAGNOSTICS_END\n', '', source,
                  flags=re.MULTILINE | re.DOTALL)


class RemoveReplyDiagnostics(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if (isinstance(node.func, ast.Attribute) and node.func.attr == 'send'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'connection'
                and len(node.args) == 1 and isinstance(node.args[0], ast.Dict)):
            mapping = node.args[0]
            fields = [(key, value) for key, value in zip(mapping.keys, mapping.values)
                      if not (isinstance(key, ast.Constant) and key.value == 'patch_weights')]
            # The invalid-action reply also returns the diagnostic image.
            if any(isinstance(key, ast.Constant) and key.value == 'error' for key, _ in fields):
                fields = [(key, value) for key, value in fields
                          if not (isinstance(key, ast.Constant) and key.value == 'policy_images')]
            mapping.keys, mapping.values = map(list, zip(*fields))
        return node


def audit(d_source):
    here = Path(__file__).parent
    records = {}
    for name in ('rollout.py', 'policy_server.py', 'rollout_device.py'):
        source = (here/('e_'+name)).read_text()
        source = strip_diagnostics(source)
        if name == 'rollout_device.py':
            source = source.replace('from . import backend, e_rollout as rollout', 'from . import backend, rollout')
        tree = ast.parse(source)
        if name == 'policy_server.py': tree = RemoveReplyDiagnostics().visit(tree)
        if ast.dump(tree) != ast.dump(ast.parse((d_source/name).read_text())):
            raise ValueError(f'E changes non-diagnostic D execution semantics: {name}')
        records[name] = {'D_sha256': sha256(d_source/name), 'E_sha256': sha256(here/('e_'+name))}
    for name in ('backend.py', 'corruptions.py', 'observations.py'):
        if sha256(here/name) != sha256(d_source/name):
            raise ValueError(f'Frozen D input/backend differs: {name}')
        records[name] = {'D_sha256': sha256(d_source/name), 'E_sha256': sha256(here/name)}
    return {'status': 'passed', 'method': 'AST equivalence after removing declared diagnostics',
            'unchanged_rng_actions_success_and_inputs': True, 'files': records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--d-source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    write_json(args.output, audit(args.d_source))


if __name__ == '__main__': main()
