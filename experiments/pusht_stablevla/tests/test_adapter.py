"""Compare the port to the released finetuning projector, including gradients."""
import ast
import unittest
import torch
from torch import nn
from ..scripts.common import EXP, configure, read_json, sha256
from ..scripts.ib_adapter import IBAdapter2d
from ..vendor.nn_utils import EfficientChannelAttention


def official_projector():
    # Load only the pure PyTorch class from the verbatim upstream file, avoiding
    # unrelated Qwen/timm/TensorFlow dependencies. Its math remains unchanged.
    tree = ast.parse((EXP / 'vendor/modeling_prismatic_reference.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PrismaticProjector')
    class RemoveImport(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.module == 'prismatic.util.nn_utils':
                return None
            return node
    cls = RemoveImport().visit(cls)
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {'torch': torch, 'nn': nn, 'EfficientChannelAttention': EfficientChannelAttention}
    exec(compile(module, 'official_PrismaticProjector', 'exec'), namespace)
    return namespace['PrismaticProjector'](True, 384, 512, 'no-align+fusedfan-projector')


def upstream_name(name):
    return name.replace('clean_body.0.', 'clean_fc1.').replace('clean_body.2.', 'clean_fc2.')


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()

    def test_vendored_source_integrity(self):
        provenance = read_json(EXP / 'configs/provenance.json')
        for path in ['vendor/nn_utils.py', 'vendor/modeling_prismatic_reference.py']:
            self.assertEqual(sha256(EXP / path), provenance['files'][path]['sha256'])

    def test_official_forward_and_backward(self):
        adapter = IBAdapter2d()
        reference = official_projector()
        reference.load_state_dict({upstream_name(k): v for k, v in adapter.state_dict().items()}, strict=True)
        self.assertNotIn('gate', dict(adapter.named_parameters()))
        self.assertIn('gate', dict(adapter.named_buffers()))
        self.assertEqual(adapter.dropout.p, .3)
        for training in [False, True]:
            adapter.train(training)
            reference.train(training)
            adapter.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            x = torch.randn(2, 384, 14, 14, requires_grad=True)
            y = x.detach().flatten(2).transpose(1, 2).clone().requires_grad_(True)
            torch.manual_seed(123)
            actual = adapter(x)
            torch.manual_seed(123)
            expected = reference(y).transpose(1, 2).reshape_as(actual)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            weights = torch.randn_like(actual)
            (actual * weights).sum().backward()
            (expected * weights).sum().backward()
            torch.testing.assert_close(x.grad.flatten(2).transpose(1, 2), y.grad, rtol=0, atol=0)
            official_params = dict(reference.named_parameters())
            for name, param in adapter.named_parameters():
                torch.testing.assert_close(param.grad, official_params[upstream_name(name)].grad, rtol=0, atol=0)
        adapter.eval()
        with torch.no_grad():
            torch.testing.assert_close(adapter(x), adapter(x), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
