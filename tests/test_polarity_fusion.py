import pathlib
import sys
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'code'))
from common_transition import CommonTransitionMixin


class PolarityFusionTests(unittest.TestCase):
    def test_existing_fusion_and_gradients(self):
        pre = torch.tensor([[1.0, 2.0]], requires_grad=True)
        pos = torch.tensor([[3.0, 4.0]], requires_grad=True)
        neg = torch.tensor([[0.5, 1.5]], requires_grad=True)
        result = CommonTransitionMixin().forward_fusion(pre, pos, neg, 'user_update')
        torch.testing.assert_close(result, torch.tensor([[3.5, 4.5]]))
        result.sum().backward()
        torch.testing.assert_close(pre.grad, torch.ones_like(pre))
        torch.testing.assert_close(pos.grad, torch.ones_like(pos))
        torch.testing.assert_close(neg.grad, -torch.ones_like(neg))

    def test_weighted_fusion_and_gradients(self):
        pre = torch.tensor([[1.0, 2.0]], requires_grad=True)
        pos = torch.tensor([[3.0, 4.0]], requires_grad=True)
        neg = torch.tensor([[0.5, 1.5]], requires_grad=True)
        result = CommonTransitionMixin().forward_fusion(
            pre, pos, neg, 'item_update', positive_weight=0.5, negative_weight=2.0)
        torch.testing.assert_close(result, torch.tensor([[1.5, 1.0]]))
        result.sum().backward()
        torch.testing.assert_close(pre.grad, torch.ones_like(pre))
        torch.testing.assert_close(pos.grad, torch.full_like(pos, 0.5))
        torch.testing.assert_close(neg.grad, torch.full_like(neg, -2.0))

    def test_explicit_default_uses_original_formula(self):
        pre = torch.tensor([[1.25, -3.5]])
        pos = torch.tensor([[0.75, 4.0]])
        neg = torch.tensor([[1.0, -0.25]])
        result = CommonTransitionMixin().forward_fusion(
            pre, pos, neg, 'user_update', positive_weight=1.0, negative_weight=1.0)
        self.assertTrue(torch.equal(result, pre + pos - neg))


if __name__ == '__main__':
    unittest.main()
