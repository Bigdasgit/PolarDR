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


if __name__ == '__main__':
    unittest.main()
