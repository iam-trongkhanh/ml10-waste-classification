"""Kiểm tra công thức, không phải điểm thực nghiệm trên ảnh thật."""
import sys
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/week3"))
from losses import WeightedFocalLoss


class FocalTests(unittest.TestCase):
    def test_gamma_zero_matches_weighted_ce(self):
        x = torch.tensor([[1., 2., 3.], [2., 0., 1.]])
        y = torch.tensor([2, 1])
        w = torch.tensor([1., 2., 3.])
        torch.testing.assert_close(WeightedFocalLoss(w, 0)(x, y), F.cross_entropy(x, y, weight=w))

    def test_hard_example_retains_more_relative_loss(self):
        x = torch.log(torch.tensor([[.9, .1], [.3, .7]]))
        y = torch.tensor([0, 0])
        ce = [F.cross_entropy(x[i:i+1], y[i:i+1]) for i in range(2)]
        focal = [WeightedFocalLoss(gamma=2)(x[i:i+1], y[i:i+1]) for i in range(2)]
        torch.testing.assert_close(focal[0]/ce[0], torch.tensor(.01))
        torch.testing.assert_close(focal[1]/ce[1], torch.tensor(.49))

    def test_finite_gradient(self):
        x = torch.tensor([[100., -100.], [100., -100.]], requires_grad=True)
        loss = WeightedFocalLoss()(x, torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
