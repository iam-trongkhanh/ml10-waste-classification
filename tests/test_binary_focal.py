import sys
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/week3'))
from losses import BinaryFocalLoss

class BinaryFocalTests(unittest.TestCase):
    def test_gamma_zero(self):
        x=torch.tensor([[2.,-1.,.2],[-1.,2.,-3.]])
        y=torch.tensor([[1.,1.,0.],[0.,1.,0.]])
        w=torch.tensor([2.,3.,4.])
        torch.testing.assert_close(BinaryFocalLoss(w,0)(x,y),F.binary_cross_entropy_with_logits(x,y,pos_weight=w))
    def test_hard_negative_and_positive(self):
        for y in [0.,1.]:
            target=torch.tensor([[y]])
            easy=torch.tensor([[4. if y else -4.]])
            hard=-easy
            ratio=lambda x: BinaryFocalLoss(gamma=2)(x,target)/BinaryFocalLoss(gamma=0)(x,target)
            self.assertLess(ratio(easy).item(),ratio(hard).item())
    def test_gradient(self):
        x=torch.tensor([[100.,-100.,0.]],requires_grad=True)
        loss=BinaryFocalLoss()(x,torch.tensor([[0.,1.,1.]]))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

if __name__=='__main__': unittest.main()
