"""Meaningful algebra, gradient and augmentation contract checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
import numpy as np
import torch
from src.regressors.ivl import GeneralizedMomentMethodIVlike
from src.data_augmentors.real.cmnist import Jitter,ColoredDigitsDA
torch.manual_seed(123)
g=torch.randn(12,3,dtype=torch.float64);x=torch.randn(12,4,dtype=torch.float64);y=torch.randn(12,1,dtype=torch.float64)
for mode in ['projected','legacy']:
    m=GeneralizedMomentMethodIVlike(model='linear',alpha=.1,loss_mode=mode);m.f=torch.nn.Linear(4,1,bias=False,dtype=torch.float64);m._optimizer=torch.optim.SGD(m.f.parameters(),lr=.01)
    e=m.f(x)-y;P=g@torch.linalg.pinv(g.T@g)@g.T
    expected=(P@e).square().mean()+.1*e.square().mean() if mode=='projected' else (P@e.square()).mean()+.1*e.square().mean()
    grad=torch.autograd.grad(expected,m.f.weight)[0]
    actual=m.loss(x,y,g)
    torch.testing.assert_close(actual,expected);torch.testing.assert_close(m.f.weight.grad,grad)
    if mode=='projected':assert actual>=0
# Rank-deficient G must still yield a valid nonnegative projection loss.
g[:,2]=g[:,1];m.loss_mode='projected';assert torch.isfinite(m.loss(x,y,g))
j=Jitter(.5,.5,.5,.5);im=torch.rand(3,14,14)
torch.manual_seed(77);single=j(im)
torch.manual_seed(77);plus,minus=j.forward_pair(im)
torch.testing.assert_close(single[0],plus[0]);np.testing.assert_allclose(np.array(plus[1])+np.array(minus[1]),0,atol=1e-6)
assert ColoredDigitsDA('jitter').supports_antithetic
assert not ColoredDigitsDA('jitter>translate').supports_antithetic
print('PASS: projected loss, legacy ablation, gradients, deficient rank, matched marginal and composition guard')
