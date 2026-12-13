import torch
from torch import nn
from config import REYNOLDS, LAYERS

class PINN(nn.Module):
    # Maps (x,y) to (u,v,p).
    def __init__(self, layers=LAYERS):
        super().__init__()
        modules = []
        for i in range(len(layers)-2):
            modules += [nn.Linear(layers[i], layers[i+1]), nn.Tanh()]
        modules += [nn.Linear(layers[-2], layers[-1])]
        self.net = nn.Sequential(*modules)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xy):
        return self.net(xy)

def grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
        create_graph=True, retain_graph=True)[0]

def ns_residuals(model, xy, reynolds=REYNOLDS):
    xy = xy.requires_grad_(True)
    pred = model(xy)
    u, v, p = pred[:,0:1], pred[:,1:2], pred[:,2:3]
    gu, gv, gp = grad(u,xy), grad(v,xy), grad(p,xy)
    ux, uy = gu[:,0:1], gu[:,1:2]
    vx, vy = gv[:,0:1], gv[:,1:2]
    px, py = gp[:,0:1], gp[:,1:2]
    uxx = grad(ux,xy)[:,0:1]; uyy = grad(uy,xy)[:,1:2]
    vxx = grad(vx,xy)[:,0:1]; vyy = grad(vy,xy)[:,1:2]
    continuity = ux + vy
    mom_x = u*ux + v*uy + px - (uxx+uyy)/reynolds
    mom_y = u*vx + v*vy + py - (vxx+vyy)/reynolds
    return continuity, mom_x, mom_y
