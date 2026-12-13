import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from config import X_MIN,X_MAX,Y_MIN,Y_MAX,CYL_X,CYL_Y,CYL_R,REYNOLDS,SEED
from model import PINN, ns_residuals

def sample_interior(n, device):
    chunks=[]; total=0
    while total<n:
        m=max(2*(n-total),1000)
        x=X_MIN+(X_MAX-X_MIN)*torch.rand(m,1,device=device)
        y=Y_MIN+(Y_MAX-Y_MIN)*torch.rand(m,1,device=device)
        keep=((x-CYL_X)**2+(y-CYL_Y)**2)>CYL_R**2
        pts=torch.cat([x[keep],y[keep]],1)
        chunks.append(pts); total+=len(pts)
    return torch.cat(chunks,0)[:n]

def boundaries(n, device):
    y=Y_MIN+(Y_MAX-Y_MIN)*torch.rand(n,1,device=device)
    inlet=torch.cat([torch.full_like(y,X_MIN),y],1)
    h=Y_MAX-Y_MIN
    uin=4*y*(h-y)/(h*h); vin=torch.zeros_like(y)
    xw=X_MIN+(X_MAX-X_MIN)*torch.rand(n,1,device=device)
    walls=torch.cat([torch.cat([xw,torch.full_like(xw,Y_MIN)],1),
                     torch.cat([xw,torch.full_like(xw,Y_MAX)],1)],0)
    theta=2*math.pi*torch.rand(n,1,device=device)
    cyl=torch.cat([CYL_X+CYL_R*torch.cos(theta),CYL_Y+CYL_R*torch.sin(theta)],1)
    return inlet,uin,vin,walls,cyl

def mse(x): return torch.mean(x*x)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--epochs",type=int,default=5000)
    ap.add_argument("--n-collocation",type=int,default=10000)
    ap.add_argument("--lr",type=float,default=1e-3)
    ap.add_argument("--seed",type=int,default=SEED)
    a=ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:",device)
    model=PINN().to(device); opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    interior=sample_interior(a.n_collocation,device)
    inlet,uin,vin,walls,cyl=boundaries(max(1000,a.n_collocation//10),device)
    history=[]
    for epoch in range(1,a.epochs+1):
        opt.zero_grad()
        rc,rx,ry=ns_residuals(model,interior)
        lpde=mse(rc)+mse(rx)+mse(ry)
        pi=model(inlet); pw=model(walls); pc=model(cyl)
        lin=mse(pi[:,0:1]-uin)+mse(pi[:,1:2]-vin)
        lw=mse(pw[:,0:2])+mse(pc[:,0:2])
        outlet=torch.cat([torch.full((len(inlet),1),X_MAX,device=device),
            Y_MIN+(Y_MAX-Y_MIN)*torch.rand(len(inlet),1,device=device)],1)
        lout=mse(model(outlet)[:,2:3])
        loss=lpde+5*lin+5*lw+lout
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        if epoch==1 or epoch%100==0:
            row={"epoch":epoch,"total":float(loss.detach()),"pde":float(lpde.detach()),
                 "inlet":float(lin.detach()),"wall_cylinder":float(lw.detach()),
                 "outlet_pressure":float(lout.detach())}
            history.append(row); print(row)
    out=Path(__file__).resolve().parents[1]/"outputs"; out.mkdir(exist_ok=True)
    torch.save({"model_state_dict":model.state_dict(),"reynolds":REYNOLDS,
      "config":{"epochs":a.epochs,"n_collocation":a.n_collocation,"lr":a.lr,"seed":a.seed}},
      out/"aerotwin_pinn.pt")
    (out/"training_history.json").write_text(json.dumps(history,indent=2))
    print("Saved checkpoint and training history in",out)

if __name__=="__main__": main()
