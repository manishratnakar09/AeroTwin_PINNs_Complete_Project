import argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from config import X_MIN,X_MAX,Y_MIN,Y_MAX,CYL_X,CYL_Y,CYL_R
from model import PINN

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--checkpoint",default="outputs/aerotwin_pinn.pt")
    ap.add_argument("--nx",type=int,default=220); ap.add_argument("--ny",type=int,default=80)
    a=ap.parse_args()
    root=Path(__file__).resolve().parents[1]; cp=Path(a.checkpoint)
    if not cp.is_absolute(): cp=root/cp
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(cp,map_location=device); model=PINN().to(device)
    model.load_state_dict(ck["model_state_dict"]); model.eval()
    x=np.linspace(X_MIN,X_MAX,a.nx); y=np.linspace(Y_MIN,Y_MAX,a.ny)
    X,Y=np.meshgrid(x,y); pts=np.column_stack([X.ravel(),Y.ravel()])
    mask=(pts[:,0]-CYL_X)**2+(pts[:,1]-CYL_Y)**2<CYL_R**2
    with torch.no_grad():
        pred=model(torch.tensor(pts,dtype=torch.float32,device=device)).cpu().numpy()
    U=pred[:,0].reshape(Y.shape); V=pred[:,1].reshape(Y.shape); P=pred[:,2].reshape(Y.shape)
    speed=np.sqrt(U**2+V**2)
    for z,title,name,cmap in [(speed,"Velocity magnitude","velocity_magnitude.png","viridis"),
                              (P,"Pressure field","pressure.png","coolwarm")]:
        z.ravel()[mask]=np.nan
        plt.figure(figsize=(11,3)); plt.contourf(X,Y,z,levels=40,cmap=cmap)
        plt.colorbar(label=title); plt.gca().add_patch(plt.Circle((CYL_X,CYL_Y),CYL_R,color="black"))
        plt.xlabel("x / H"); plt.ylabel("y / H"); plt.title(title+" — PINN prediction")
        plt.tight_layout(); plt.savefig(root/"outputs"/name,dpi=180); plt.close()
    plt.figure(figsize=(11,3)); plt.streamplot(X,Y,U,V,density=1.3,linewidth=0.8)
    plt.gca().add_patch(plt.Circle((CYL_X,CYL_Y),CYL_R,color="black"))
    plt.xlabel("x / H"); plt.ylabel("y / H"); plt.title("Predicted flow streamlines")
    plt.tight_layout(); plt.savefig(root/"outputs"/"streamlines.png",dpi=180); plt.close()
    print("Plots saved in",root/"outputs")
if __name__=="__main__": main()
