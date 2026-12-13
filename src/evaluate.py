import argparse,json
from pathlib import Path
import torch
from config import X_MIN,X_MAX,Y_MIN,Y_MAX,CYL_X,CYL_Y,CYL_R
from model import PINN,ns_residuals

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--checkpoint",default="outputs/aerotwin_pinn.pt")
    ap.add_argument("--n",type=int,default=5000); a=ap.parse_args()
    root=Path(__file__).resolve().parents[1]; cp=Path(a.checkpoint)
    if not cp.is_absolute(): cp=root/cp
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(cp,map_location=device); model=PINN().to(device)
    model.load_state_dict(ck["model_state_dict"])
    x=X_MIN+(X_MAX-X_MIN)*torch.rand(a.n,1,device=device)
    y=Y_MIN+(Y_MAX-Y_MIN)*torch.rand(a.n,1,device=device)
    keep=((x-CYL_X)**2+(y-CYL_Y)**2)>CYL_R**2
    pts=torch.cat([x[keep],y[keep]],1)
    rc,rx,ry=ns_residuals(model,pts)
    result={"sample_points":len(pts),
      "continuity_rmse":float(torch.sqrt(torch.mean(rc**2)).detach()),
      "momentum_x_rmse":float(torch.sqrt(torch.mean(rx**2)).detach()),
      "momentum_y_rmse":float(torch.sqrt(torch.mean(ry**2)).detach()),
      "warning":"Residuals alone do not establish physical accuracy; compare with trusted reference data."}
    out=root/"outputs"; out.mkdir(exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
