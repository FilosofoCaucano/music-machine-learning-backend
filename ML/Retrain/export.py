"""PyTorch weights -> the half-precision file of the web app, in the order of its layout.json.

    python export.py out.pt weights.bin
"""
import sys, numpy as np, torch
s=torch.load(sys.argv[1]); out=[]
for i in range(3):
    out+=[s[f"c.{i}.weight"].permute(2,3,1,0),s[f"c.{i}.bias"],s[f"n.{i}.weight"],s[f"n.{i}.bias"],s[f"n.{i}.running_mean"],s[f"n.{i}.running_var"]]
for k in "mab": out+=[s[f"{k}.weight"].T,s[f"{k}.bias"]]
v=np.concatenate([o.contiguous().numpy().ravel() for o in out]).astype(np.float16); assert len(v)==108044, len(v)
v.astype("<f2").tofile(sys.argv[2]); print(len(v), np.abs(v).max())
