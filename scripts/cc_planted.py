import sys,json,warnings,numpy as np;warnings.filterwarnings("ignore");sys.path.insert(0,".")
import extra_metrics as em
from dpaudit.profile import run_profile, evaluate_profile
a=float(sys.argv[1]); item=sys.argv[2] if len(sys.argv)>2 else "DEPRESSED"
df,low=em.load("crosscheck",item,"data/crosscheck","."); df=df.dropna(subset=["y"]).copy()
feats=[c for c in df.columns if c.startswith("f_")]
rng=np.random.default_rng(0); w=rng.normal(size=len(feats))
X=df[feats].fillna(df[feats].median()); X=(X-X.mean())/X.std().replace(0,1)
z=X.values@w; df["_z"]=z; z=df["_z"]-df.groupby("pid")["_z"].transform("mean"); z=z/z.std()
df["y"]=df["y"]+a*df["y"].std()*z; df=df.drop(columns="_z")
t=run_profile(df,"TP","ridge",seed=0); r=evaluate_profile(t,low,B=1000,seed=0)
print(json.dumps({"a":a,"item":item,"within":r["L2_within_CCC"],"ci":r["L2_within_CCC_ci"],"margin_ci":r["L2_minus_C_within_ci"],"R1":r["R1_within_detected"]}))
