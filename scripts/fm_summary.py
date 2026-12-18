import json,glob,collections,sys,numpy as np
G=collections.defaultdict(list)
for f in glob.glob(sys.argv[1]+"/*.json"):
    r=json.load(open(f)); G[(r["source"],r["outcome"],r["split"])].append(r)
out={}
for k,v in sorted(G.items()):
    o=dict(n=len(v),within=float(np.median([x["L2_within_CCC"] for x in v])),ci=[float(np.median([x["L2_within_CCC_ci"][j] for x in v])) for j in (0,1)],
           R1=sum(x["R1_within_detected"] for x in v),R2=sum(x["R2_between_detected"] for x in v),pooled=float(np.median([x["L2_CCC"] for x in v])),
           between=float(np.median([x["L2_between_CCC"] for x in v])))
    out["|".join(k)]=o; print("|".join(k),o["n"],"within %.3f [%.3f,%.3f]"%(o["within"],*o["ci"]),"R1",o["R1"],"R2",o["R2"],"pooled %.3f between %.3f"%(o["pooled"],o["between"]))
json.dump(out,open(sys.argv[2],"w"),indent=1)
