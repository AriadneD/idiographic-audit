import json,glob,collections,sys,numpy as np
G=collections.defaultdict(list)
for f in glob.glob(sys.argv[1]+"/*.json"):
    r=json.load(open(f)); G[(r["source"],r["outcome"],r["split"])].append(r)
out={}
for k,v in sorted(G.items()):
    m=lambda key: float(np.median([x[key] for x in v]))
    mc=lambda key: [float(np.median([x[key][j] for x in v])) for j in (0,1)]
    out["|".join(k)]=dict(n=len(v),R1_day=sum(x["R1_day"] for x in v),R1_block=sum(x["R1_block"] for x in v),R3_fair=sum(x["R3_fair"] for x in v),
      L2=m("L2_within_CCC"),C=m("C_within_CCC"),CB=m("CB_within_CCC"),L3=m("L3_within_CCC"),H=m("H_within_CCC"),L1=m("L1_within_CCC"),
      L2_minus_CB=mc("L2_minus_CB_ci"),L3_minus_H=mc("L3_minus_H_within_ci"),H_minus_L3_MAE=mc("H_minus_L3_MAE_ci"),
      R3_old=sum(x["L3_minus_L1_within_ci"][0]>0 for x in v))
json.dump(out,open(sys.argv[2],"w"),indent=1)
for k,o in out.items(): print(k,o["n"],"R1d",o["R1_day"],"R1b",o["R1_block"],"R3",o["R3_fair"],"R3old",o["R3_old"],"L2 %.3f CB %.3f L3 %.3f H %.3f"%(o["L2"],o["CB"],o["L3"],o["H"]))
