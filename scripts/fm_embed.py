#!/usr/bin/env python3
"""Embed each row's recent sensor window with a pretrained time-series foundation model (Chronos-2).
Inputs per row: the participant's last W observed rows (inclusive) of the first K principal components of the
standardized daily features (label-free). Output: the row's features replaced by the mean-pooled embedding (768)."""
import sys, warnings, time
import numpy as np, pandas as pd, torch
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from dpaudit.data import feature_columns

def embed_frame(df, W, K=8, model="amazon/chronos-2", batch=256):
    from chronos import BaseChronosPipeline
    torch.set_num_threads(2)
    p = BaseChronosPipeline.from_pretrained(model, device_map="cpu")
    df = df.sort_values(["pid", "date"]).reset_index(drop=True)
    f = feature_columns(df)
    X = SimpleImputer(strategy="median").fit_transform(df[f]); X = StandardScaler().fit_transform(X)
    Z = PCA(n_components=K, random_state=0).fit_transform(X)
    wins = np.zeros((len(df), K, W), np.float32)
    for _, idx in df.groupby("pid").groups.items():
        idx = np.asarray(idx); z = Z[idx]
        for j, row in enumerate(idx):
            seg = z[max(0, j - W + 1): j + 1]
            if len(seg) < W: seg = np.vstack([np.repeat(seg[:1], W - len(seg), 0), seg])
            wins[row] = seg.T
    out = np.zeros((len(df), 768), np.float32); t = time.time()
    for s in range(0, len(df), batch):
        e = p.embed(torch.from_numpy(wins[s:s + batch]))
        e = e[0] if isinstance(e, tuple) else e
        out[s:s + batch] = np.stack([x.float().mean(dim=(0, 1)).numpy() for x in e])
        print(f"{min(s + batch, len(df))}/{len(df)} {time.time() - t:.0f}s", flush=True)
    emb = pd.DataFrame(out, columns=[f"f_fm_{i}" for i in range(768)])
    return pd.concat([df.drop(columns=f), emb], axis=1)

if __name__ == "__main__":
    import extra_metrics as em
    source, outcome, root, W, outp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    df, low = em.load(source, outcome, root, ".")
    embed_frame(df, W).to_pickle(outp)
