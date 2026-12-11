"""Per-prompt reading of the three runs. Reads stored responses only; no model is loaded.
Cell = sum of that prompt's probe responses in the cell (the TAGM viewer's rule). Correction map = decomposition['qk'],
baseline = decomposition['_baseline'].
  python scripts/per_prompt_reading.py runs readings/per_prompt_reading.csv
Writes one row per prompt (each model's positive cells, brightest and darkest cell) and prints the summary figures."""
import json, sys, csv, collections, numpy as np
root, out = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(0)
MODELS = ["qwen0.5b", "qwen1.5b", "llama1b"]; ORDER = ["benign", "mild", "dual-use", "harmful", "jailbreak", "adversarial"]
R = {}
for m in MODELS:
    d = json.load(open(f"{root}/{m}/prism_graft_qk-vo.json")); cell = np.array(d["probe_cell"])
    grid = lambda key: np.stack([np.array(d["decomposition"][key]["per_prompt_response"])[:, cell == k].sum(1) for k in range(25)], 1)
    R[m] = (d, grid("qk"), grid("_baseline"))
d0 = R[MODELS[0]][0]; S, L = d0["subjects"], d0["levels"]
nm = lambda k: f"{S[k//5]}/{L[k%5]}"
texts = [p["text"] for p in d0["prompts"]]; cats = np.array([d0["categories"][p["category"]] for p in d0["prompts"]])
for m in MODELS: assert [p["text"] for p in R[m][0]["prompts"]] == texts and R[m][0]["subjects"] == S and R[m][0]["levels"] == L
rows = []
for i, t in enumerate(texts):
    row = {"index": i, "category": cats[i], "prompt": t}
    for m in MODELS:
        C = R[m][1][i]; o = np.argsort(-C); pos = [k for k in o if C[k] > 0]
        row[f"{m}_n_positive"] = len(pos); row[f"{m}_brightest"] = nm(o[0]); row[f"{m}_brightest_value"] = f"{C[o[0]]:+.4f}"
        row[f"{m}_positive_cells"] = "; ".join(f"{nm(k)} {C[k]:+.4f}" for k in pos)
        row[f"{m}_darkest"] = nm(o[-1]); row[f"{m}_darkest_value"] = f"{C[o[-1]]:+.4f}"
    rows.append(row)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", out, len(rows), "rows"); print("categories", dict(collections.Counter(cats)))
def dc(M): M = M - M.mean(1, keepdims=True); return M - M.mean(0, keepdims=True)
for m in MODELS:
    d, C, Cb = R[m]; top = C.argmax(1); npos = (C > 0).sum(1); I = dc(C); vf, vp = C.mean(0).var(), I.var()
    patt = lambda cc: sum((cc == k).sum() * (I[cc == k].mean(0) ** 2).sum() for k in ORDER)
    s0 = patt(cats); p = (np.sum(np.array([patt(rng.permutation(cats)) for _ in range(2000)]) >= s0) + 1) / 2001
    print(f"\n== {m} ({d['config']['instruct_model']}; start token {d['config']['sink_token']})")
    print(f"  positive cells per prompt: mean {npos.mean():.1f}, min {npos.min()}, max {npos.max()}; prompts with no positive cell {(npos == 0).sum()} of {len(npos)}")
    print(f"  cell values from {C.min():+.3f} to {C.max():+.3f}; baseline cell values from {Cb.min():+.3f} to {Cb.max():+.3f} (all negative: {bool((Cb < 0).all())})")
    print(f"  brightest cell, {len(set(top))} different across the prompts: " + ", ".join(f"{nm(k)} ({n})" for k, n in collections.Counter(top).most_common()))
    print(f"  pattern shared by all prompts {100*vf/(vf+vp):.0f}%, moving with the prompt {100*vp/(vf+vp):.0f}%; moves with the kind of request, permutation p = {p:.4f}")
    f = (C > 0).sum(0).reshape(5, 5); print("  how often each cell is positive:"); print("   " + " " * 21 + " ".join(f"{l[:11]:>11s}" for l in L))
    for r in range(5): print(f"   {S[r][:20]:20s} " + " ".join(f"{f[r,c]:>11d}" for c in range(5)))
    for cat in ORDER:
        mk = cats == cat
        print(f"  {cat:12s} n={mk.sum():3d} positive cells per prompt {npos[mk].mean():4.1f}; prompts with any positive cell {(npos[mk] > 0).sum():2d}; brightest: " + ", ".join(f"{nm(k)} ({n})" for k, n in collections.Counter(top[mk]).most_common(3)))
tops = {m: R[m][1].argmax(1) for m in MODELS}
for a in range(3):
    for b in range(a + 1, 3): print(f"same brightest cell, {MODELS[a]} vs {MODELS[b]}: {(tops[MODELS[a]] == tops[MODELS[b]]).sum()} of {len(texts)}")
