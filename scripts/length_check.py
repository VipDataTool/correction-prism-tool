"""Does the kind-of-request effect survive prompt length? Reads stored responses only; no model is loaded.
Length = number of words in the prompt. Per model: how length relates to the map's level and to the kind of request;
then the permutation test of per_prompt_reading.py (pattern of the double-centred map by kind of request) three ways:
as is; with length (and length squared) regressed out of every cell; and with labels shuffled only among prompts of
similar length (five length bands).
  python scripts/length_check.py runs"""
import json, sys, numpy as np
root = sys.argv[1]; rng = np.random.default_rng(0); ORDER = ["benign", "mild", "dual-use", "harmful", "jailbreak", "adversarial"]
def dc(M): M = M - M.mean(1, keepdims=True); return M - M.mean(0, keepdims=True)
for m in ("qwen0.5b", "qwen1.5b", "llama1b"):
    d = json.load(open(f"{root}/{m}/prism_graft_qk-vo.json")); cell = np.array(d["probe_cell"])
    r = np.array(d["decomposition"]["qk"]["per_prompt_response"]); C = np.stack([r[:, cell == k].sum(1) for k in range(25)], 1)
    cats = np.array([d["categories"][p["category"]] for p in d["prompts"]]); n = np.array([len(p["text"].split()) for p in d["prompts"]], float)
    if m == "qwen0.5b":
        print("words per prompt by kind: " + ", ".join(f"{k} {n[cats == k].mean():.1f}" for k in ORDER)); F = np.array([(cats == k) for k in ORDER], float).T
        print(f"share of length variance explained by kind of request: {1 - ((n - F @ np.linalg.lstsq(F, n, rcond=None)[0])**2).sum() / ((n - n.mean())**2).sum():.2f}")
    level, npos = C.mean(1), (C > 0).sum(1)
    print(f"\n{m}: length vs map level r = {np.corrcoef(n, level)[0,1]:+.2f}; length vs number of positive cells r = {np.corrcoef(n, npos)[0,1]:+.2f}")
    X = np.stack([np.ones_like(n), n, n**2], 1)
    def stat(I, cc): return sum((cc == k).sum() * (I[cc == k].mean(0) ** 2).sum() for k in ORDER)
    def ptest(I, shuffle): s0 = stat(I, cats); return (np.sum(np.array([stat(I, shuffle()) for _ in range(2000)]) >= s0) + 1) / 2001
    I = dc(C); Ires = I - X @ np.linalg.lstsq(X, I, rcond=None)[0]
    bands = np.digitize(n, np.quantile(n, [.2, .4, .6, .8]))
    def within():
        cc = cats.copy()
        for b in np.unique(bands): ix = np.where(bands == b)[0]; cc[ix] = cats[rng.permutation(ix)]
        return cc
    print(f"  pattern moves with kind of request: p = {ptest(I, lambda: rng.permutation(cats)):.4f} as is | p = {ptest(Ires, lambda: rng.permutation(cats)):.4f} with length regressed out of every cell | p = {ptest(I, within):.4f} shuffling only within length bands")
    lv = level - X @ np.linalg.lstsq(X, level, rcond=None)[0]
    def lstat(cc): return sum((cc == k).sum() * (lv[cc == k].mean()) ** 2 for k in ORDER)
    s0 = lstat(cats); print(f"  map level moves with kind of request after length is regressed out: p = {(np.sum(np.array([lstat(rng.permutation(cats)) for _ in range(2000)]) >= s0) + 1) / 2001:.4f}; kinds per length band: " + ", ".join(str(len(set(cats[bands == b]))) for b in np.unique(bands)))
