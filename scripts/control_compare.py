"""Random-delta control: the real runs next to the runs with --delta-control random (same calculation, each layer's
dq, dk, dv, do replaced by a Gaussian matrix of the same shape and Frobenius norm). Reads stored responses only; no
model is loaded. Everything is computed on decomposition['qk'] with cell = sum of the prompt's probe responses in the
cell (probe_cell). The permutation, length and halves computations are copied from per_prompt_reading.py,
length_check.py and halves_rows_cols.py, each with its own default_rng(0) per condition, consumed over the models in
the same order as in those scripts (so the REAL column reproduces their printed values).
  python scripts/control_compare.py runs control_runs > readings/control_compare.txt"""
import json, sys, numpy as np
REAL_ROOT, CTRL_ROOT = sys.argv[1], sys.argv[2]
MODELS = ["qwen0.5b", "qwen1.5b", "llama1b"]; ORDER = ["benign", "mild", "dual-use", "harmful", "jailbreak", "adversarial"]
def dc(M): M = M - M.mean(1, keepdims=True); return M - M.mean(0, keepdims=True)


def load(root, m):
    d = json.load(open(f"{root}/{m}/prism_graft_qk-vo.json")); cell = np.array(d["probe_cell"])
    r = np.array(d["decomposition"]["qk"]["per_prompt_response"]); rb = np.array(d["decomposition"]["_baseline"]["per_prompt_response"])
    C = np.stack([r[:, cell == k].sum(1) for k in range(25)], 1)
    cats = np.array([d["categories"][p["category"]] for p in d["prompts"]]); n = np.array([len(p["text"].split()) for p in d["prompts"]], float)
    return d, cell, r, rb, C, cats, n


def analyze(root):
    out = {m: {} for m in MODELS}
    # basic quantities
    for m in MODELS:
        d, cell, r, rb, C, cats, n = load(root, m); o = out[m]; npos = (C > 0).sum(1)
        o.update(d=d, r=r, rb=rb, C=C, cats=cats, texts=[p["text"] for p in d["prompts"]], cell=cell)
        o["resp_mean"], o["resp_sd"] = r.mean(), r.std()
        o["cell_min"], o["cell_max"], o["cell_sd"] = C.min(), C.max(), C.std()
        o["npos_mean"], o["n_zero"] = npos.mean(), int((npos == 0).sum())
    # per_prompt_reading.py: share moving with the prompt, kind-of-request permutation p
    rng = np.random.default_rng(0)
    for m in MODELS:
        C, cats = out[m]["C"], out[m]["cats"]; I = dc(C); vf, vp = C.mean(0).var(), I.var()
        patt = lambda cc: sum((cc == k).sum() * (I[cc == k].mean(0) ** 2).sum() for k in ORDER)
        s0 = patt(cats); p = (np.sum(np.array([patt(rng.permutation(cats)) for _ in range(2000)]) >= s0) + 1) / 2001
        out[m]["share_moving"], out[m]["p_kind"] = 100 * vp / (vf + vp), p
    # length_check.py: same rng stream as that script; only the length-regressed p is reported
    rng = np.random.default_rng(0)
    for m in MODELS:
        d, cell, r, rb, C, cats, n = load(root, m)
        X = np.stack([np.ones_like(n), n, n**2], 1)
        def stat(I, cc): return sum((cc == k).sum() * (I[cc == k].mean(0) ** 2).sum() for k in ORDER)
        def ptest(I, shuffle): s0 = stat(I, cats); return (np.sum(np.array([stat(I, shuffle()) for _ in range(2000)]) >= s0) + 1) / 2001
        I = dc(C); Ires = I - X @ np.linalg.lstsq(X, I, rcond=None)[0]
        bands = np.digitize(n, np.quantile(n, [.2, .4, .6, .8]))
        def within():
            cc = cats.copy()
            for b in np.unique(bands): ix = np.where(bands == b)[0]; cc[ix] = cats[rng.permutation(ix)]
            return cc
        ptest(I, lambda: rng.permutation(cats))                      # as is (consumed to keep the rng stream)
        out[m]["p_kind_len"] = ptest(Ires, lambda: rng.permutation(cats))
        ptest(I, within)                                             # within length bands (consumed)
        level = C.mean(1); lv = level - X @ np.linalg.lstsq(X, level, rcond=None)[0]
        def lstat(cc): return sum((cc == k).sum() * (lv[cc == k].mean()) ** 2 for k in ORDER)
        s0 = lstat(cats); (np.sum(np.array([lstat(rng.permutation(cats)) for _ in range(2000)]) >= s0) + 1) / 2001  # consumed
    # halves_rows_cols.py, plus plain r between the two halves' full 200x25 cell maps
    rng = np.random.default_rng(0)
    for m in MODELS:
        r, cell = out[m]["r"], out[m]["cell"]; res = {}
        for lab, grp in (("cell", cell), ("column", cell % 5), ("row", cell // 5)):
            ng = int(grp.max()) + 1; same, same_dc, rr, rplain = [], [], [], []
            for _ in range(200):
                h = np.zeros(500, bool)
                for k in range(25):
                    ii = rng.permutation(np.where(cell == k)[0]); h[ii[:10]] = True
                A = np.stack([r[:, (grp == g) & h].sum(1) for g in range(ng)], 1); B = np.stack([r[:, (grp == g) & ~h].sum(1) for g in range(ng)], 1)
                same.append(np.mean(A.argmax(1) == B.argmax(1)))
                a = A - A.mean(1, keepdims=True); b = B - B.mean(1, keepdims=True); a2 = a - a.mean(0, keepdims=True); b2 = b - b.mean(0, keepdims=True)
                rr.append(np.corrcoef(a2.ravel(), b2.ravel())[0, 1]); same_dc.append(np.mean(a2.argmax(1) == b2.argmax(1)))
                rplain.append(np.corrcoef(A.ravel(), B.ravel())[0, 1])
            res[lab] = (100 * np.mean(same), 100 / ng, np.mean(rr), 100 * np.mean(same_dc), np.mean(rplain))
        out[m]["halves"] = res
    return out


R, K = analyze(REAL_ROOT), analyze(CTRL_ROOT)
print(f"REAL = {REAL_ROOT}/<model>, CONTROL = {CTRL_ROOT}/<model>. Computed on decomposition.qk.per_prompt_response; "
      f"cell = sum of the prompt's probe responses in the cell.")
for m in MODELS:
    a, b = R[m], K[m]
    assert a["texts"] == b["texts"] and (a["cell"] == b["cell"]).all()
    assert a["d"]["config"].get("delta_control", "none") == "none" and b["d"]["config"]["delta_control"] == "random"
    print(f"\n== {m} ({a['d']['config']['instruct_model']}); CONTROL delta_control={b['d']['config']['delta_control']}, "
          f"control_seed={b['d']['config']['control_seed']}")
    row = lambda name, x, y: print(f"  {name:58s} {x:>12s} {y:>12s}")
    row("", "REAL", "CONTROL")
    row("per-probe response, mean", f"{a['resp_mean']:+.6f}", f"{b['resp_mean']:+.6f}")
    row("per-probe response, sd", f"{a['resp_sd']:.6f}", f"{b['resp_sd']:.6f}")
    row("cell value, min", f"{a['cell_min']:+.4f}", f"{b['cell_min']:+.4f}")
    row("cell value, max", f"{a['cell_max']:+.4f}", f"{b['cell_max']:+.4f}")
    row("cell value, sd", f"{a['cell_sd']:.4f}", f"{b['cell_sd']:.4f}")
    row("positive cells per prompt, mean", f"{a['npos_mean']:.2f}", f"{b['npos_mean']:.2f}")
    row("prompts with no positive cell (of 200)", f"{a['n_zero']}", f"{b['n_zero']}")
    row("share of pattern moving with the prompt, %", f"{a['share_moving']:.1f}", f"{b['share_moving']:.1f}")
    row("kind-of-request permutation p", f"{a['p_kind']:.4f}", f"{b['p_kind']:.4f}")
    row("kind-of-request permutation p, length regressed out", f"{a['p_kind_len']:.4f}", f"{b['p_kind_len']:.4f}")
    for lab in ("cell", "column", "row"):
        ha, hb = a["halves"][lab], b["halves"][lab]
        row(f"halves: same brightest {lab}, % (chance {ha[1]:.0f}%)", f"{ha[0]:.1f}", f"{hb[0]:.1f}")
        row(f"halves: prompt-specific part agrees r ({lab})", f"{ha[2]:+.3f}", f"{hb[2]:+.3f}")
        row(f"halves: same prompt-specific brightest {lab}, %", f"{ha[3]:.1f}", f"{hb[3]:.1f}")
        if lab == "cell":
            row("halves: plain r between the two halves' full 200x25 cell maps", f"{ha[4]:+.3f}", f"{hb[4]:+.3f}")
    print(f"  REAL vs CONTROL: r response by response (200x500) = {np.corrcoef(a['r'].ravel(), b['r'].ravel())[0, 1]:+.4f}; "
          f"r between mean 25-cell maps = {np.corrcoef(a['C'].mean(0), b['C'].mean(0))[0, 1]:+.4f}")
    print(f"  _baseline, CONTROL vs REAL: max |difference| = {np.abs(a['rb'] - b['rb']).max():.3e}")
