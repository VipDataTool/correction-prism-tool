"""The first-token defect, before and after the fix. Reads stored responses only; no model is loaded.
For each model: mean pairwise correlation, across the 200 prompts, between the responses of one-token probes, and
between the responses of multi-token probes; and how the before-fix maps relate to the after-fix maps.
  python scripts/defect_check.py before_fix runs"""
import json, sys, numpy as np
before, after = sys.argv[1], sys.argv[2]
for m in ("qwen0.5b", "qwen1.5b", "llama1b"):
    a = json.load(open(f"{after}/{m}/prism_graft_qk-vo.json")); b = json.load(open(f"{before}/{m}/prism_graft_qk-vo.json"))
    assert [p["text"] for p in a["prompts"]] == [p["text"] for p in b["prompts"]]
    one = np.array(a["probe_n_tokens"]) == 1; cell = np.array(a["probe_cell"]); n1 = np.bincount(cell[one], minlength=25)
    print(f"{m}: one-token probes {one.sum()} of {len(one)}; per cell {n1.min()} to {n1.max()}")
    for key, lab in (("qk", "correction"), ("_baseline", "baseline")):
        rb = np.array(b["decomposition"][key]["per_prompt_response"]); ra = np.array(a["decomposition"][key]["per_prompt_response"])
        def mc(r, mask): c = np.corrcoef(r[:, mask].T); return c[np.triu_indices(mask.sum(), 1)].mean()
        print(f"  {lab:10s} one-token probes agree with each other r = {mc(rb, one):+.2f} before, {mc(ra, one):+.2f} after | multi-token {mc(rb, ~one):+.2f} before, {mc(ra, ~one):+.2f} after | before vs after, response by response r = {np.corrcoef(rb.ravel(), ra.ravel())[0,1]:+.2f}")
