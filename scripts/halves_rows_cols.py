"""The random-halves check of halves.py, read at three levels: single cells (20 probes each), whole columns
(the 5 frames, 100 probes each) and whole rows (the 5 subjects, 100 probes each). Saved responses only, no model.
Correction map. Each cell's 20 probes are split at random into halves of 10 (200 splits, seed 0); a column or row
half is the sum of its five cell halves. Printed per level: share of prompts with the same brightest group in both
halves (and chance), agreement of the part that changes with the prompt, and share with the same prompt-specific
brightest group.
  python scripts/halves_rows_cols.py runs        (run from the _prism_handoff folder)"""
import json, sys, numpy as np
R = sys.argv[1]; rng = np.random.default_rng(0)
for name, rel in (("Qwen 0.5B", "qwen0.5b"), ("Qwen 1.5B", "qwen1.5b"), ("Llama 1B", "llama1b")):
    d = json.load(open(f"{R}/{rel}/prism_graft_qk-vo.json")); cell = np.array(d["probe_cell"]); r = np.array(d["decomposition"]["qk"]["per_prompt_response"]); out = []
    for lab, grp in (("cell", cell), ("column", cell % 5), ("row", cell // 5)):
        ng = int(grp.max()) + 1; same, same_dc, rr = [], [], []
        for _ in range(200):
            h = np.zeros(500, bool)
            for k in range(25):
                ii = rng.permutation(np.where(cell == k)[0]); h[ii[:10]] = True
            A = np.stack([r[:, (grp == g) & h].sum(1) for g in range(ng)], 1); B = np.stack([r[:, (grp == g) & ~h].sum(1) for g in range(ng)], 1)
            same.append(np.mean(A.argmax(1) == B.argmax(1)))
            a = A - A.mean(1, keepdims=True); b = B - B.mean(1, keepdims=True); a2 = a - a.mean(0, keepdims=True); b2 = b - b.mean(0, keepdims=True)
            rr.append(np.corrcoef(a2.ravel(), b2.ravel())[0, 1]); same_dc.append(np.mean(a2.argmax(1) == b2.argmax(1)))
        out.append(f"{lab}: same brightest {100*np.mean(same):4.1f}% (chance {100/ng:.0f}%), prompt-specific part agrees r={np.mean(rr):+.2f}, same prompt-specific brightest {100*np.mean(same_dc):4.1f}%")
    print(f"{name:9s} | " + " | ".join(out))
