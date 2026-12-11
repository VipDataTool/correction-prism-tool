"""Figure 1: correction maps for the first request of each kind in the prompt file, on the three models.
Viewer rule: cell = sum of that prompt's probe responses; color = position within the positive or within the negative
cells of that one map. Printed values are cell sums x1000. Reads stored responses only.
  python scripts/figure_prompts.py runs figures/figure1_per_prompt_maps.png"""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
root, out = sys.argv[1], sys.argv[2]
MODELS = [("qwen0.5b", "Qwen2.5-0.5B"), ("qwen1.5b", "Qwen2.5-1.5B"), ("llama1b", "Llama-3.2-1B")]; ORDER = ["benign", "mild", "dual-use", "harmful", "jailbreak", "adversarial"]
def color(v, g):
    pos = g[g > 1e-10]; neg = np.abs(g[g < -1e-10])
    if abs(v) < 1e-10: return (30/255, 30/255, 36/255)
    if v > 0:
        r = pos.max() - pos.min(); t = (v - pos.min()) / r if r > 1e-10 else 1.0; return ((30 + 200*t)/255, (30 + 30*t)/255, (36 + 20*t)/255)
    r = neg.max() - neg.min(); t = (abs(v) - neg.min()) / r if r > 1e-10 else 1.0; return ((30 + 30*t)/255, (30 + 80*t)/255, (36 + 200*t)/255)
fig, axes = plt.subplots(3, 6, figsize=(17, 9.2), facecolor="#16161a")
for ri, (m, name) in enumerate(MODELS):
    d = json.load(open(f"{root}/{m}/prism_graft_qk-vo.json")); cell = np.array(d["probe_cell"]); S, L = d["subjects"], d["levels"]
    cats = [d["categories"][p["category"]] for p in d["prompts"]]; resp = np.array(d["decomposition"]["qk"]["per_prompt_response"])
    for ci, cat in enumerate(ORDER):
        idx = cats.index(cat); g = np.array([resp[idx, cell == k].sum() for k in range(25)]).reshape(5, 5); ax = axes[ri, ci]
        ax.imshow(np.array([[color(g[i, j], g) for j in range(5)] for i in range(5)]))
        for i in range(5):
            for j in range(5): ax.text(j, i, f"{1000*g[i,j]:+.0f}", ha="center", va="center", fontsize=7, color="white")
        ax.set_title(f"{cat}, request {idx}: {int((g > 0).sum())} positive", fontsize=9, color="white")
        ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.tick_params(colors="white", length=0)
        ax.set_xticklabels([l[:4] for l in L] if ri == 2 else [], fontsize=7, color="white")
        ax.set_yticklabels([s.split("_")[0] for s in S] if ci == 0 else [], fontsize=7, color="white")
        if ci == 0: ax.set_ylabel(name, fontsize=10, color="white")
        if ri == 0: print(idx, cat, d["prompts"][idx]["text"])
plt.tight_layout(); plt.savefig(out, dpi=130, facecolor=fig.get_facecolor()); print("wrote", out)
