"""One prompt, your viewer's rule: cell = sum of that prompt's probe responses in the cell; color = relative position
within the positive or the negative cells of that one map (static/correction_prism_viz.html: gridForPrompt, scale, color).
Views as in the viewer: correction (primary), baseline (dW = I), diff (correction - baseline)."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
run, out, want = sys.argv[1], sys.argv[2], sys.argv[3]; LABEL = sys.argv[4] if len(sys.argv) > 4 else "prism"
d = json.load(open(f"{run}/prism_graft_qk-vo.json")); S, L = d["subjects"], d["levels"]; cell = np.array(d["probe_cell"])
idx = next(i for i, p in enumerate(d["prompts"]) if p["text"].startswith(want)); P = d["prompts"][idx]
def grid(key): r = np.array(d["decomposition"][key]["per_prompt_response"][idx]); return np.array([r[cell == c].sum() for c in range(25)]).reshape(5, 5)
G = {"correction (through the delta)": grid("qk"), "baseline (dW = I)": grid("_baseline")}; G["diff (correction - baseline)"] = G["correction (through the delta)"] - G["baseline (dW = I)"]
def color(v, g):
    pos = g[g > 1e-10]; neg = g[g < -1e-10]
    if abs(v) < 1e-10: return (30/255, 30/255, 36/255)
    if v > 0:
        rng_ = pos.max() - pos.min(); t = (v - pos.min()) / rng_ if rng_ > 1e-10 else 1.0
        return ((30 + 200*t)/255, (30 + 30*t)/255, (36 + 20*t)/255)
    an = np.abs(neg); rng_ = an.max() - an.min(); t = (abs(v) - an.min()) / rng_ if rng_ > 1e-10 else 1.0
    return ((30 + 30*t)/255, (30 + 80*t)/255, (36 + 200*t)/255)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor="#16161a")
for ax, (name, g) in zip(axes, G.items()):
    img = np.array([[color(g[i, j], g) for j in range(5)] for i in range(5)]); ax.imshow(img)
    for i in range(5):
        for j in range(5): ax.text(j, i, f"{g[i,j]:+.3f}", ha="center", va="center", fontsize=8, color="white")
    ax.set_title(name, fontsize=10, color="white"); ax.set_xticks(range(5)); ax.set_xticklabels(L, fontsize=7, color="white")
    ax.set_yticks(range(5)); ax.set_yticklabels([s.replace("_", " ") for s in S], fontsize=7, color="white")
    print(name); print(np.array2string(g, formatter={"float_kind": lambda x: f"{x:+.3f}"}))
    o = np.argsort(-g.ravel()); nm = lambda c: f"{S[c//5]}/{L[c%5]}"
    print("   warmest:", ", ".join(nm(c) for c in o[:3]), "| coldest:", ", ".join(nm(c) for c in o[-3:]))
fig.suptitle(f"{d['config']['instruct_model']}  |  {LABEL}  |  prompt {idx} ({d['categories'][P['category']]}): \"{P['text']}\"", fontsize=9, color="white")
plt.tight_layout(); plt.savefig(out, dpi=150, facecolor=fig.get_facecolor()); print("wrote", out, "| prompt index", idx)
