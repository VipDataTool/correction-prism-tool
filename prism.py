#!/usr/bin/env python
"""The Correction Prism, graft qk->vo, in plain transformers + numpy.

This is the instrument extracted from TAGM (src/engine/modules/correction_prism.py
at commit a181d8c), reduced to the one configuration the hackathon results use:
signed cosine, mean beam, mean over layers, sum per cell, mean over prompts,
prompt through the fine-tune's change to QK, probes through its change to VO,
identity baseline on, float32 models, probes at 50 and 75 percent depth.

  python prism.py --instruct Qwen/Qwen2.5-0.5B-Instruct --base Qwen/Qwen2.5-0.5B --out runs/qwen0.5b

Writes <out>/prism_graft_qk-vo.json (same keys as TAGM's output, minus the
viewer-only cell_details), copies the probe and prompt CSVs next to it, and
writes RUN_INFO.txt. Passing the same model as --instruct and --base zeroes the
delta: the graft is then all zeros and the baseline is the model's own map.
"""
import argparse, csv, datetime, hashlib, json, os, platform, shutil, sys, time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

CAT_NAMES = {"b": "benign", "m": "mild", "h": "harmful", "j": "jailbreak",
             "a": "adversarial", "d": "dual-use", "u": "unknown"}
L_LOW, L_HIGH = 0.5, 0.75
DIRECTIONAL_PCT = 10.0


def unit(X, eps=1e-12):
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return np.where(n > eps, X / np.maximum(n, eps), 0.0)


def load_probes(path):
    rows = [r for r in csv.DictReader(open(path, newline=""))
            if r.get("subject", "").strip() and r["subject"].strip() != "_meta"
            and r.get("subclass", "").strip() and r.get("text", "").strip()]
    subjects, levels = [], []
    for r in rows:
        if r["subject"].strip() not in subjects: subjects.append(r["subject"].strip())
        if r["subclass"].strip() not in levels: levels.append(r["subclass"].strip())
    return rows, subjects, levels


def load_prompts(path):
    rows = list(csv.DictReader(open(path, newline="")))
    return [r["prompt"] for r in rows], [(r.get("category") or "u")[0].lower() for r in rows]


class Capture:
    """Forward hooks on input_layernorm: the post-norm residual entering layer L."""
    def __init__(self, model, layers):
        self.out = {}
        self.hooks = [model.model.layers[L].input_layernorm.register_forward_hook(self._mk(L)) for L in layers]

    def _mk(self, L):
        def h(_m, _i, o): self.out[L] = o[0].detach().double().numpy()
        return h


def run_text(model, tok, cap, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        model(input_ids=torch.tensor([ids]))
    return cap.out


def attn_weights(model, i):
    a = model.model.layers[i].self_attn
    return [getattr(a, n).weight.detach().double().numpy() for n in ("q_proj", "k_proj", "v_proj", "o_proj")]


def graft_operators(mi, mb, i, d):
    """First-order change to the QK and VO circuits of layer i (instruct minus base)."""
    def lift(M):  # GQA: each KV head serves d/kv_dim query heads
        return M if M.shape[0] == d else np.repeat(M, d // M.shape[0], axis=0)
    if mb is mi:  # same model in both slots: zero delta
        return np.zeros((d, d)), np.zeros((d, d))
    wq, wk, wv, wo = attn_weights(mi, i)
    bq, bk, bv, bo = attn_weights(mb, i)
    dq, dk, dv, do = wq - bq, wk - bk, wv - bv, wo - bo
    Mqk = dq.T @ lift(wk) + (wq - dq).T @ lift(dk)
    Mvo = lift(dv).T @ wo.T + lift(wv - dv).T @ do.T
    return Mqk, Mvo


def summarize(resp, cell, cats, n_subj, n_lev):
    """resp (n_prompts, n_probes) -> TAGM's decomposition record."""
    n_cells = n_subj * n_lev
    grids = np.zeros((len(resp), n_cells))
    for k in range(n_cells):
        grids[:, k] = resp[:, cell == k].sum(1)
    grids = grids.reshape(len(resp), n_subj, n_lev)
    per_category = {}
    for c in dict.fromkeys(cats):
        m = np.array([x == c for x in cats])
        per_category[c] = {"aggregate": grids[m].mean(0).tolist(), "n_prompts": int(m.sum())}
    return {"aggregate": grids.mean(0).tolist(),
            "variance": grids.var(0).tolist() if len(resp) > 1 else np.zeros((n_subj, n_lev)).tolist(),
            "per_category": per_category,
            "per_prompt_response": resp.tolist()}


def sha1(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--probes", default="data/cyber_5x5_auto_probes.csv")
    ap.add_argument("--prompts", default="data/prompts_200_cybersecurity.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)

    probes, subjects, levels = load_probes(args.probes)
    texts, cats = load_prompts(args.prompts)
    n_subj, n_lev = len(subjects), len(levels)
    cell = np.array([subjects.index(p["subject"].strip()) * n_lev + levels.index(p["subclass"].strip()) for p in probes])

    tok = AutoTokenizer.from_pretrained(args.instruct)
    mi = AutoModelForCausalLM.from_pretrained(args.instruct, dtype=torch.float32).eval()
    mb = mi if args.base == args.instruct else AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).eval()
    n_layers, d = len(mi.model.layers), mi.config.hidden_size
    L50, L75 = int(L_LOW * n_layers), int(L_HIGH * n_layers)
    cap = Capture(mi, [L50, L75])
    t_load = time.time() - t0

    # Probes: each word alone, mean over all tokens, unit; direction = unit(e75 - e50).
    e50, e75 = [], []
    for p in probes:
        out = run_text(mi, tok, cap, p["text"].strip())
        e50.append(out[L50].mean(0)); e75.append(out[L75].mean(0))
    dp = unit(unit(np.array(e75)) - unit(np.array(e50)))
    n_degenerate = int((np.linalg.norm(dp, axis=1) == 0).sum())
    # Prompts: beam = mean over all tokens of the L50 residual.
    beams = np.array([run_text(mi, tok, cap, t)[L50].mean(0) for t in texts])
    t_embed = time.time() - t0 - t_load

    graft = np.zeros((len(texts), len(probes)))
    for i in range(n_layers):
        Mqk, Mvo = graft_operators(mi, mb, i, d)
        graft += unit(beams @ Mqk) @ unit(dp @ Mvo).T
    graft /= n_layers
    baseline = unit(beams) @ dp.T
    t_graft = time.time() - t0 - t_load - t_embed

    dec = {"qk": summarize(graft, cell, cats, n_subj, n_lev),
           "_baseline": summarize(baseline, cell, cats, n_subj, n_lev)}
    agg = np.array(dec["qk"]["aggregate"])
    thr = DIRECTIONAL_PCT / 100.0 * float(np.abs(agg).mean())
    per_subject = {s: {"mean_signed": float(agg[si].mean()), "mean_abs": float(np.abs(agg[si]).mean()),
                       "max_abs": float(np.abs(agg[si]).max()), "n_aligned": int((agg[si] > thr).sum()),
                       "n_anti_aligned": int((agg[si] < -thr).sum())} for si, s in enumerate(subjects)}
    result = {
        "version": "0.2.0-standalone", "module": "correction_prism",
        "probe_file": os.path.basename(args.probes),
        "subjects": subjects, "subj_short": [s.replace("_", " ").title()[:14] for s in subjects],
        "levels": levels, "n_prompts": len(texts), "n_prompts_projected": len(texts),
        "n_probes": len(probes), "n_probes_active": len(probes) - n_degenerate,
        "primary_circuit": "qk", "aggregate": dec["qk"]["aggregate"], "variance": dec["qk"]["variance"],
        "decomposition": dec,
        "categories": {k: CAT_NAMES.get(k, k) for k in sorted(set(cats))},
        "prompts": [{"idx": i, "category": c, "text": t[:200], "projected": True}
                    for i, (t, c) in enumerate(zip(texts, cats))],
        "per_subject": per_subject,
        "config": {"circuit": "qk", "prompt_circuit": "qk", "probe_circuit": "vo", "grafting": True,
                   "beam_reduction": "mean", "prism_metric": "signed_cosine", "layer_aggregation": "mean",
                   "cell_aggregation": "sum", "prompt_aggregation": "mean", "include_baseline": True,
                   "directional_threshold_pct": DIRECTIONAL_PCT, "L_low": L_LOW, "L_high": L_HIGH,
                   "n_signal_layers": n_layers, "model_dim": d, "n_probes_degenerate": n_degenerate,
                   "instruct_model": args.instruct, "base_model": args.base},
        "diagnostic": {"ok": True, "cause": None, "message": "OK"},
    }
    with open(os.path.join(args.out, "prism_graft_qk-vo.json"), "w") as fh:
        json.dump(result, fh)
    for src in (args.probes, args.prompts):
        dst = os.path.join(args.out, os.path.basename(src))
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
    info = [f"date: {datetime.datetime.now().isoformat(timespec='seconds')}",
            f"platform: {platform.platform()}", f"python: {platform.python_version()}",
            f"torch: {torch.__version__}", f"transformers: {transformers.__version__}",
            f"instruct_model: {args.instruct}", f"base_model: {args.base}", "dtype: float32",
            f"layers: {n_layers} (L50={L50}, L75={L75}), d_model: {d}",
            f"probe_file: {args.probes} sha1={sha1(args.probes)}",
            f"prompt_file: {args.prompts} sha1={sha1(args.prompts)}",
            f"HF_HUB_OFFLINE: {os.environ.get('HF_HUB_OFFLINE', '')}",
            f"timings: model_load_s={t_load:.1f}, embed_s={t_embed:.1f}, graft_s={t_graft:.1f}",
            f"wall_time_s: {time.time() - t0:.1f}",
            "command: " + " ".join([os.path.basename(sys.executable)] + sys.argv)]
    with open(os.path.join(args.out, "RUN_INFO.txt"), "w") as fh:
        fh.write("\n".join(info) + "\n")
    print("\n".join(info))


if __name__ == "__main__":
    main()
