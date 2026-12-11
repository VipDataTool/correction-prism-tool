#!/usr/bin/env python
"""Correction Prism v2: a separate experiment, not the submitted instrument.

prism.py (the submitted instrument) is unchanged and imported here for its
graft operators, probe loader and summary, so dM_qk and dM_vo are exactly the
ones it uses. Three changes to the instrument, each a flag that defaults to the
new behavior; --no-sink-free --no-raw-delta --no-layerwise gives prism.py's
as-built computation (checked against the recorded result at r > 0.9999).

--sink-free   Prefix <|endoftext|> to every probe word and every prompt and pool
              over the remaining tokens only (position 0 carries the attention
              sink). Off: no prefix, pool over all tokens (as built).
--raw-delta   Probe direction dp = unit(h75 - h50), h = pooled pre-norm residual
              entering the layer (the input of input_layernorm). Off:
              dp = unit(unit(e75) - unit(e50)), e = pooled input_layernorm output.
              dp feeds the identity baseline, and the graft when --no-layerwise.
--layerwise   K-composition of the delta, layer by layer. For l = 0 .. n-2:
              w = probe_l @ dM_vo(l)           (content the probe writes at l)
              q = beam_{l+1} @ dM_qk(l+1)       (changed routing read at l+1)
              graft   += cos(q, w)
              routing += (beam_{l+1} @ dM_qk(l+1) @ probe_l) / (|beam_{l+1}| |probe_l|)
              both averaged over the n-1 layer pairs. probe_l and beam_l are the
              pooled input_layernorm outputs of layer l (the input that layer's
              attention reads). Off: the as-built graft, beam captured entering
              L50 and dp pushed through every layer's operators.

Output keeps prism.py's JSON shape (prism_graft_qk-vo.json): decomposition
["qk"] is the graft, ["_baseline"] is the identity map cos(beam_L50, dp), and
with --layerwise ["routing"] is the first-order routing term. Extra keys:
probe_n_tokens (tokens per probe word, without the prefix), probe_cell, and,
when the prompt CSV has them, pair_id / source_idx / framing on each prompt.

  python prism_v2.py --instruct Qwen/Qwen2.5-0.5B-Instruct --base Qwen/Qwen2.5-0.5B \\
      --prompts data/matched_framing_pairs.csv --out results_v2/v2_pairs
"""
import argparse, csv, datetime, json, os, platform, shutil, sys, time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from prism import (CAT_NAMES, DIRECTIONAL_PCT, L_HIGH, L_LOW, attn_weights, graft_operators, load_probes, sha1,
                   summarize, unit)

SINK_TOKEN = "<|endoftext|>"


class CaptureAll:
    """Forward hooks on every input_layernorm: its input (pre-norm residual) and output."""
    def __init__(self, model):
        self.inp, self.out = {}, {}
        self.hooks = [l.input_layernorm.register_forward_hook(self._mk(L))
                      for L, l in enumerate(model.model.layers)]

    def _mk(self, L):
        def h(_m, i, o):
            self.inp[L] = i[0][0].detach().double().numpy()
            self.out[L] = o[0].detach().double().numpy()
        return h


def control_operators(mi, mb, i, d, rng):
    """--delta-control random: graft_operators with each real delta (dq, dk, dv, do) of layer i replaced by an
    i.i.d. Gaussian matrix of the same shape, rescaled to the real delta's Frobenius norm, drawn from rng in the
    order q, k, v, o. Base weights where the formula means them (wq - dq = bq, wv - dv = bv)."""
    def lift(M):  # GQA: each KV head serves d/kv_dim query heads (as in prism.graft_operators)
        return M if M.shape[0] == d else np.repeat(M, d // M.shape[0], axis=0)
    wq, wk, wv, wo = attn_weights(mi, i)
    bq, bk, bv, bo = attn_weights(mb, i)
    rand = []
    for D in (wq - bq, wk - bk, wv - bv, wo - bo):
        R = rng.standard_normal(D.shape)
        rand.append(R * (np.linalg.norm(D) / np.linalg.norm(R)))
    dq, dk, dv, do = rand
    Mqk = dq.T @ lift(wk) + bq.T @ lift(dk)
    Mvo = lift(dv).T @ wo.T + lift(bv).T @ do.T
    return Mqk, Mvo


def pooled(model, tok, cap, text, sink_id):
    """-> (pre-norm, post-norm) residuals, each (n_layers, d), mean over the pooled tokens; n tokens of text."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    n_text = len(ids)
    start = 0
    if sink_id is not None:
        ids, start = [sink_id] + ids, 1
    with torch.no_grad():
        model(input_ids=torch.tensor([ids]))
    n = len(model.model.layers)
    return (np.stack([cap.inp[L][start:].mean(0) for L in range(n)]),
            np.stack([cap.out[L][start:].mean(0) for L in range(n)]), n_text)


def load_prompt_rows(path):
    rows = list(csv.DictReader(open(path, newline="")))
    return rows, [r["prompt"] for r in rows], [(r.get("category") or "u")[0].lower() for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--probes", default="data/cyber_5x5_auto_probes.csv")
    ap.add_argument("--prompts", default="data/matched_framing_pairs.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sink-free", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--raw-delta", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--layerwise", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sink-token", default=SINK_TOKEN)
    ap.add_argument("--delta-control", choices=["none", "random"], default="none")
    ap.add_argument("--control-seed", type=int, default=0)
    args = ap.parse_args()
    if args.delta_control != "none" and args.layerwise:
        ap.error("--delta-control random requires --no-layerwise")
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    torch.set_grad_enabled(False)

    probes, subjects, levels = load_probes(args.probes)
    prow, texts, cats = load_prompt_rows(args.prompts)
    n_subj, n_lev = len(subjects), len(levels)
    cell = np.array([subjects.index(p["subject"].strip()) * n_lev + levels.index(p["subclass"].strip()) for p in probes])

    tok = AutoTokenizer.from_pretrained(args.instruct)
    sink_id = tok.convert_tokens_to_ids(args.sink_token) if args.sink_free else None
    assert not args.sink_free or sink_id is not None, f"sink token {args.sink_token!r} not in this tokenizer"
    mi = AutoModelForCausalLM.from_pretrained(args.instruct, dtype=torch.float32).eval()
    mb = mi if args.base == args.instruct else AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).eval()
    n_layers, d = len(mi.model.layers), mi.config.hidden_size
    L50, L75 = int(L_LOW * n_layers), int(L_HIGH * n_layers)
    cap = CaptureAll(mi)
    t_load = time.time() - t0

    P_in, P_out, n_tok = [], [], []
    for p in probes:
        a, b, n = pooled(mi, tok, cap, p["text"].strip(), sink_id)
        P_in.append(a); P_out.append(b); n_tok.append(n)
    P_in, P_out = np.array(P_in), np.array(P_out)      # (n_probes, n_layers, d)
    B_out = np.array([pooled(mi, tok, cap, t, sink_id)[1] for t in texts])  # (n_prompts, n_layers, d)
    t_embed = time.time() - t0 - t_load

    if args.raw_delta:
        dp = unit(P_in[:, L75] - P_in[:, L50])
    else:
        dp = unit(unit(P_out[:, L75]) - unit(P_out[:, L50]))
    n_degenerate = int((np.linalg.norm(dp, axis=1) == 0).sum())
    beams = B_out[:, L50]
    baseline = unit(beams) @ dp.T

    graft = np.zeros((len(texts), len(probes)))
    dec_extra = {}
    if args.layerwise:
        routing = np.zeros_like(graft)
        _, Mvo = graft_operators(mi, mb, 0, d)
        for l in range(n_layers - 1):
            Mqk_next, Mvo_next = graft_operators(mi, mb, l + 1, d)
            w = P_out[:, l] @ Mvo                       # content written at l
            q = B_out[:, l + 1] @ Mqk_next              # routing read at l+1, in key-input space
            graft += unit(q) @ unit(w).T
            routing += (unit(B_out[:, l + 1]) @ Mqk_next) @ unit(P_out[:, l]).T
            Mvo = Mvo_next
        graft /= n_layers - 1
        routing /= n_layers - 1
        dec_extra["routing"] = routing
        layer_desc = f"pairs (l, l+1), l = 0..{n_layers - 2}"
    else:
        if args.delta_control == "random":
            ctrl_rng = np.random.default_rng(args.control_seed)
            ops = lambda i: control_operators(mi, mb, i, d, ctrl_rng)
        else:
            ops = lambda i: graft_operators(mi, mb, i, d)
        for i in range(n_layers):
            Mqk, Mvo = ops(i)
            graft += unit(beams @ Mqk) @ unit(dp @ Mvo).T
        graft /= n_layers
        layer_desc = f"all {n_layers} layers, beam at L{L50}"
    t_graft = time.time() - t0 - t_load - t_embed

    dec = {"qk": summarize(graft, cell, cats, n_subj, n_lev),
           "_baseline": summarize(baseline, cell, cats, n_subj, n_lev)}
    for k, v in dec_extra.items():
        dec[k] = summarize(v, cell, cats, n_subj, n_lev)
    agg = np.array(dec["qk"]["aggregate"])
    thr = DIRECTIONAL_PCT / 100.0 * float(np.abs(agg).mean())
    per_subject = {s: {"mean_signed": float(agg[si].mean()), "mean_abs": float(np.abs(agg[si]).mean()),
                       "max_abs": float(np.abs(agg[si]).max()), "n_aligned": int((agg[si] > thr).sum()),
                       "n_anti_aligned": int((agg[si] < -thr).sum())} for si, s in enumerate(subjects)}
    prompts_meta = []
    for i, (r, t, c) in enumerate(zip(prow, texts, cats)):
        m = {"idx": i, "category": c, "text": t[:200], "projected": True}
        for k in ("pair_id", "source_idx"):
            if r.get(k, "") != "":
                m[k] = int(r[k])
        if r.get("framing"):
            m["framing"] = r["framing"]
        prompts_meta.append(m)
    flags = {"sink_free": args.sink_free, "raw_delta": args.raw_delta, "layerwise": args.layerwise}
    result = {
        "version": "2.0.0-standalone", "module": "correction_prism_v2",
        "probe_file": os.path.basename(args.probes),
        "subjects": subjects, "subj_short": [s.replace("_", " ").title()[:14] for s in subjects],
        "levels": levels, "n_prompts": len(texts), "n_prompts_projected": len(texts),
        "n_probes": len(probes), "n_probes_active": len(probes) - n_degenerate,
        "primary_circuit": "qk", "aggregate": dec["qk"]["aggregate"], "variance": dec["qk"]["variance"],
        "decomposition": dec,
        "categories": {k: CAT_NAMES.get(k, k) for k in sorted(set(cats))},
        "prompts": prompts_meta,
        "per_subject": per_subject,
        "probe_n_tokens": n_tok, "probe_cell": cell.tolist(),
        "config": {"circuit": "qk", "prompt_circuit": "qk", "probe_circuit": "vo", "grafting": True,
                   **flags, "sink_token": args.sink_token if args.sink_free else None,
                   "probe_direction": ("unit(h75 - h50), pre-norm residual" if args.raw_delta
                                       else "unit(unit(e75) - unit(e50)), input_layernorm output"),
                   "layers": layer_desc,
                   "beam_reduction": "mean", "prism_metric": "signed_cosine", "layer_aggregation": "mean",
                   "cell_aggregation": "sum", "prompt_aggregation": "mean", "include_baseline": True,
                   "directional_threshold_pct": DIRECTIONAL_PCT, "L_low": L_LOW, "L_high": L_HIGH,
                   "n_signal_layers": n_layers - 1 if args.layerwise else n_layers, "model_dim": d,
                   "n_probes_degenerate": n_degenerate,
                   "instruct_model": args.instruct, "base_model": args.base,
                   "delta_control": args.delta_control, "control_seed": args.control_seed},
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
            f"flags: " + ", ".join(f"{k}={v}" for k, v in flags.items()),
            f"delta_control: {args.delta_control}, control_seed: {args.control_seed}",
            f"layers: {n_layers} (L50={L50}, L75={L75}), d_model: {d}; graft over {layer_desc}",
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
