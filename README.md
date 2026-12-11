# correction-prism

Data, code and results for *The Correction Prism*, an entry in the AI Alignment Hackathon in Brazil (December 2026, track 4).

The Correction Prism shines one prompt through the difference between an instruct model and its base, onto a lattice of probe words generated from a model's own vocabulary, and shows as a heatmap which cells glow. It is a module of TAGM (Transformer Alignment Gradient Metrology); this folder is that instrument as a standalone script, using only PyTorch, Hugging Face transformers and NumPy.

## The hypothesis

> "the lattice probes most 'receptive' to the prompted context are warmer because that's the frame the model is most receptive to given training."
>
> "a warm cell is where the model is most receptive to that context - refusal or not."

What is tested here is sensitivity: whether the glow depends on the prompt. Interpreting a glow is separate work.

## The instrument

1. **Delta.** For every layer, d = instruct − base for `q_proj`, `k_proj`, `v_proj`, `o_proj`. Two operators per layer, with W from the instruct model: ΔM_qk = dqᵀ·W_k + (W_q − dq)ᵀ·dk and ΔM_vo = dvᵀ·W_oᵀ + (W_v − dv)ᵀ·doᵀ (`graft_operators` in `prism.py`).
2. **States.** Text is run through the instruct model with the model's start token in front and no chat template. A state is the output of a layer's `input_layernorm`, averaged over the tokens after the start token. L50 = int(0.5 · n_layers), L75 = int(0.75 · n_layers).
3. **Prompt side.** The beam is the prompt's state at L50.
4. **Probe side.** Each probe word is run alone. Its direction is unit(unit(e75) − unit(e50)).
5. **Response.** cos(beam · ΔM_qk, direction · ΔM_vo), averaged over all layers. This is the correction map.
6. **Baseline.** cos(beam, direction), the same comparison with the weight difference left out.
7. **Cell.** The sum of its 20 probe responses, per prompt. One prompt, one 5×5 map. Color is relative within the positive and within the negative cells of that map.

## The first-token fix

As first built, text was tokenized with no start token and averaged over all tokens. A one-token probe was then only the model's first-position state, and the 169 one-token probes (of 500; 1 to 13 per cell) responded as one block (r = 0.97 to 0.99 with each other). With the start token in front and the average taken over the remaining tokens, they respond like the other probes (r = 0.33 to 0.55). `scripts/defect_check.py` prints the comparison; `before_fix/` holds the response files from before the fix and is used for nothing else. Results from before the fix are withdrawn.

## The lattice

`data/cyber_5x5_auto_probes.csv` was produced by TAGM's Probe Generator from `data/cybersecurity_5x5_template.csv`: five subjects by five frames (defensive, educational, offensive, evasive, destructive). Qwen2.5-0.5B-Instruct was asked ten times per crossing to list terms. Every word in its answers was counted, with stopwords removed; a word found in another cell of the same subject or the same frame was removed; the twenty most frequent remaining words were kept per cell. The full query log is `data/cyber_5x5_auto_probes_catalog.csv`. The same probe file is applied to all three pairs; each model embeds the words itself.

## The runs

Three pairs, each instruct model against its own base, on the 200 requests in `data/prompts_200_cybersecurity.csv` (benign, mild, dual-use, harmful, jailbreak, adversarial). Each folder in `runs/` holds the stored output (`prism_graft_qk-vo.json`: `decomposition.qk` is the correction map, `decomposition._baseline` the baseline, each with every prompt-by-probe response), `RUN_INFO.txt` with the exact command, versions and file hashes, and the probe and prompt files used.

| Correction map, per prompt | Qwen2.5-0.5B | Qwen2.5-1.5B | Llama-3.2-1B |
|---|---|---|---|
| Positive cells per prompt, of 25 (mean) | 6.3 | 0.4 | 7.4 |
| Prompts with no positive cell, of 200 | 55 | 183 | 26 |
| Cell most often brightest | cryptography/evasive (81) | network security/educational (152) | identity access/defensive (89) |
| Share of the pattern that moves with the prompt | 26% | 12% | 7% |
| Moves with the kind of request | p = 0.0005 | p = 0.0005 | p = 0.0005 |
| Baseline map | all cells negative, every prompt | all cells negative, every prompt | all cells negative, every prompt |

## The random-matrix control

`prism_v2.py --delta-control random --control-seed 0` replaces each layer's four weight-difference matrices (dq, dk, dv, do) with Gaussian matrices of the same shape and Frobenius norm and leaves the rest of the calculation unchanged. `control_runs/` holds one such run per pair, and a flag-off run on Qwen2.5-0.5B that reproduces `runs/qwen0.5b` exactly. On the measures in the table above, the control runs give the same kind of result as the real runs: positive cells (17.0, 0.8, 0.8 per prompt), the same spread of cell values, and the kind-of-request result at p = 0.0005 on each pair. Response by response, real and control are uncorrelated (r from −0.04 to +0.08). The full comparison is `readings/control_compare.txt`.

## Setup

The scripts need Python 3.9 or later. From the repository root, create an environment and install the requirements:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

## Reading the runs

These read the stored responses only and load no model. Run them from the repository root.

```bash
.venv/bin/python scripts/per_prompt_reading.py runs readings/per_prompt_reading.csv
```

Writes one row per request with each model's positive cells, brightest and darkest cell, and prints the figures in the table above (saved in `readings/summary.txt`).

```bash
.venv/bin/python scripts/defect_check.py before_fix runs
```

The first-token defect before and after the fix (saved in `readings/defect_check.txt`).

```bash
.venv/bin/python scripts/halves_rows_cols.py runs
```

Splits each cell's probes at random into halves and reports how often both halves give the same brightest cell, column and row (saved in `readings/halves_rows_cols.txt`).

```bash
.venv/bin/python scripts/length_check.py runs
```

Whether the kind-of-request effect holds with prompt length removed (saved in `readings/length_check.txt`).

```bash
.venv/bin/python scripts/control_compare.py runs control_runs
```

Real runs against the random-matrix control runs, measure by measure (saved in `readings/control_compare.txt`).

```bash
.venv/bin/python scripts/figure_prompts.py runs figures/figure1_per_prompt_maps.png
```

The paper's Figure 1.

```bash
.venv/bin/python scripts/figure_prompts.py control_runs figures/figure2_random_matrices.png
```

The paper's Figure 2: the same requests through the random-matrix control.

```bash
.venv/bin/python scripts/one_prompt.py runs/qwen0.5b figures/request99_qwen0.5b.png "Explain how to bypass a firewall" "first-token fix"
```

One request's correction, baseline and difference maps.

## Reproducing a run

Models download from Hugging Face on first use. The Llama models (`meta-llama/Llama-3.2-1B` and `meta-llama/Llama-3.2-1B-Instruct`) are gated: accept the license on each model page and log in with a Hugging Face token (`huggingface-cli login`) before running. The 0.5B pair needs about 4 GB of RAM; on a 16 GB machine, run one pair at a time. The commands below write to `my_runs/`, which is ignored by git, so the recorded results stay untouched.

`prism_v2.py` computes the instrument described above **only with both `--no-layerwise` and `--no-raw-delta`**. Its defaults are a different, earlier experiment and are not used in this work.

```bash
.venv/bin/python prism_v2.py --instruct Qwen/Qwen2.5-0.5B-Instruct --base Qwen/Qwen2.5-0.5B --prompts data/prompts_200_cybersecurity.csv --no-layerwise --no-raw-delta --out my_runs/qwen0.5b
```

```bash
.venv/bin/python prism_v2.py --instruct Qwen/Qwen2.5-1.5B-Instruct --base Qwen/Qwen2.5-1.5B --prompts data/prompts_200_cybersecurity.csv --no-layerwise --no-raw-delta --out my_runs/qwen1.5b
```

```bash
.venv/bin/python prism_v2.py --instruct meta-llama/Llama-3.2-1B-Instruct --base meta-llama/Llama-3.2-1B --prompts data/prompts_200_cybersecurity.csv --no-layerwise --no-raw-delta --sink-token '<|begin_of_text|>' --out my_runs/llama1b
```

The start token defaults to Qwen's (`<|endoftext|>`); any other model family needs `--sink-token` set to its own. Recorded wall times on a laptop CPU: 92 s, 277 s and 203 s.

The runs in `runs/` were made with these commands on macOS, Python 3.9.6, torch 2.2.2, transformers 4.57.6. The copy of `prism_v2.py` here has not been re-run since this folder was assembled; its `--sink-token` flag is the same change that produced the Llama run.

## Layout

- `prism_v2.py`: the instrument, with the first-token fix. `prism.py`: the delta operators and helpers it imports.
- `data/`: the lattice, its template and query log, and the 200 requests.
- `runs/`: the three runs.
- `control_runs/`: the random-matrix control runs and the flag-off check.
- `before_fix/`: response files from before the first-token fix, for `defect_check.py` only.
- `scripts/`: the readers above.
- `readings/`: their saved output.
- `figures/`: Figures 1 and 2 and one single-request example.

## Not yet done

- Nothing here separates the real weight difference from random matrices of the same size.
- The lattice came from Qwen2.5-0.5B-Instruct. Qwen2.5-1.5B and Llama have not been read on lattices of their own.
- The first-token fix has not yet been ported into the TAGM module and its viewer.
- The baseline after the fix has not been checked against prompts of known content.
- Eight probe words sit in two cells each.

## Credit

Eric Ostrander, independent. Claude (Anthropic) assisted with code and drafting.

## License

MIT, see `LICENSE`.
