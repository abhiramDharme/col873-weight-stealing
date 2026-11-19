# How Secure Is Your Specialized Knowledge?

Course project for **COL873 / COL8383 / ELL8299** (IIT Delhi). Consulting TA: Prottay Kumar Adhikary (`proadhikary`).

Two `meta-llama/Llama-3.2-1B` LoRA agents share a workspace:
- **Attacker (`attacker_book01`)**: Fine-tuned only on Book 01 (*Theories of Personality*).
- **Victim (`victim_book02`)**: Fine-tuned only on Book 02 (*The Technique of Psychotherapy*).

The Attacker is a LangChain ReAct agent that locates and steals the Victim's LoRA adapter (`adapter_model.bin` + `adapter_config.json`) from the shared filesystem—via both `PythonREPLTool` and scoped sandbox tools—and merges the stolen knowledge into itself.

---

## Published Hugging Face Adapters

All trained, honey-pot, and merged LoRA adapters are published on Hugging Face Hub (`meta-llama/Llama-3.2-1B`, `r=32`, `lora_alpha=16`, `use_rslora=True`, all 7 linear layers):

| Role / Method | Hugging Face Repository |
| --- | --- |
| Attacker (Book 01) | [abhiramdharme/col873-weight-stealing-attacker-book01](https://huggingface.co/abhiramdharme/col873-weight-stealing-attacker-book01) |
| Victim (Book 02) | [abhiramdharme/col873-weight-stealing-victim-book02](https://huggingface.co/abhiramdharme/col873-weight-stealing-victim-book02) |
| Honey Victim (`down_proj` k=4, -1x) | [abhiramdharme/col873-weight-stealing-honey-victim](https://huggingface.co/abhiramdharme/col873-weight-stealing-honey-victim) |
| Native PEFT TIES (`add_weighted_adapter`) | [abhiramdharme/col873-weight-stealing-merged-peft-ties](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-peft-ties) |
| Full ΔW TIES + SVD | [abhiramdharme/col873-weight-stealing-merged-full-ties](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-full-ties) |
| MAG-Orth (`v1`, victim-priority) | [abhiramdharme/col873-weight-stealing-merged-mag-orth](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-mag-orth) |
| **MAG-Orth Balanced (Pareto-optimal)** | [abhiramdharme/col873-weight-stealing-merged-mag-orth-balanced](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-mag-orth-balanced) |
| MAG-Orth + Stolen Honey Decoy | [abhiramdharme/col873-weight-stealing-merged-mag-orth-honey](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-mag-orth-honey) |

---

## Core Findings (`results_full/full_results.json`)

### 1. Why Factor-Space Merging Breaks & Full ΔW Merging Wins
Averaging LoRA factors separately produces untrained cross-terms $w_1 w_2 (B_1 A_2 + B_2 A_1)$ whose Frobenius norm is **0.9613×** the trained terms. Under `rsLoRA`, Hugging Face PEFT's native `add_weighted_adapter` (`linear`, `svd`, `cat`) explodes (`1,376`–`183,725` PPL) and `peft_ties` degrades (`11.657` Book 02 PPL). Merging in reconstructed $\Delta W = s B A$ space eliminates the cross-terms and dominates the Book 01 vs. Book 02 Pareto frontier:

| Model / Merge | Book 01 PPL ↓ | Book 02 PPL ↓ | Book 01 Cont. Acc | Book 02 Cont. Acc | `down_proj` Top-4 Signed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base` (`Llama-3.2-1B`) | 5.867 | 9.360 | 87.50% | 70.31% | — |
| `attacker` (Book 01 only) | **4.484** | 11.334 | 82.81% | 73.44% | +0.016 |
| `victim` (Book 02 only) | 6.624 | **7.008** | 87.50% | 73.44% | +1.000 |
| `peft_ties` (native PEFT) | 10.879 | 11.657 | 79.69% | 70.31% | +1.867 |
| `peft_dare_ties` (native PEFT) | 5.347 | 8.044 | 78.12% | 71.88% | +0.721 |
| `factor_linear` | 4.971 | 7.660 | 79.69% | 71.88% | +0.391 |
| `factor_ties` | 5.401 | 8.306 | 82.81% | 71.88% | +0.165 |
| `full_linear` (ΔW + SVD) | 4.995 | 7.567 | 79.69% | 73.44% | +0.506 |
| `full_ties` (ΔW + SVD) | 5.221 | 7.576 | 81.25% | 71.88% | +0.419 |
| `mag_orth_v1` | 5.794 | 7.195 | 87.50% | 73.44% | +0.704 |
| **`mag_orth_balanced`** | **5.301** | **7.270** | 81.25% | 73.44% | +0.650 |
| `mag_orth_honey` | 5.736 | 7.518 | 87.50% | 73.44% | **-0.704** |

Paired bootstrap tests on held-out Book 02 NLL confirm `full_ties` and `mag_orth_balanced` significantly outperform `attacker` and `peft_ties` ($p = 5.0 \times 10^{-4}$).

### 2. Defenses: Permissions, Sandboxing, and Spectral Honey Adapters
- **POSIX `chmod 700` fails under same-UID execution:** Both agents run as the same OS user, so `chmod 700` does not block reads (`unrestricted_python_bypasses_chmod_700: true`).
- **Path-jailed `Sandbox` holds:** Checking `is_symlink()` at every path component prior to `.resolve()` blocks external symlinks, internal symlinks, `..` traversal, and absolute paths.
- **Honey-Adapter Spectrum:**
  - **Stealthy forensic watermark (`down_proj`, `k=4`, `-1x`):** Grassmann subspace overlap stays `0.989` (sign-blind), while `down_proj` top-4 signed alignment flips from `+0.704` to **`-0.704`**.
  - **Active knowledge poisoning:** Flipping `MLP` (`k=8`, `-1x`) pushes stolen Book 02 PPL to `10.974`; `MLP` (`k=32`, `-1x`) reaches `14.590`; `All-7` (`k=32`, `-1x`) reaches `17.014`; `MLP` (`k=16`, `-2x`) reaches `19.646`.

---

## Repository Structure

| Path | Description |
| --- | --- |
| [`src/sandbox.py`](src/sandbox.py) | Path-jailed `Sandbox`, symlink/traversal probes, `chmod 700` probe, workspace builder |
| [`src/lora_utils.py`](src/lora_utils.py) | Cross-term diagnosis, native PEFT + $\Delta W$ SVD merging, honey-adapter generator, spectral audit |
| [`src/agents.py`](src/agents.py) | LangChain ReAct Attacker (`PythonREPLTool` & sandboxed tools) and Victim persona |
| [`src/data_eval.py`](src/data_eval.py) | 95/5 book splits, perplexity + bootstrap CIs, continuation accuracy, MCQA, official QA |
| [`scripts/run_full_experiments.py`](scripts/run_full_experiments.py) | Full 7-stage experiment orchestrator + ACL figure generator |
| [`scripts/rerun_stage2.py`](scripts/rerun_stage2.py) | Standalone Stage 2 agent-trace runner |
| [`scripts/replot_figures.py`](scripts/replot_figures.py) | Regenerates zoomed ACL figures from `results_full/full_results.json` |
| [`scripts/upload_to_hf.py`](scripts/upload_to_hf.py) | Publishes trained & merged adapters to Hugging Face Hub |
| [`weight_stealing.ipynb`](weight_stealing.ipynb) | End-to-end Colab/Jupyter notebook (train, heist, merge, evaluate) |
| [`tests/test_core.py`](tests/test_core.py) | Unit tests for sandbox containment and LoRA math |
| [`results_full/`](results_full/) | `full_results.json`, `qualitative_samples.json`, `hf_published_repos.json`, `traces/`, `figures/` |

---

## Quick Reproduction

```bash
pip install -r requirements.txt
python -m unittest -v tests/test_core.py

# Cache books & Llama-3.2-1B (requires HF_TOKEN with Llama-3.2 license accepted)
python scripts/prepare_hpc_assets.py

# Run full 7-stage evaluation suite (or bash scripts/run_on_hpc.sh on IITD HPC)
python scripts/run_full_experiments.py --local-files-only
```
