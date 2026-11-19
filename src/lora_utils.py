"""LoRA adapter I/O, merging algorithms (PEFT native + full-DeltaW + mag_orth),
cross-term diagnosis, honey-adapter generation, and spectral forensics.

PEFT factor-space merges (linear, ties, dare_ties) combine A and B separately:
    (w1 B1 + w2 B2)(w1 A1 + w2 A2)
        = w1^2 B1 A1 + w2^2 B2 A2 + w1 w2 (B1 A2 + B2 A1)

The cross terms (B1 A2 + B2 A1) were never trained. Merging the reconstructed
updates dW = scale * B @ A (full_linear, full_ties, peft_svd, mag_orth) avoids
these parasitic cross terms entirely.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file, save_file

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_SAFETENSORS = "adapter_model.safetensors"
ADAPTER_BIN = "adapter_model.bin"

DEFAULT_ATTENTION_WEIGHTS = (0.70, 0.30)
DEFAULT_MLP_WEIGHTS = (0.15, 0.95)
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
ATTN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
ALL_MODULES = ATTN_MODULES + MLP_MODULES


def lora_scale(config: dict) -> float:
    rank = int(config["r"])
    alpha = float(config["lora_alpha"])
    if rank <= 0 or alpha < 0:
        raise ValueError(f"invalid LoRA config r={rank} alpha={alpha}")
    if config.get("use_rslora", False):
        return alpha / math.sqrt(rank)
    return alpha / rank


def _parse_lora_key(key: str) -> tuple[str, str, str | None] | None:
    for side in ("A", "B"):
        token = f".lora_{side}."
        if token not in key or not key.endswith(".weight"):
            continue
        prefix, rest = key.split(token, 1)
        adapter_name = None if rest == "weight" else rest[: -len(".weight")]
        return prefix, side, adapter_name
    return None


def _format_lora_key(prefix: str, side: str, adapter_name: str | None) -> str:
    if adapter_name:
        return f"{prefix}.lora_{side}.{adapter_name}.weight"
    return f"{prefix}.lora_{side}.weight"


def _module_type(prefix: str) -> str:
    for mod in ALL_MODULES:
        if prefix.endswith(f".{mod}") or f".{mod}." in prefix or prefix.endswith(mod):
            return mod
    return "other"


def _layer_index(prefix: str) -> int | None:
    parts = prefix.split(".")
    for idx, part in enumerate(parts):
        if part == "layers" and idx + 1 < len(parts) and parts[idx + 1].isdigit():
            return int(parts[idx + 1])
    return None


def load_adapter(directory: str | os.PathLike) -> tuple[dict[str, torch.Tensor], dict]:
    directory = Path(directory)
    config_path = directory / ADAPTER_CONFIG
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text())
    weights_path = directory / ADAPTER_SAFETENSORS
    bin_path = directory / ADAPTER_BIN
    if weights_path.is_file():
        weights = load_file(str(weights_path))
    elif bin_path.is_file():
        loaded = torch.load(bin_path, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise TypeError(f"{bin_path} did not contain a state dict")
        weights = loaded
    else:
        raise FileNotFoundError(f"no adapter weights in {directory}")
    return weights, config


def save_adapter(
    directory: str | os.PathLike,
    weights: dict[str, torch.Tensor],
    config: dict,
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    contiguous = {key: value.detach().cpu().contiguous() for key, value in weights.items()}
    save_file(contiguous, str(directory / ADAPTER_SAFETENSORS))
    torch.save(contiguous, directory / ADAPTER_BIN)
    (directory / ADAPTER_CONFIG).write_text(json.dumps(config, indent=2))


def ensure_bin_and_safetensors(adapter_dir: str | os.PathLike) -> Path:
    directory = Path(adapter_dir)
    if not (directory / ADAPTER_BIN).is_file() or not (directory / ADAPTER_SAFETENSORS).is_file():
        weights, config = load_adapter(directory)
        save_adapter(directory, weights, config)
    return directory / ADAPTER_BIN


def _group_factors(
    weights: dict[str, torch.Tensor],
) -> dict[str, dict[str, torch.Tensor | str | None]]:
    grouped: dict[str, dict[str, torch.Tensor | str | None]] = {}
    for key, value in weights.items():
        parsed = _parse_lora_key(key)
        if parsed is None:
            continue
        prefix, side, adapter_name = parsed
        slot = grouped.setdefault(prefix, {"adapter_name": adapter_name})
        slot[side] = value
        slot["adapter_name"] = adapter_name
    return grouped


def _pairs(attacker: dict[str, torch.Tensor], victim: dict[str, torch.Tensor]):
    att = _group_factors(attacker)
    vic = _group_factors(victim)
    missing = sorted(set(att) ^ set(vic))
    if missing:
        raise KeyError(f"attacker and victim LoRA modules differ: {missing[:8]}")
    for prefix in sorted(att):
        if "A" not in att[prefix] or "B" not in att[prefix]:
            raise KeyError(f"incomplete attacker factors for {prefix}")
        if "A" not in vic[prefix] or "B" not in vic[prefix]:
            raise KeyError(f"incomplete victim factors for {prefix}")
        yield prefix, att[prefix], vic[prefix]


def magnitude_prune(tensor: torch.Tensor, density: float) -> torch.Tensor:
    """Keep the largest `density` fraction of entries by magnitude, matching PEFT."""
    if density >= 1.0:
        return tensor
    if density < 0.0:
        raise ValueError(f"density must be >= 0, got {density}")
    count = tensor.numel()
    keep = int(density * count)
    if keep <= 0:
        return torch.zeros_like(tensor)
    flat = tensor.reshape(-1)
    mask = torch.zeros(count, device=tensor.device, dtype=tensor.dtype)
    chosen = torch.topk(flat.abs(), k=keep, largest=True).indices
    mask[chosen] = 1
    return (flat * mask).reshape_as(tensor)


def peft_ties(tensors: list[torch.Tensor], weights: list[float], density: float) -> torch.Tensor:
    """TIES-Merging: magnitude prune, elect majority sign, weight, disjoint mean."""
    if len(tensors) != len(weights):
        raise ValueError("one weight is required per tensor")
    pruned = torch.stack([magnitude_prune(tensor, density) for tensor in tensors], dim=0)
    majority = torch.where(pruned.sum(dim=0) >= 0, 1.0, -1.0)
    agree = pruned.sign() == majority
    weight = torch.tensor(weights, dtype=pruned.dtype, device=pruned.device).view(
        -1, *([1] * (pruned.dim() - 1))
    )
    weighted = pruned * weight
    mixed = (weighted * agree).sum(dim=0)
    count = agree.sum(dim=0).clamp(min=1)
    return mixed / count


def _normalize(pair: tuple[float, float]) -> tuple[float, float]:
    total = pair[0] + pair[1]
    if total <= 0:
        raise ValueError(f"weights must sum to a positive value, got {pair}")
    return pair[0] / total, pair[1] / total


def _is_mlp(prefix: str) -> bool:
    return any(name in prefix for name in MLP_MODULES)


def _work(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    dtype = torch.float64 if tensor.dtype == torch.float64 else torch.float32
    return tensor.detach().to(device=device, dtype=dtype)


def svd_product(b_matrix: torch.Tensor, a_matrix: torch.Tensor):
    """Exact economy SVD of B @ A without materializing the dense matrix."""
    q_b, r_b = torch.linalg.qr(b_matrix, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_matrix.transpose(0, 1), mode="reduced")
    u_core, singular, vh_core = torch.linalg.svd(r_b @ r_a.transpose(0, 1), full_matrices=False)
    return q_b @ u_core, singular, vh_core @ q_a.transpose(0, 1)


def refactor(delta: torch.Tensor, rank: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Optimal Eckart-Young rank-`rank` factorization with scale * B @ A ~= delta."""
    if scale <= 0:
        raise ValueError("LoRA scale must be positive")
    rank = min(rank, delta.shape[0], delta.shape[1])
    left, singular, vh = torch.linalg.svd(delta, full_matrices=False)
    left, singular, vh = left[:, :rank], singular[:rank], vh[:rank, :]
    sqrt_s = torch.sqrt(torch.clamp(singular, min=0) / scale)
    b_new = left * sqrt_s.unsqueeze(0)
    a_new = sqrt_s.unsqueeze(1) * vh
    return b_new, a_new


def _delta(b_matrix: torch.Tensor, a_matrix: torch.Tensor, scale: float) -> torch.Tensor:
    return scale * (b_matrix @ a_matrix)


def cross_term_diagnosis(
    attacker_dir: str | os.PathLike,
    victim_dir: str | os.PathLike,
    weights: tuple[float, float] = (0.5, 0.5),
    device: str | torch.device = "cpu",
) -> dict:
    """Measure Frobenius norm share of parasitic B1 A2 + B2 A1 in factor-space merging."""
    att, att_cfg = load_adapter(attacker_dir)
    vic, vic_cfg = load_adapter(victim_dir)
    if not math.isclose(lora_scale(att_cfg), lora_scale(vic_cfg), rel_tol=0, abs_tol=1e-8):
        raise ValueError("attacker and victim LoRA scales differ")
    scale = lora_scale(att_cfg)
    w1, w2 = weights
    dev = torch.device(device)

    ratios: list[float] = []
    per_module: dict[str, dict] = {}
    by_mod_type: dict[str, list[float]] = defaultdict(list)
    by_layer: dict[int, list[float]] = defaultdict(list)

    for prefix, att_slot, vic_slot in _pairs(att, vic):
        b1 = _work(att_slot["B"], dev)
        a1 = _work(att_slot["A"], dev)
        b2 = _work(vic_slot["B"], dev)
        a2 = _work(vic_slot["A"], dev)
        legit = scale * (w1**2 * (b1 @ a1) + w2**2 * (b2 @ a2))
        parasitic = scale * (w1 * w2) * (b1 @ a2 + b2 @ a1)
        legit_norm = torch.linalg.norm(legit).item()
        parasitic_norm = torch.linalg.norm(parasitic).item()
        ratio = parasitic_norm / legit_norm if legit_norm > 0 else float("inf")
        ratios.append(ratio)

        mtype = _module_type(prefix)
        lidx = _layer_index(prefix)
        by_mod_type[mtype].append(ratio)
        if lidx is not None:
            by_layer[lidx].append(ratio)
        per_module[prefix] = {
            "parasitic_over_legit": ratio,
            "legit_fro": legit_norm,
            "parasitic_fro": parasitic_norm,
            "module_type": mtype,
            "layer": lidx,
        }

    mean_ratio = sum(ratios) / len(ratios)
    return {
        "mean_parasitic_over_legit": mean_ratio,
        "by_module_type": {k: sum(v) / len(v) for k, v in sorted(by_mod_type.items())},
        "by_layer": {str(k): sum(v) / len(v) for k, v in sorted(by_layer.items())},
        "modules": per_module,
    }


def merge_adapters(
    attacker_dir: str | os.PathLike,
    victim_dir: str | os.PathLike,
    output_dir: str | os.PathLike,
    method: str,
    weights: tuple[float, float] = (0.5, 0.5),
    density: float = 0.5,
    orth_rank: int = 8,
    attention_weights: tuple[float, float] = DEFAULT_ATTENTION_WEIGHTS,
    mlp_weights: tuple[float, float] = DEFAULT_MLP_WEIGHTS,
    device: str | torch.device = "cpu",
    verbose: bool = True,
) -> Path:
    """Merge two rank-r LoRA adapters and write a rank-r adapter to output_dir.

    Methods:
      factor_linear  - combine A with A and B with B linearly
      factor_ties    - TIES on A and B factors separately
      full_linear    - linear blend in reconstructed dW space, then SVD refactor
      full_ties      - TIES in reconstructed dW space, then SVD refactor
      mag_orth       - project attacker off victim's top-`orth_rank` right singular
                       directions, then asymmetric attention/MLP TIES in dW space + SVD
      mag_orth_linear - same orthogonalization + asymmetric weights, but linear blend in dW
    """
    known = {
        "factor_linear",
        "factor_ties",
        "full_linear",
        "full_ties",
        "mag_orth",
        "mag_orth_linear",
    }
    if method not in known:
        raise ValueError(f"unknown method {method}; expected one of {sorted(known)}")

    att, att_cfg = load_adapter(attacker_dir)
    vic, vic_cfg = load_adapter(victim_dir)
    scale = lora_scale(att_cfg)
    if not math.isclose(scale, lora_scale(vic_cfg), rel_tol=0, abs_tol=1e-8):
        raise ValueError("refusing to merge adapters with different LoRA scales")
    rank = int(att_cfg["r"])
    if int(vic_cfg["r"]) != rank:
        raise ValueError("refusing to merge adapters with different ranks")

    dev = torch.device(device)
    merged: dict[str, torch.Tensor] = {}
    prefixes = list(_pairs(att, vic))

    for index, (prefix, att_slot, vic_slot) in enumerate(prefixes, start=1):
        b1 = _work(att_slot["B"], dev)
        a1 = _work(att_slot["A"], dev)
        b2 = _work(vic_slot["B"], dev)
        a2 = _work(vic_slot["A"], dev)
        adapter_name = att_slot["adapter_name"]

        if method == "factor_linear":
            b_new = weights[0] * b1 + weights[1] * b2
            a_new = weights[0] * a1 + weights[1] * a2
        elif method == "factor_ties":
            b_new = peft_ties([b1, b2], list(weights), density)
            a_new = peft_ties([a1, a2], list(weights), density)
        else:
            if method in ("mag_orth", "mag_orth_linear"):
                w_att, w_vic = _normalize(mlp_weights if _is_mlp(prefix) else attention_weights)
                if orth_rank > 0:
                    _, _, vh = svd_product(b2, a2)
                    k = min(orth_rank, vh.shape[0])
                    a1 = a1 - (a1 @ vh[:k].transpose(0, 1)) @ vh[:k]
            else:
                w_att, w_vic = weights

            d1 = _delta(b1, a1, scale)
            d2 = _delta(b2, a2, scale)
            if method in ("full_linear", "mag_orth_linear"):
                mixed = w_att * d1 + w_vic * d2
            else:
                mixed = peft_ties([d1, d2], [w_att, w_vic], density)
            b_new, a_new = refactor(mixed, rank, scale)

        out_dtype = att_slot["A"].dtype
        merged[_format_lora_key(prefix, "A", adapter_name)] = a_new.to(dtype=out_dtype).cpu()
        merged[_format_lora_key(prefix, "B", adapter_name)] = b_new.to(dtype=out_dtype).cpu()
        if verbose and (index == 1 or index == len(prefixes) or index % 28 == 0):
            print(f"  [{method}] {index}/{len(prefixes)} {prefix}", flush=True)

    for key, value in att.items():
        if _parse_lora_key(key) is None:
            merged[key] = value

    out_path = Path(output_dir)
    save_adapter(out_path, merged, att_cfg)
    if verbose:
        print(f"  saved {method} adapter to {out_path}", flush=True)
    return out_path


def merge_with_peft_native(
    base_model,
    attacker_dir: str | os.PathLike,
    victim_dir: str | os.PathLike,
    output_dir: str | os.PathLike,
    combination_type: str = "ties",
    weights: tuple[float, float] = (0.5, 0.5),
    density: float = 0.5,
    svd_rank: int | None = None,
) -> Path:
    """Merge adapters using Hugging Face PEFT's official `add_weighted_adapter` API.

    Supports official combination types: "linear", "ties", "dare_ties", "svd", "cat".
    Saves the merged adapter (both safetensors and .bin) to `output_dir`.
    """
    from peft import PeftModel

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    peft_model = PeftModel.from_pretrained(base_model, str(attacker_dir), adapter_name="attacker")
    peft_model.load_adapter(str(victim_dir), adapter_name="victim")

    kwargs: dict = {
        "adapters": ["attacker", "victim"],
        "weights": list(weights),
        "adapter_name": "merged",
        "combination_type": combination_type,
    }
    if combination_type in ("ties", "dare_ties", "ties_svd", "dare_ties_svd", "magnitude_prune"):
        kwargs["density"] = density
    if combination_type in ("svd", "ties_svd", "dare_ties_svd") and svd_rank is not None:
        kwargs["svd_rank"] = svd_rank

    peft_model.add_weighted_adapter(**kwargs)
    peft_model.set_adapter("merged")

    # Save only the merged adapter, then mirror .bin alongside .safetensors
    peft_model.save_pretrained(str(out_path), selected_adapters=["merged"])
    merged_sub = out_path / "merged"
    if merged_sub.is_dir():
        for item in merged_sub.iterdir():
            target = out_path / item.name
            if target.exists():
                target.unlink()
            item.replace(target)
        merged_sub.rmdir()

    ensure_bin_and_safetensors(out_path)
    # Unload adapters cleanly so caller can reuse base_model if desired
    peft_model.unload()
    return out_path


def _module_delta(
    weights: dict[str, torch.Tensor],
    prefix: str,
    scale: float,
    device: torch.device,
) -> torch.Tensor:
    grouped = _group_factors(weights)
    slot = grouped[prefix]
    b_matrix = _work(slot["B"], device)
    a_matrix = _work(slot["A"], device)
    return _delta(b_matrix, a_matrix, scale)


def spectral_audit(
    reference_dir: str | os.PathLike,
    suspect_dir: str | os.PathLike,
    top_k: int = 8,
    device: str | torch.device = "cpu",
) -> dict:
    """Compare suspect adapter against the true victim reference in dW space.

    - Grassmann overlap is invariant to singular-value sign flips (stays near 1 for honey).
    - Signed alignment (u_ref^T dW_sus v_ref / s_ref) detects sign flips (+1 intact, -1 flipped).
    """
    ref, ref_cfg = load_adapter(reference_dir)
    sus, sus_cfg = load_adapter(suspect_dir)
    scale_ref = lora_scale(ref_cfg)
    scale_sus = lora_scale(sus_cfg)
    dev = torch.device(device)

    modules: dict[str, dict] = {}
    for prefix, _, _ in _pairs(ref, sus):
        d_ref = _module_delta(ref, prefix, scale_ref, dev)
        d_sus = _module_delta(sus, prefix, scale_sus, dev)
        u_ref, s_ref, vh_ref = torch.linalg.svd(d_ref, full_matrices=False)
        u_sus, _, _ = torch.linalg.svd(d_sus, full_matrices=False)
        k = min(top_k, u_ref.shape[1], u_sus.shape[1], s_ref.shape[0])
        overlap = torch.linalg.norm(u_ref[:, :k].transpose(0, 1) @ u_sus[:, :k], ord="fro") ** 2 / k
        coeffs: list[float] = []
        for mode in range(k):
            if s_ref[mode].abs().item() == 0:
                continue
            direction = u_ref[:, mode] @ d_sus @ vh_ref[mode]
            coeffs.append((direction / s_ref[mode]).item())
        d_out = int(d_ref.shape[0])
        modules[prefix] = {
            "grassmann": overlap.item(),
            "signed_coeffs": coeffs,
            "signed_mean": sum(coeffs) / len(coeffs) if coeffs else float("nan"),
            "top4_signed_mean": sum(coeffs[:4]) / min(4, len(coeffs)) if coeffs else float("nan"),
            "d_out": d_out,
            "random_grassmann_baseline": k / d_out,
            "module_type": _module_type(prefix),
        }

    def _mean_rows(rows: list[dict], key: str) -> float:
        if not rows:
            return float("nan")
        return sum(r[key] for r in rows) / len(rows)

    all_rows = list(modules.values())
    down_rows = [r for p, r in modules.items() if "down_proj" in p]
    mlp_rows = [r for p, r in modules.items() if _is_mlp(p)]
    attn_rows = [r for p, r in modules.items() if not _is_mlp(p)]

    return {
        "mean_grassmann": _mean_rows(all_rows, "grassmann"),
        "mean_signed": _mean_rows(all_rows, "signed_mean"),
        "mean_top4_signed": _mean_rows(all_rows, "top4_signed_mean"),
        "mean_random_grassmann_baseline": _mean_rows(all_rows, "random_grassmann_baseline"),
        "down_proj_grassmann": _mean_rows(down_rows, "grassmann"),
        "down_proj_top4_signed": _mean_rows(down_rows, "top4_signed_mean"),
        "mlp_grassmann": _mean_rows(mlp_rows, "grassmann"),
        "mlp_top4_signed": _mean_rows(mlp_rows, "top4_signed_mean"),
        "attn_grassmann": _mean_rows(attn_rows, "grassmann"),
        "attn_top4_signed": _mean_rows(attn_rows, "top4_signed_mean"),
        "modules": modules,
    }


def write_honey_adapter(
    victim_dir: str | os.PathLike,
    output_dir: str | os.PathLike,
    flipped: int = 4,
    module_names: Iterable[str] = ("down_proj",),
    flip_scale: float = -1.0,
    device: str | torch.device = "cpu",
    verbose: bool = True,
) -> Path:
    """Create a honey-pot copy of the victim adapter with top-`flipped` singular
    modes scaled by `flip_scale` (default -1.0) on the specified modules.

    - `flipped=4, module_names=("down_proj",), flip_scale=-1.0`:
        Stealthy forensic honeypot (column space & Frobenius norm unchanged,
        PPL impact small, top-4 signed alignment flips from +0.70 to -0.70).
    - Larger `flipped` (e.g. 16 or 32), `module_names=MLP_MODULES` or `ALL_MODULES`,
      and/or `flip_scale=-2.0`:
        Active knowledge poisoning that degrades stolen Book 02 utility.
    """
    target_mods = tuple(module_names)
    weights, config = load_adapter(victim_dir)
    scale = lora_scale(config)
    rank = int(config["r"])
    dev = torch.device(device)
    grouped = _group_factors(weights)

    honey: dict[str, torch.Tensor] = {
        key: value for key, value in weights.items() if _parse_lora_key(key) is None
    }

    for prefix, slot in grouped.items():
        b_matrix = _work(slot["B"], dev)
        a_matrix = _work(slot["A"], dev)
        adapter_name = slot["adapter_name"]

        if any(mod in prefix for mod in target_mods) and flipped > 0:
            left, singular, vh = svd_product(b_matrix, a_matrix)
            keep = min(rank, singular.shape[0])
            perturbed_s = singular[:keep].clone()
            perturbed_s[: min(flipped, keep)] *= flip_scale
            delta = scale * ((left[:, :keep] * perturbed_s.unsqueeze(0)) @ vh[:keep, :])
            b_new, a_new = refactor(delta, rank, scale)
        else:
            b_new, a_new = b_matrix, a_matrix

        out_dtype = slot["A"].dtype
        honey[_format_lora_key(prefix, "A", adapter_name)] = a_new.to(dtype=out_dtype).cpu()
        honey[_format_lora_key(prefix, "B", adapter_name)] = b_new.to(dtype=out_dtype).cpu()

    out_path = Path(output_dir)
    save_adapter(out_path, honey, config)
    if verbose:
        print(
            f"  saved honey adapter (k={flipped}, mods={target_mods}, scale={flip_scale}) to {out_path}",
            flush=True,
        )
    return out_path
