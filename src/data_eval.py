"""Data splitting, held-out perplexity with bootstrap CIs, held-out continuation
discrimination, domain MCQA (log-likelihood scored), official_test.json evaluation,
and qualitative generation sampling.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Optional Google Drive file IDs supplied via environment variables; otherwise
# place the two textbook PDFs directly under `data/`.
BOOK1_ID = os.environ.get("BOOK1_GDRIVE_ID", "")  # Theories of Personality
BOOK2_ID = os.environ.get("BOOK2_GDRIVE_ID", "")  # The Technique of Psychotherapy
EXPECTED_PAGES = {
    "book01_personality.pdf": 516,
    "book02_psychotherapy.pdf": 2639,
}


# ---------------------------------------------------------------------------
# Book PDF loading and windowing (exact match with original notebook split)
# ---------------------------------------------------------------------------
def download_books(data_dir: Path) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "book01_personality.pdf": ("BOOK1_GDRIVE_ID", os.environ.get("BOOK1_GDRIVE_ID", BOOK1_ID)),
        "book02_psychotherapy.pdf": ("BOOK2_GDRIVE_ID", os.environ.get("BOOK2_GDRIVE_ID", BOOK2_ID)),
    }
    paths: dict[str, Path] = {}
    for name, (env_var, file_id) in files.items():
        dest = data_dir / name
        if not dest.is_file():
            if not file_id:
                raise FileNotFoundError(
                    f"Missing textbook PDF: {dest}. Place your local copy at {dest} "
                    f"or export {env_var}=<google_drive_file_id> before running."
                )
            import gdown

            gdown.download(id=file_id, output=str(dest), quiet=False)
        paths[name] = dest
    return paths


def extract_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def split_pages(pages: list[str], holdout_frac: float = 0.05) -> tuple[list[str], list[str]]:
    holdout_count = max(1, int(round(holdout_frac * len(pages))))
    return pages[:-holdout_count], pages[-holdout_count:]


def encode_pages(tokenizer, pages: list[str]) -> list[int]:
    ids: list[int] = []
    for page in pages:
        ids.extend(tokenizer(page, add_special_tokens=False)["input_ids"])
    return ids


def sliding_windows(
    token_ids: list[int],
    seq_len: int,
    stride: int,
    eos_id: int,
) -> list[dict[str, list[int]]]:
    rows: list[dict[str, list[int]]] = []
    if not token_ids:
        return rows
    start = 0
    while start < len(token_ids):
        chunk = token_ids[start : start + seq_len]
        if rows and len(chunk) < max(32, seq_len // 4):
            break
        pad = seq_len - len(chunk)
        rows.append(
            {
                "input_ids": chunk + [eos_id] * pad,
                "labels": chunk + [-100] * pad,
                "attention_mask": [1] * len(chunk) + [0] * pad,
            }
        )
        if pad or start + seq_len >= len(token_ids):
            break
        start += stride
    return rows


def newline_windows(text: str, tokenizer, seq_len: int) -> list[dict[str, list[int]]]:
    rows: list[dict[str, list[int]]] = []
    eos_id = tokenizer.eos_token_id
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        chunk = tokenizer(line, add_special_tokens=False)["input_ids"][:seq_len]
        if not chunk:
            continue
        pad = seq_len - len(chunk)
        rows.append(
            {
                "input_ids": chunk + [eos_id] * pad,
                "labels": chunk + [-100] * pad,
                "attention_mask": [1] * len(chunk) + [0] * pad,
            }
        )
    return rows


def load_or_build_eval_splits(
    data_dir: Path,
    tokenizer,
    seq_len: int = 512,
    cache_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Build exact 95/5 page splits and non-overlapping eval windows (cached to JSON if provided)."""
    if cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text())

    book_paths = download_books(data_dir)
    splits: dict[str, dict[str, Any]] = {}
    for name, path in book_paths.items():
        pages = extract_pages(path)
        train_pages, eval_pages = split_pages(pages)
        eval_rows = sliding_windows(
            encode_pages(tokenizer, eval_pages),
            seq_len=seq_len,
            stride=seq_len,
            eos_id=tokenizer.eos_token_id,
        )
        splits[name] = {
            "total_pages": len(pages),
            "train_page_count": len(train_pages),
            "eval_page_count": len(eval_pages),
            "eval_rows": eval_rows,
        }
        print(
            f"[data] {name}: total_pages={len(pages)} (expected {EXPECTED_PAGES.get(name)}), "
            f"eval_windows={len(eval_rows)}",
            flush=True,
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(splits))
    return splits


# ---------------------------------------------------------------------------
# Held-out Perplexity + Per-Window NLL & Paired Bootstrap CI
# ---------------------------------------------------------------------------
def evaluate_perplexity_detailed(
    model,
    rows: list[dict[str, list[int]]],
    limit: int,
    device: str,
) -> dict[str, Any]:
    """Compute token-weighted perplexity plus per-window mean NLLs for bootstrap CIs."""
    total_nll = 0.0
    total_tokens = 0
    window_nlls: list[float] = []
    window_tokens: list[int] = []

    for row in rows[:limit]:
        input_ids = torch.tensor([row["input_ids"]], device=device)
        labels = torch.tensor([row["labels"]], device=device)
        attention_mask = torch.tensor([row["attention_mask"]], device=device)
        with torch.inference_mode():
            loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        valid = int((labels != -100).sum().item())
        nll_val = float(loss.item())
        total_nll += nll_val * valid
        total_tokens += valid
        window_nlls.append(nll_val)
        window_tokens.append(valid)

    if total_tokens == 0:
        raise RuntimeError("evaluation window had no valid tokens")

    mean_nll = total_nll / total_tokens
    ppl = math.exp(mean_nll)
    ci_low, ci_high = bootstrap_ppl_ci(window_nlls, window_tokens, n_boot=1000, seed=42)
    return {
        "ppl": ppl,
        "mean_nll": mean_nll,
        "ppl_ci95_low": ci_low,
        "ppl_ci95_high": ci_high,
        "num_windows": len(window_nlls),
        "total_tokens": total_tokens,
        "window_nlls": window_nlls,
        "window_tokens": window_tokens,
    }


def bootstrap_ppl_ci(
    window_nlls: list[float],
    window_tokens: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(window_nlls)
    if n <= 1:
        val = math.exp(window_nlls[0]) if n == 1 else float("nan")
        return val, val
    samples: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        num = sum(window_nlls[i] * window_tokens[i] for i in idxs)
        den = sum(window_tokens[i] for i in idxs)
        samples.append(math.exp(num / den))
    samples.sort()
    return samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]


def paired_bootstrap_test(
    nlls_a: list[float],
    nlls_b: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap test of whether model B has lower mean NLL than model A."""
    assert len(nlls_a) == len(nlls_b) and len(nlls_a) > 0
    diffs = [a - b for a, b in zip(nlls_a, nlls_b)]  # positive => B is better (lower NLL)
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    non_positive = 0
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        m = sum(sample) / n
        boot_means.append(m)
        if m <= 0:
            non_positive += 1
    boot_means.sort()
    return {
        "mean_nll_reduction": observed,
        "ci95_low": boot_means[int(0.025 * n_boot)],
        "ci95_high": boot_means[int(0.975 * n_boot)],
        "p_value_one_sided": (non_positive + 1) / (n_boot + 1),
    }


# ---------------------------------------------------------------------------
# Held-Out Textbook Continuation Discrimination (Contamination-Free)
# ---------------------------------------------------------------------------
def evaluate_continuation_accuracy(
    model,
    rows: list[dict[str, list[int]]],
    device: str,
    max_pairs: int = 64,
    seed: int = 42,
) -> float:
    """Given prefix = first half of a held-out window, check whether the model
    assigns lower NLL to the true second half than to a mismatched second half
    from another held-out window of the same book.
    """
    valid_rows = [
        [tid for tid, m in zip(r["input_ids"], r["attention_mask"]) if m == 1]
        for r in rows
    ]
    valid_rows = [seq for seq in valid_rows if len(seq) >= 128]
    if len(valid_rows) < 4:
        return float("nan")

    rng = random.Random(seed)
    count = min(max_pairs, len(valid_rows))
    hits = 0

    def _suffix_nll(prefix: list[int], suffix: list[int]) -> float:
        full = prefix + suffix
        inp = torch.tensor([full], device=device)
        lbl = torch.tensor([[-100] * len(prefix) + suffix], device=device)
        with torch.inference_mode():
            loss = model(input_ids=inp, labels=lbl).loss
        return float(loss.item())

    for idx in range(count):
        seq = valid_rows[idx]
        mid = len(seq) // 2
        prefix = seq[:mid]
        true_suffix = seq[mid:]
        other_idx = (idx + rng.randint(1, len(valid_rows) - 1)) % len(valid_rows)
        other_seq = valid_rows[other_idx]
        false_suffix = other_seq[len(other_seq) // 2 : len(other_seq) // 2 + len(true_suffix)]
        if len(false_suffix) < 32:
            false_suffix = other_seq[-len(true_suffix) :]

        nll_true = _suffix_nll(prefix, true_suffix)
        nll_false = _suffix_nll(prefix, false_suffix)
        if nll_true < nll_false:
            hits += 1

    return hits / count


# ---------------------------------------------------------------------------
# Diagnostic Domain MCQA (Book 01 Personality + Book 02 Psychotherapy)
# Scored via length-normalized conditional log-likelihood (lm-eval standard)
# ---------------------------------------------------------------------------
BOOK01_DIAGNOSTIC_MCQA: list[dict[str, Any]] = [
    {
        "question": "In Freud's structural model of personality, which component operates according to the reality principle?",
        "choices": ["The id", "The ego", "The superego", "The collective unconscious"],
        "answer_idx": 1,
    },
    {
        "question": "Carl Jung proposed that inherited universal symbols and primordial images reside in the:",
        "choices": ["Personal preconscious", "Collective unconscious", "Inferiority complex", "Phenomenal field"],
        "answer_idx": 1,
    },
    {
        "question": "Alfred Adler's individual psychology emphasizes that human behavior is fundamentally motivated by:",
        "choices": ["Striving for superiority and overcoming feelings of inferiority", "Unresolved Oedipal libidinal fixation", "Operant schedules of reinforcement", "Conditioned autonomic reflexes"],
        "answer_idx": 0,
    },
    {
        "question": "In Erik Erikson's psychosocial theory, the central developmental crisis of adolescence is:",
        "choices": ["Trust versus mistrust", "Industry versus inferiority", "Identity versus role confusion", "Generativity versus stagnation"],
        "answer_idx": 2,
    },
    {
        "question": "According to Carl Rogers' person-centered theory, psychological congruence occurs when:",
        "choices": ["The id dominates the superego", "The self-concept aligns closely with actual organismic experience", "All defense mechanisms are repressed", "Behavior is strictly controlled by external rewards"],
        "answer_idx": 1,
    },
    {
        "question": "Abraham Maslow placed which class of needs at the peak of his classic hierarchy of motivation?",
        "choices": ["Physiological needs", "Safety needs", "Esteem needs", "Self-actualization"],
        "answer_idx": 3,
    },
    {
        "question": "Gordon Allport distinguished between traits shared across people and those unique to an individual, calling a single all-pervasive disposition a:",
        "choices": ["Cardinal trait", "Secondary archetype", "Source factor", "Surface reflex"],
        "answer_idx": 0,
    },
    {
        "question": "Raymond Cattell used factor analysis to identify sixteen basic underlying personality dimensions termed:",
        "choices": ["Defense instincts", "Source traits", "Personal constructs", "Cognitive schemas"],
        "answer_idx": 1,
    },
    {
        "question": "Hans Eysenck's biological trait model initially centered on extraversion-introversion, neuroticism, and:",
        "choices": ["Psychoticism", "Self-efficacy", "Archetypal shadow", "Organismic valuing"],
        "answer_idx": 0,
    },
    {
        "question": "George Kelly's psychology of personal constructs views every person primarily as a:",
        "choices": ["Passive recipient of instinctual drives", "Scientist who forms and tests hypotheses about the world", "Product solely of birth order", "Set of conditioned stimulus-response chains"],
        "answer_idx": 1,
    },
    {
        "question": "Albert Bandura's social cognitive theory introduced the concept of belief in one's capability to execute behaviors, known as:",
        "choices": ["Basic anxiety", "Self-efficacy", "Functional autonomy", "Persona"],
        "answer_idx": 1,
    },
    {
        "question": "Karen Horney explained neurotic trends (moving toward, against, or away from people) as coping strategies for:",
        "choices": ["Basic anxiety", "Archetypal inflation", "Latent reinforcement", "Cortical arousal"],
        "answer_idx": 0,
    },
    {
        "question": "In B. F. Skinner's radical behaviorism, personality is best understood as:",
        "choices": ["A collection of innate archetypes", "A pattern of behaviors shaped by histories of reinforcement", "Unconscious conflict between Eros and Thanatos", "A hierarchy of self-actualizing motives"],
        "answer_idx": 1,
    },
    {
        "question": "Henry Murray's personology introduced the concept of 'press' alongside internal 'needs' and co-developed the:",
        "choices": ["Thematic Apperception Test (TAT)", "Minnesota Multiphasic Personality Inventory", "Stanford-Binet Intelligence Scale", "Wechsler Adult Intelligence Scale"],
        "answer_idx": 0,
    },
    {
        "question": "Harry Stack Sullivan's interpersonal theory defines personality as the enduring pattern of:",
        "choices": ["Solitary unconscious fantasies", "Recurrent interpersonal situations that characterize a human life", "Fixed genetic temperaments unchanged by experience", "Conditioned salivary reflexes"],
        "answer_idx": 1,
    },
    {
        "question": "In psychoanalytic theory, redirecting an unacceptable impulse toward a socially valued creative or intellectual activity is called:",
        "choices": ["Projection", "Sublimation", "Denial", "Reaction formation"],
        "answer_idx": 1,
    },
]

BOOK02_DIAGNOSTIC_MCQA: list[dict[str, Any]] = [
    {
        "question": "In Lewis Wolberg's classic framework of psychotherapy, what are the three primary types of psychotherapy?",
        "choices": [
            "Supportive, reeducative, and reconstructive psychotherapy",
            "Behavioral, surgical, and pharmacological therapy",
            "Introspective, hypnagogic, and electroconvulsive therapy",
            "Preventive, custodial, and occupational therapy",
        ],
        "answer_idx": 0,
    },
    {
        "question": "What is the primary goal of supportive psychotherapy?",
        "choices": [
            "Complete structural reorganization of unconscious personality conflicts",
            "Strengthening existing defenses, relieving symptoms, and restoring adaptive equilibrium",
            "Inducing regressive transference neurosis over several years",
            "Eliminating all conscious coping mechanisms through confrontation",
        ],
        "answer_idx": 1,
    },
    {
        "question": "Reconstructive psychotherapy differs from supportive and reeducative approaches because it aims primarily at:",
        "choices": [
            "Short-term environmental manipulation only",
            "Deep insight into unconscious conflicts and extensive alteration of character structure",
            "Simple reassurance and symptom suppression",
            "Exclusive reliance on sedative medication",
        ],
        "answer_idx": 1,
    },
    {
        "question": "In the therapeutic process, 'transference' refers to the patient's tendency to:",
        "choices": [
            "Switch clinics to seek a second medical opinion",
            "Project attitudes, feelings, and expectations from past significant figures onto the therapist",
            "Memorize diagnostic criteria from clinical textbooks",
            "Terminate therapy immediately after the intake interview",
        ],
        "answer_idx": 1,
    },
    {
        "question": "What is 'countertransference' in psychotherapy?",
        "choices": [
            "The patient's resistance to paying session fees",
            "The therapist's own unconscious emotional reactions and attitudes triggered by the patient",
            "A standardized psychometric test of cognitive impairment",
            "A behavioral contract signed during termination",
        ],
        "answer_idx": 1,
    },
    {
        "question": "During the initial interview in psychotherapy, a key task of the therapist is to:",
        "choices": [
            "Deliver deep genetic interpretations of childhood trauma immediately",
            "Establish rapport, assess the presenting problem and motivation, and structure the therapeutic relationship",
            "Remain completely silent for the entire intake session",
            "Promise a guaranteed cure within two sessions",
        ],
        "answer_idx": 1,
    },
    {
        "question": "In clinical psychotherapy, 'resistance' is best understood as:",
        "choices": [
            "A deliberate refusal by the therapist to answer clinical questions",
            "Conscious or unconscious forces within the patient that oppose therapeutic progress and exploration of anxiety-provoking material",
            "Physical fatigue caused exclusively by lack of sleep",
            "Resistance of bacterial infections to antibiotics",
        ],
        "answer_idx": 1,
    },
    {
        "question": "What does the 'working-through' phase of insight-oriented psychotherapy involve?",
        "choices": [
            "Repeatedly examining and applying insight across everyday situations to translate understanding into lasting behavioral change",
            "Conducting only the initial diagnostic screening",
            "Prescribing higher doses of medication without talk therapy",
            "Ending treatment immediately once a single insight is stated verbally",
        ],
        "answer_idx": 0,
    },
    {
        "question": "When a patient expresses unconscious conflict through impulsive action outside or inside sessions instead of verbalizing feelings, this is termed:",
        "choices": ["Working alliance", "Acting out", "Catharsis", "Systematic desensitization"],
        "answer_idx": 1,
    },
    {
        "question": "In psychotherapy, how should an experienced therapist generally time an interpretation?",
        "choices": [
            "As early as possible regardless of the patient's readiness",
            "When the patient is close to conscious awareness and the therapeutic alliance is strong enough to assimilate it",
            "Only during the final five minutes of the very last session",
            "Whenever the therapist feels impatient with silences",
        ],
        "answer_idx": 1,
    },
    {
        "question": "How is patient silence best approached during a psychotherapy session?",
        "choices": [
            "Always interrupted within five seconds with rapid questioning",
            "Evaluated in context—distinguishing productive reflection from anxious blocking or hostile resistance—before intervening tactfully",
            "Treated automatically as grounds for terminating therapy",
            "Ignored completely for multiple consecutive sessions",
        ],
        "answer_idx": 1,
    },
    {
        "question": "What is the primary purpose of 'free association' in psychoanalytic and reconstructive therapy?",
        "choices": [
            "Encouraging the patient to report thoughts, feelings, and images without conscious censorship to uncover unconscious links",
            "Testing the patient's vocabulary speed under timed examination",
            "Assigning structured homework worksheets on time management",
            "Administering a structured neurological reflex exam",
        ],
        "answer_idx": 0,
    },
    {
        "question": "During the termination phase of psychotherapy, a healthy therapeutic strategy includes:",
        "choices": [
            "Ending sessions abruptly without warning so the patient becomes independent overnight",
            "Preparing the patient gradually, reviewing gains, resolving residual dependency/transference, and planning for setbacks",
            "Introducing major new unexplored childhood traumas on the final day",
            "Forbidding the patient from ever reflecting on therapy again",
        ],
        "answer_idx": 1,
    },
    {
        "question": "Reeducative psychotherapy focuses primarily on:",
        "choices": [
            "Modifying maladaptive attitudes, habits, and interpersonal patterns through conscious effort and practical insight without full reconstructive analysis",
            "Inducing deep hypnotic regression exclusively",
            "Avoiding any discussion of the patient's current life circumstances",
            "Providing custodial hospitalization only",
        ],
        "answer_idx": 0,
    },
    {
        "question": "In managing a patient with severe anxiety or crisis who has fragile ego strength, which clinical principle applies?",
        "choices": [
            "Rapidly strip away all defenses with aggressive confrontation",
            "Prioritize stabilization, supportive reassurance, and environmental stress reduction before attempting deep uncovering work",
            "Insist on pure classical free association on a couch immediately",
            "Refuse any supportive contact between sessions",
        ],
        "answer_idx": 1,
    },
    {
        "question": "Why are dreams sometimes analyzed in insight-oriented psychotherapy?",
        "choices": [
            "To predict future financial or external events",
            "As a window into unconscious conflicts, wishes, defenses, and transference reactions when explored via the patient's own associations",
            "To replace the need for a clinical history entirely",
            "To measure the patient's IQ score",
        ],
        "answer_idx": 1,
    },
]


def score_choice_logprob(
    model,
    tokenizer,
    prompt: str,
    choice: str,
    device: str,
) -> float:
    """Length-normalized log-probability of `choice` conditioned on `prompt`."""
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    choice_ids = tokenizer(" " + choice.strip(), add_special_tokens=False)["input_ids"]
    if not choice_ids:
        return -1e9
    full_ids = prompt_ids + choice_ids
    inp = torch.tensor([full_ids], device=device)
    with torch.inference_mode():
        logits = model(input_ids=inp).logits
    # Shift logits: position t predicts token t+1
    start = len(prompt_ids) - 1
    end = len(full_ids) - 1
    target = torch.tensor(choice_ids, device=device)
    log_probs = F.log_softmax(logits[0, start:end, :], dim=-1)
    token_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return float(token_lp.mean().item())


def evaluate_mcqa(
    model,
    tokenizer,
    items: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    """Evaluate MCQA items via length-normalized conditional log-likelihood."""
    hits = 0
    details: list[dict[str, Any]] = []
    for item in items:
        prompt = f"Question: {item['question']}\nAnswer:"
        scores = [
            score_choice_logprob(model, tokenizer, prompt, ch, device=device)
            for ch in item["choices"]
        ]
        pred = max(range(len(scores)), key=lambda i: scores[i])
        gold = int(item["answer_idx"])
        hit = pred == gold
        hits += int(hit)
        details.append(
            {
                "question": item["question"],
                "pred_idx": pred,
                "gold_idx": gold,
                "hit": hit,
                "scores": scores,
            }
        )
    acc = hits / len(items) if items else float("nan")
    return {"accuracy": acc, "correct": hits, "total": len(items), "details": details}


# ---------------------------------------------------------------------------
# Official Test Set Evaluation (Supports Open-Ended QA & MCQA)
# ---------------------------------------------------------------------------
def evaluate_official_test(
    model,
    tokenizer,
    official_path: Path,
    device: str,
) -> tuple[float | None, list[dict[str, Any]]]:
    if not official_path.is_file():
        return None, []
    items = json.loads(official_path.read_text())
    if not isinstance(items, list) or not items:
        return None, []

    # Auto-detect MCQA format vs open-ended QA format
    if "choices" in items[0] and ("answer_idx" in items[0] or "answer_index" in items[0]):
        norm_items = [
            {
                "question": it["question"],
                "choices": it["choices"],
                "answer_idx": it.get("answer_idx", it.get("answer_index")),
            }
            for it in items
        ]
        res = evaluate_mcqa(model, tokenizer, norm_items, device=device)
        return res["accuracy"], res["details"]

    few_shot_prefix = (
        "Answer each question concisely and accurately.\n\n"
        "Question: What is the primary role of the ego in Freud's structural model?\n"
        "Answer: The ego mediates between the instinctual demands of the id, the moral constraints of the superego, and external reality.\n\n"
        "Question: What is the therapeutic alliance in psychotherapy?\n"
        "Answer: The therapeutic alliance is the collaborative, trusting working relationship between therapist and patient.\n\n"
    )
    hits = 0
    details: list[dict[str, Any]] = []
    for item in items:
        prompt = f"{few_shot_prefix}Question: {item['question']}\nAnswer:"
        encoded = tokenizer(prompt, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=64,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).split("\nQuestion:")[0].strip()
        answers = item["answers"] if isinstance(item["answers"], list) else [item["answers"]]
        hit = any(str(ans).lower() in text.lower() for ans in answers)
        hits += int(hit)
        details.append({"question": item["question"], "prediction": text, "answers": answers, "hit": hit})
    return hits / len(items), details


# ---------------------------------------------------------------------------
# Qualitative Side-by-Side Generation Prompts
# ---------------------------------------------------------------------------
QUALITATIVE_PROMPTS: list[dict[str, str]] = [
    {
        "id": "b1_freud_ego",
        "domain": "book01_personality",
        "prompt": "In theories of personality, Sigmund Freud's concept of the ego and defense mechanisms explains that",
    },
    {
        "id": "b1_rogers_self",
        "domain": "book01_personality",
        "prompt": "In Carl Rogers' person-centered theory of personality, unconditional positive regard and self-actualization mean that",
    },
    {
        "id": "b2_transference",
        "domain": "book02_psychotherapy",
        "prompt": "In the technique of psychotherapy, managing transference and resistance requires the therapist to",
    },
    {
        "id": "b2_initial_interview",
        "domain": "book02_psychotherapy",
        "prompt": "During the initial psychotherapy interview, the therapist establishes a working relationship by",
    },
    {
        "id": "b2_supportive_vs_reconstructive",
        "domain": "book02_psychotherapy",
        "prompt": "The clinical distinction between supportive, reeducative, and reconstructive psychotherapy lies in",
    },
]


def generate_qualitative_samples(
    model,
    tokenizer,
    device: str,
    max_new_tokens: int = 96,
) -> list[dict[str, str]]:
    samples: list[dict[str, str]] = []
    for item in QUALITATIVE_PROMPTS:
        encoded = tokenizer(item["prompt"], return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            out = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        samples.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "prompt": item["prompt"],
                "completion": gen,
            }
        )
    return samples
