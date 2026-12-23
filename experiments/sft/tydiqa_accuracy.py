"""English-only TyDiQA-GoldP evaluation.

The prompt follows the English LESS/GREATS evaluation template.
Answers are generated with greedy decoding and evaluated using
SQuAD-style token-overlap F1 with standard answer normalization.
"""

import json
import os
import re
import string
from collections import Counter

import torch


# Exact English template from less/train/tydiqa_eval.py's
# encoding_templates_with_context["english"].
PASSAGE_INSTRUCTION = "Answer the following question based on the information in the given passage."
PASSAGE_LABEL = "Passage:"
QUESTION_LABEL = "Question:"
ANSWER_LABEL = "Answer:"


def normalize_answer(s):
    """Standard SQuAD normalization: lowercase, remove punctuation, remove
    articles, collapse whitespace."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_f1(prediction, ground_truth):
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def load_tydiqa_examples(data_dir, split, k, language="english", seed=999, offset=0):
    """Load k English-language examples from the TyDiQA-GoldP SQuAD-format
    file, from a pool shuffled ONCE with a fixed seed (default 999, shared
    across all callers), sliced starting at `offset`. Using a shared fixed
    seed + explicit offset (rather than different random seeds per caller)
    guarantees that a validation pool (offset=0) and a disjoint evaluation
    pool (offset=n_val) NEVER overlap, regardless of call order -- two
    independently-seeded shuffles of the same pool could otherwise overlap by
    chance even with different seeds.

    NOTE: the bundled TyDiQA "dev" split file has only 1 English example
    (checked directly against the downloaded data) -- far too few to use.
    All callers in this repo use split="test" (440 English examples) for
    both the GREATS validation pool AND the final F1 evaluation, relying on
    disjoint offsets (see build_tydiqa_val_samples / compute_tydiqa_f1) to
    avoid leakage between the two.

    Returns a list of dicts: {"context", "question", "answer", "id"}.
    """
    path = os.path.join(data_dir, "eval", "tydiqa", split, "tydiqa-goldp-v1.1-dev.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"TyDiQA {split} file not found: {path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    articles = raw["data"] if "data" in raw else raw
    matched = []
    for article in articles:
        para = article["paragraphs"][0]
        qa = para["qas"][0]
        ex_id = qa["id"]
        lang = ex_id.split("-")[0]
        if lang != language:
            continue
        matched.append({
            "context": para["context"],
            "question": qa["question"],
            "answer": qa["answers"][0]["text"],
            "id": ex_id,
        })

    if offset + k > len(matched):
        raise ValueError(
            f"TyDiQA '{language}' {split} split has {len(matched)} examples, but "
            f"offset={offset} + k={k} = {offset + k} exceeds that ({path})."
        )

    import random
    rng = random.Random(seed)
    rng.shuffle(matched)
    return matched[offset:offset + k]


def build_prompt(context, question):
    """Build the chat-formatted prompt, matching this repo's existing tulu
    chat convention (<|user|>/<|assistant|>, see data_utils.py's
    concat_messages) combined with the real LESS English TyDiQA template."""
    body = (f"{PASSAGE_INSTRUCTION}\n{PASSAGE_LABEL} {context}\n"
            f"{QUESTION_LABEL} {question}\n")
    return f"<|user|>\n{body}<|assistant|>\n{ANSWER_LABEL}"


def build_tydiqa_val_samples(data_dir, tokenizer, n_val, max_seq_length, language="english"):
    """Build a GREATS-compatible validation pool from the FIRST n_val examples
    of the shared shuffled English TyDiQA test-split pool (offset=0) -- see
    load_tydiqa_examples's docstring for why "test" is used here instead of
    "dev" (dev has only 1 English example), and why offset-based (not
    seed-based) disjointness is used to avoid overlap with the final F1
    evaluation pool. Encoded in the SAME tulu chat-message format as training
    data, so it can be collated/scored identically to a training batch by
    GREATS' existing GramScorer machinery.

    Returns a list of encoded dicts {"input_ids", "attention_mask", "labels"},
    matching data_utils.encode_messages's output format exactly.
    """
    from data_utils import encode_messages  # local import to avoid a hard
    # dependency on data_utils for callers that only need the F1 eval path.

    examples = load_tydiqa_examples(data_dir, "test", n_val, language=language, offset=0)
    encoded = []
    for ex in examples:
        body = (f"{PASSAGE_INSTRUCTION}\n{PASSAGE_LABEL} {ex['context']}\n"
                f"{QUESTION_LABEL} {ex['question']}\n{ANSWER_LABEL}")
        messages = [
            {"role": "user", "content": body},
            {"role": "assistant", "content": " " + ex["answer"]},
        ]
        enc = encode_messages({"messages": messages}, tokenizer, max_seq_length)
        if enc is not None:
            encoded.append(enc)
    if len(encoded) < n_val:
        raise ValueError(f"Only encoded {len(encoded)}/{n_val} TyDiQA examples "
                          "(some may have been dropped by encode_messages).")
    return encoded


@torch.no_grad()
def compute_tydiqa_f1(model, tokenizer, data_dir, k, device, split="test",
                       max_new_tokens=20, offset=0):
    """Generation-based TyDiQA F1 evaluation (English-only). Runs k examples
    one at a time (simpler and more robust than batched generation with
    variable-length stopping across a heterogeneous batch); for k in the
    range used elsewhere in this repo (tens, not thousands), this is fast
    enough for periodic evaluation during training.

    `offset` MUST be set to n_val by any caller that also built a GREATS
    validation pool via build_tydiqa_val_samples (which always uses offset=0),
    to guarantee the evaluation set is disjoint from the validation set --
    e.g. training_loop_tydiqa.py's GreatsTyDiQATrainer passes offset=config.n_val.
    GhostMatch (no validation pool at all) correctly uses the default offset=0.

    Returns (mean_f1, n_examples).
    """
    examples = load_tydiqa_examples(data_dir, split, k, offset=offset)
    model.eval()
    f1_scores = []
    for ex in examples:
        prompt = build_prompt(ex["context"], ex["question"])
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_ids = output[0][inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        # Stop at first newline -- matches LESS's own greedy-decode + newline
        # truncation convention for short-answer generation tasks.
        gen_text = gen_text.split("\n")[0].strip()
        f1_scores.append(compute_f1(gen_text, ex["answer"]))
    model.train()
    mean_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return mean_f1, len(examples)
