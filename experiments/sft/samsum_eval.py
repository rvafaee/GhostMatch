"""SamSum dialogue summarization evaluation using generation-based ROUGE.

The rouge_score package provides ROUGE-1 and ROUGE-L scoring. The dataset
is loaded from knkarthick/samsum using the Hugging Face datasets API.
Install the training dependencies as described in the repository README.
"""

import torch

SUMMARIZE_INSTRUCTION = "Summarize the following conversation."

# Some SamSum dialogues exceed typical max_seq_length after tokenization and
# get dropped by encode_messages (assistant-only masking can leave zero
# learnable tokens after truncation). Over-sample by this fixed buffer when
# building the validation pool so a few drops don't cause a hard failure --
# and reserve the SAME buffer (not just n_val) when computing the disjoint
# evaluation offset, so validation and evaluation stay non-overlapping
# regardless of how many of the buffered raw examples actually got used.
VAL_BUFFER = 10


def build_prompt(dialogue):
    """Chat-formatted prompt matching this repo's tulu convention
    (<|user|>/<|assistant|>, see data_utils.py's concat_messages)."""
    body = f"{SUMMARIZE_INSTRUCTION}\n\n{dialogue}\n"
    return f"<|user|>\n{body}<|assistant|>\n"


def _load_samsum_split(split, k, offset=0, seed=999):
    """Load k examples from a shared shuffled pool of the SamSum split
    (same offset-based disjointness pattern as tydiqa_accuracy.py, for the
    same reason: guarantee a GREATS/OPUS validation pool and the final
    evaluation pool never overlap, regardless of call order)."""
    from datasets import load_dataset
    import random

    ds = load_dataset("knkarthick/samsum")[split]
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    if offset + k > len(indices):
        raise ValueError(f"SamSum {split} split has {len(indices)} examples, but "
                          f"offset={offset} + k={k} = {offset + k} exceeds that.")
    chosen = indices[offset:offset + k]
    return [ds[i] for i in chosen]


def build_samsum_val_samples(tokenizer, n_val, max_seq_length, split="test"):
    """Build a GREATS/OPUS-compatible validation pool from SamSum, encoded in
    the same tulu chat-message format as training data. Uses offset=0 of the
    shared shuffled pool, over-sampling by VAL_BUFFER raw examples so a few
    drops (dialogues too long for max_seq_length after encode_messages'
    truncation+masking) don't cause a hard failure. Callers computing the
    disjoint evaluation offset MUST use n_val + VAL_BUFFER (not just n_val),
    since that many raw pool slots are reserved here regardless of how many
    actually succeeded."""
    from data_utils import encode_messages

    examples = _load_samsum_split(split, n_val + VAL_BUFFER, offset=0)
    encoded = []
    for ex in examples:
        messages = [
            {"role": "user", "content": f"{SUMMARIZE_INSTRUCTION}\n\n{ex['dialogue']}\n"},
            {"role": "assistant", "content": ex["summary"]},
        ]
        enc = encode_messages({"messages": messages}, tokenizer, max_seq_length)
        if enc is not None:
            encoded.append(enc)
        if len(encoded) >= n_val:
            break
    if len(encoded) < n_val:
        raise ValueError(f"Only encoded {len(encoded)}/{n_val} SamSum examples even "
                          f"with a buffer of {VAL_BUFFER} extra raw candidates -- "
                          "consider raising VAL_BUFFER or max_seq_length.")
    return encoded


@torch.no_grad()
def compute_samsum_rouge(model, tokenizer, k, device, split="test",
                          max_new_tokens=80, offset=0):
    """Generation-based SamSum evaluation. Returns a dict with mean
    rouge1/rouge2/rougeL F1 scores (fmeasure), plus n_examples.

    `offset` must be set to n_val by any caller that also built a validation
    pool via build_samsum_val_samples (which always uses offset=0), exactly
    mirroring tydiqa_accuracy.compute_tydiqa_f1's offset convention.
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError as e:
        raise ImportError(
            "rouge_score is required for SamSum evaluation. Install with: "
            "pip install rouge-score"
        ) from e

    examples = _load_samsum_split(split, k, offset=offset)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    model.eval()
    r1, r2, rl = [], [], []
    for ex in examples:
        prompt = build_prompt(ex["dialogue"])
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(device)
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        gen_ids = output[0][inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        scores = scorer.score(ex["summary"], gen_text)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)

        del inputs, output, gen_ids
    model.train()
    if device != "cpu":
        torch.cuda.empty_cache()

    n = len(examples)
    result = {
        "rouge1": sum(r1) / n if n else 0.0,
        "rouge2": sum(r2) / n if n else 0.0,
        "rougeL": sum(rl) / n if n else 0.0,
        "n_examples": n,
    }
    return result
