"""Load tatsu-lab/alpaca and convert instruction examples to the Tulu
chat-message format used by data_utils.encode_messages. The loader uses
Alpaca's instruction templates with and without an optional input field.
"""

PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes "
    "the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)

PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def load_alpaca_samples(tokenizer, max_seq_length, percentage=1.0, seed=0,
                         max_train_samples=None, read_limit=None):
    """Load Alpaca, convert to tulu chat-message format, tokenize via the
    existing encode_messages function, and subsample -- mirrors
    data_utils.load_instruction_samples's signature/behavior as closely as
    possible so it can be swapped in as a drop-in alternative training-data
    source without touching any trainer or main script's logic.
    """
    from datasets import load_dataset
    from data_utils import encode_messages
    import random

    ds = load_dataset("tatsu-lab/alpaca")["train"]
    if read_limit is not None:
        ds = ds.select(range(min(read_limit, len(ds))))
    n_raw = len(ds)

    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    n_keep = max(1, int(round(percentage * len(indices))))
    indices = indices[:n_keep]
    if max_train_samples is not None:
        indices = indices[:max_train_samples]

    samples = []
    for i in indices:
        row = ds[i]
        template = PROMPT_WITH_INPUT if row["input"].strip() else PROMPT_NO_INPUT
        prompt = template.format(instruction=row["instruction"], input=row["input"])
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": row["output"]},
        ]
        enc = encode_messages({"messages": messages}, tokenizer, max_seq_length)
        if enc is not None:
            samples.append(enc)

    print(f"[INFO] Loaded {len(samples)} Alpaca instruction samples "
          f"(from {n_raw} raw, percentage={percentage}).")
    return samples
