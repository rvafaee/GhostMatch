"""GhostMatch SFT trainer for SamSum -- subclasses GhostMatchSFTTrainer,
overriding only _evaluate to use ROUGE scoring instead of MMLU."""

import json
import os

import torch

from ghostmatch_training_loop import GhostMatchSFTTrainer
from samsum_eval import compute_samsum_rouge


class GhostMatchSamSumTrainer(GhostMatchSFTTrainer):
    def __init__(self, *args, samsum_k=50, **kwargs):
        self.samsum_k = samsum_k
        super().__init__(*args, **kwargs)
        self._results_path = os.path.join(self.config.result_dir, "GhostMatch_samsum_rouge.json")
        self._results = []

    @torch.no_grad()
    def _evaluate(self):
        scores = compute_samsum_rouge(self.model, self.tokenizer, self.samsum_k, self.device)
        print(f"  [eval] step {self.global_step} | SamSum ROUGE-1 {scores['rouge1']:.4f} | "
              f"ROUGE-2 {scores['rouge2']:.4f} | ROUGE-L {scores['rougeL']:.4f} "
              f"(n={scores['n_examples']})", flush=True)
        self._results.append({"step": self.global_step, **scores})
        with open(self._results_path, "w") as f:
            json.dump(self._results, f, indent=2)
        return scores["rougeL"]
