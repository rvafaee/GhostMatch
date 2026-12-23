"""Regular/GREATS SFT trainer for SamSum -- subclasses GreatsSFTTrainer,
overriding only _evaluate. GREATS' validation pool is built from SamSum
(offset=0), disjoint from the final ROUGE evaluation set (offset=n_val)."""

import json
import os

import torch

from training_loop import GreatsSFTTrainer
from samsum_eval import compute_samsum_rouge, VAL_BUFFER


class GreatsSamSumTrainer(GreatsSFTTrainer):
    def __init__(self, *args, samsum_k=50, **kwargs):
        self.samsum_k = samsum_k
        super().__init__(*args, **kwargs)
        method_label = self.config.method
        self._results_path = os.path.join(self.config.result_dir, f"{method_label}_samsum_rouge.json")
        self._results = []

    @torch.no_grad()
    def _evaluate(self):
        scores = compute_samsum_rouge(
            self.model, self.tokenizer, self.samsum_k, self.device,
            offset=self.config.n_val + VAL_BUFFER,
        )
        print(f"  [eval] step {self.global_step} | SamSum ROUGE-1 {scores['rouge1']:.4f} | "
              f"ROUGE-2 {scores['rouge2']:.4f} | ROUGE-L {scores['rougeL']:.4f} "
              f"(n={scores['n_examples']})", flush=True)
        self._results.append({"step": self.global_step, **scores})
        with open(self._results_path, "w") as f:
            json.dump(self._results, f, indent=2)
        return scores["rougeL"]
