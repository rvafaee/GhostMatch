"""Regular/GREATS SFT trainer for TyDiQA -- a thin subclass of the existing
unified GreatsSFTTrainer (handles both --method Regular and --method GREATS),
overriding ONLY `_evaluate`. The selection/scoring logic (including GREATS'
use of a validation batch for its GramScorer) is inherited unchanged; the
validation batch itself is now built from TyDiQA dev data instead of MMLU
(see tydiqa_accuracy.build_tydiqa_val_samples), since GREATS' scoring step
genuinely needs a validation direction, unlike GhostMatch.
"""

import json
import os

import torch

from training_loop import GreatsSFTTrainer
from tydiqa_accuracy import compute_tydiqa_f1


class GreatsTyDiQATrainer(GreatsSFTTrainer):
    def __init__(self, *args, tydiqa_k=50, **kwargs):
        self.tydiqa_k = tydiqa_k
        super().__init__(*args, **kwargs)
        method_label = self.config.method  # "Regular" or "GREATS"
        self._results_path = os.path.join(self.config.result_dir, f"{method_label}_tydiqa_f1.json")
        self._results = []

    @torch.no_grad()
    def _evaluate(self):
        f1, n = compute_tydiqa_f1(
            self.model, self.tokenizer, self.config.data_dir, self.tydiqa_k,
            self.device, split="test", offset=self.config.n_val,
        )
        print(f"  [eval] step {self.global_step} | TyDiQA (english) F1 {f1:.4f} "
              f"(n={n})", flush=True)
        self._results.append({"step": self.global_step, "f1": f1, "n_test": n})
        with open(self._results_path, "w") as f:
            json.dump(self._results, f, indent=2)
        return f1
