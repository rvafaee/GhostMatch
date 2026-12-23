"""GhostMatch SFT trainer for TyDiQA -- a thin subclass of GhostMatchSFTTrainer
that overrides ONLY `_evaluate`, swapping MMLU perplexity/accuracy for TyDiQA
generation-based F1 (tydiqa_accuracy.compute_tydiqa_f1). Everything else --
the ghost inner-product scorer, facility-location selection, and the
gamma-weighted update -- is inherited unchanged from GhostMatchSFTTrainer, so
this is exactly the same selection ALGORITHM, just evaluated on a different
downstream task.
"""

import json
import os

import torch

from ghostmatch_training_loop import GhostMatchSFTTrainer
from tydiqa_accuracy import compute_tydiqa_f1


class GhostMatchTyDiQATrainer(GhostMatchSFTTrainer):
    def __init__(self, *args, tydiqa_k=50, **kwargs):
        self.tydiqa_k = tydiqa_k
        super().__init__(*args, **kwargs)
        # Overwrite the results path set by the parent so TyDiQA and MMLU runs
        # never collide in the same result_dir.
        self._results_path = os.path.join(self.config.result_dir, "GhostMatch_tydiqa_f1.json")
        self._results = []

    @torch.no_grad()
    def _evaluate(self):
        f1, n = compute_tydiqa_f1(
            self.model, self.tokenizer, self.config.data_dir, self.tydiqa_k,
            self.device, split="test",
        )
        print(f"  [eval] step {self.global_step} | TyDiQA (english) F1 {f1:.4f} "
              f"(n={n})", flush=True)
        self._results.append({"step": self.global_step, "f1": f1, "n_test": n})
        with open(self._results_path, "w") as f:
            json.dump(self._results, f, indent=2)
        return f1
