"""OPUS SFT trainer for TyDiQA -- subclasses OPUSSFTTrainer, overriding only
_evaluate. OPUS's proxy pool (self.val_samples) is built from the SAME
TyDiQA validation pool GREATS uses (build_tydiqa_val_samples), for a fair,
apples-to-apples validation-directed comparison, matching how the MMLU
version of this trainer reuses GREATS' MMLU proxy pool.
"""

import json
import os

import torch

from opus_training_loop import OPUSSFTTrainer
from tydiqa_accuracy import compute_tydiqa_f1


class OPUSTyDiQATrainer(OPUSSFTTrainer):
    def __init__(self, *args, tydiqa_k=50, **kwargs):
        self.tydiqa_k = tydiqa_k
        super().__init__(*args, **kwargs)
        self._results_path = os.path.join(self.config.result_dir, "OPUS_tydiqa_f1.json")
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
