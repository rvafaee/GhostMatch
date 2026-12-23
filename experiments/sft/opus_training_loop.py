"""SFT trainer for the proxy-directed OPUS adaptation.

Uses the same MMLU development examples as GREATS for the proxy pool.
See opus_scorer.py for the scoring and selection formulation.
"""

import json
import os
import time

import torch

from data_utils import collate
from mmlu_accuracy import compute_mmlu_accuracy, compute_mmlu_perplexity
from opus_scorer import OPUSScorer


class OPUSSFTTrainer:
    def __init__(self, model, optimizer, scheduler, tokenizer, config, device,
                 train_samples, val_samples, total_steps):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.train_samples = train_samples
        self.val_samples = val_samples  # used as the OPUS proxy pool AND for eval reporting
        self.total_steps = total_steps

        self.pad_id = tokenizer.pad_token_id
        self.global_step = 0
        self._results = []
        self._results_path = os.path.join(config.result_dir, "OPUS_test_acc.json")

        self._order = list(range(len(train_samples)))
        self._ptr = 0
        self._gen = torch.Generator().manual_seed(config.seed)
        self._reshuffle()

        self.scorer = OPUSScorer(self.model)
        print(f"[INFO] OPUS proxy pool size: {len(self.val_samples)} (same MMLU dev pool as GREATS)")

    def _reshuffle(self):
        perm = torch.randperm(len(self.train_samples), generator=self._gen).tolist()
        self._order = perm
        self._ptr = 0

    def _next_samples(self, count):
        if self._ptr + count > len(self._order):
            self._reshuffle()
        idx = self._order[self._ptr:self._ptr + count]
        self._ptr += count
        return [self.train_samples[i] for i in idx]

    def train(self):
        print(f"[INFO] Starting OPUS SFT for {self.total_steps} steps "
              f"(k={self.config.batch_size}, N={self.config.candidate_batch_size}, "
              f"validation-directed via MMLU proxy pool -- SGD preconditioner, exact Gram).")
        self.model.train()
        self._evaluate()
        while self.global_step < self.total_steps:
            t0 = time.time()
            loss = self._opus_step()
            dt = time.time() - t0

            if self.global_step % self.config.logging_steps == 0:
                lr = self.scheduler.get_last_lr()[0]
                print(f"step {self.global_step}/{self.total_steps} | "
                      f"loss {loss:.4f} | lr {lr:.2e} | {dt:.3f}s")

            if (self.config.eval_interval and self.global_step > 0
                    and self.global_step % self.config.eval_interval == 0):
                self._evaluate()

            self.global_step += 1

        self._evaluate()
        print("[INFO] Training completed.")

    def _opus_step(self):
        candidates = self._next_samples(self.config.candidate_batch_size)
        k = self.config.batch_size
        selected_local, _per_sample_loss = self.scorer.score_and_select(
            candidates, self.val_samples, self.pad_id, collate, self.device, k,
        )
        selected_samples = [candidates[i] for i in selected_local]
        return self._plain_update(selected_samples)

    def _plain_update(self, samples):
        """Plain (equal-weight) LoRA step on the selected subset -- matches
        OPUS's actual training loop (Algorithm 1, line 16: "Train theta_{t+1}
        using batch Bt-hat with optimizer O"), NOT a gamma-weighted update like
        GhostMatch's facility-location representative weighting."""
        batch = collate(samples, self.pad_id, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        outputs = self.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss
        loss.backward()
        if self.config.grad_clip and self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], self.config.grad_clip
            )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return float(loss.detach())

    @torch.no_grad()
    def _evaluate(self):
        eval_ppl, test_ppl = compute_mmlu_perplexity(
            self.model, self.tokenizer, self.config.data_dir, self.config.subject,
            n_val=self.config.n_val, n_test=self.config.n_test, device=self.device,
            max_seq_length=self.config.max_seq_length,
        )
        acc, n = compute_mmlu_accuracy(
            self.model, self.tokenizer, self.config.data_dir, self.config.subject,
            n_val=self.config.n_val, n_test=self.config.n_test, device=self.device,
        )
        print(f"  [eval] step {self.global_step} | '{self.config.subject}' "
              f"eval_ppl {eval_ppl:.4f} | test_ppl {test_ppl:.4f} | test_acc {acc:.4f} "
              f"(n={n})", flush=True)
        self._results.append({"step": self.global_step, "eval_ppl": eval_ppl,
                              "test_ppl": test_ppl, "test_acc": acc, "n_test": n})
        with open(self._results_path, "w") as f:
            json.dump(self._results, f, indent=2)
        return test_ppl
