"""ZeroOrder SFT trainer -- ablation baseline for GhostMatch.

Identical to GhostMatchSFTTrainer in every respect EXCEPT the scoring step: uses
ZeroOrderScorer (a noisy, CoLM-style single-direction zeroth-order gradient
estimate of the last-layer LoRA-B v_proj matrix) instead of GhostMatchScorer
(exact, ghost-computed per-sample gradients). Same facility-location greedy
selection, same weighted update, same validation-free design -- this isolates
whether gradient EXACTNESS specifically matters for GhostMatch's selection
quality, holding every other design choice fixed.
"""

import json
import os
import time

import torch
from torch import nn

from data_utils import collate
from mmlu_accuracy import compute_mmlu_accuracy, compute_mmlu_perplexity
from zeroorder_scorer import ZeroOrderScorer
from facility_location import ghostmatch_select


class ZeroOrderSFTTrainer:
    def __init__(self, model, optimizer, scheduler, tokenizer, config, device,
                 train_samples, val_samples, total_steps):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.train_samples = train_samples
        self.val_samples = val_samples  # evaluation only, never used for selection
        self.total_steps = total_steps

        self.pad_id = tokenizer.pad_token_id
        self.global_step = 0
        self._results = []
        self._results_path = os.path.join(config.result_dir, "ZeroOrder_test_acc.json")

        self._order = list(range(len(train_samples)))
        self._ptr = 0
        self._gen = torch.Generator().manual_seed(config.seed)
        self._reshuffle()

        self.scorer = ZeroOrderScorer(self.model)
        print(f"[INFO] ZeroOrderScorer targeting parameter: {self.scorer.param_name}, "
              f"shape {tuple(self.scorer.param.shape)}")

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
        print(f"[INFO] Starting ZeroOrder SFT for {self.total_steps} steps "
              f"(k={self.config.batch_size}, N={self.config.candidate_batch_size}, "
              f"validation-free, noisy zeroth-order scoring).")
        self.model.train()
        self._evaluate()
        while self.global_step < self.total_steps:
            t0 = time.time()
            loss = self._zeroorder_step()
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

    def _zeroorder_step(self):
        candidates = self._next_samples(self.config.candidate_batch_size)
        b = len(candidates)
        k = self.config.batch_size

        batch = collate(candidates, self.pad_id, self.device)
        _per_sample_loss, K = self.scorer.score(
            batch["input_ids"], batch["attention_mask"], batch["labels"], n_candidates=b,
        )
        selected_local, gamma = ghostmatch_select(K, k)
        selected_samples = [candidates[i] for i in selected_local]

        return self._weighted_update(selected_samples, gamma, b)

    def _weighted_update(self, samples, gamma, b):
        """Identical weighted-loss update to GhostMatchSFTTrainer._weighted_update."""
        batch = collate(samples, self.pad_id, self.device)
        self.optimizer.zero_grad(set_to_none=True)

        outputs = self.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=None,
        )
        logits = outputs.logits
        labels = batch["labels"]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(reduction="none")
        pos_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        ).view(shift_labels.size())
        mask = (shift_labels != -100).float()
        per_sample = (pos_loss * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

        gamma_t = torch.as_tensor(gamma, dtype=per_sample.dtype, device=per_sample.device)
        weighted_loss = (gamma_t * per_sample).sum() / b

        weighted_loss.backward()
        if self.config.grad_clip and self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], self.config.grad_clip
            )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return float(weighted_loss.detach())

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
