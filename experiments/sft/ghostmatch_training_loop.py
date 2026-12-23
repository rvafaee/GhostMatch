"""GhostMatch SFT trainer -- validation-free facility-location online batch
selection for LoRA instruction tuning.

Per optimizer step (Algorithm 1 in the paper):
  1. Draw a candidate pool of b = candidate_batch_size instruction samples --
     NO validation/proxy batch is drawn or used anywhere in this step.
  2. Scoring pass: one forward/backward over the candidate batch ALONE gives
     the candidate-batch gradient Gram matrix K_t (GhostMatchScorer), together
     with each candidate's own per-sample loss (needed for the weighted update
     in step 4).
  3. Select k = batch_size candidates by facility-location greedy on K_t
     (ghostmatch_select), recovering representative weights gamma_j.
  4. Take a plain LoRA step on the weighted loss (1/b) * sum_j gamma_j * loss_j
     over the k selected candidates -- reusing the per-sample losses already
     computed in step 2's forward pass is NOT done here (this mirrors the
     GREATS SFT trainer's choice of a fresh plain backward on the selected
     subset, since variable-length instruction masking makes reusing the
     scoring backward's gradient inexact); the scorer's per-sample losses from
     step 2 are only used for logging/diagnostics.
"""

import json
import os
import time

import torch
from torch import nn

from data_utils import collate
from mmlu_accuracy import compute_mmlu_accuracy, compute_mmlu_perplexity
from ghostmatch_scorer import GhostMatchScorer
from facility_location import ghostmatch_select


class GhostMatchSFTTrainer:
    def __init__(self, model, optimizer, scheduler, tokenizer, config, device,
                 train_samples, val_samples, total_steps):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.train_samples = train_samples
        # val_samples is used ONLY for reporting MMLU eval/test perplexity and
        # accuracy (self._evaluate) -- GhostMatch's selection step never sees it.
        self.val_samples = val_samples
        self.total_steps = total_steps

        self.pad_id = tokenizer.pad_token_id
        self.global_step = 0
        self._results = []
        self._results_path = os.path.join(config.result_dir, "GhostMatch_test_acc.json")

        # Shuffled stream over the training samples (same scheme as GreatsSFTTrainer).
        self._order = list(range(len(train_samples)))
        self._ptr = 0
        self._gen = torch.Generator().manual_seed(config.seed)
        self._reshuffle()

        self.scorer = GhostMatchScorer(self.model)

    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    def train(self):
        print(f"[INFO] Starting GhostMatch SFT for {self.total_steps} steps "
              f"(k={self.config.batch_size}, N={self.config.candidate_batch_size}, "
              f"validation-free selection).")
        self.model.train()
        self._evaluate()  # baseline accuracy before any update
        while self.global_step < self.total_steps:
            t0 = time.time()
            loss = self._ghostmatch_step()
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

    # ------------------------------------------------------------------ #
    def _ghostmatch_step(self):
        candidates = self._next_samples(self.config.candidate_batch_size)
        b = len(candidates)
        k = self.config.batch_size

        batch = collate(candidates, self.pad_id, self.device)
        # Scoring pass: candidate batch ONLY, no val/proxy rows anywhere.
        per_sample_loss, K = self.scorer.score(
            batch["input_ids"], batch["attention_mask"], batch["labels"],
            n_candidates=b,
        )
        selected_local, gamma = ghostmatch_select(K, k)
        selected_samples = [candidates[i] for i in selected_local]

        return self._weighted_update(selected_samples, gamma, b)

    def _weighted_update(self, samples, gamma, b):
        """Plain forward + gamma-weighted backward on the selected subset.

        Implements the weighted loss of Algorithm 1:
            ell_hat = (1/b) * sum_{j in S} gamma_j * loss(w_t, z_j)
        where b is the ORIGINAL candidate-batch size (not k = len(samples)), so
        the normalization matches the full candidate-batch mean gradient the
        selected subset is approximating (Section 2 / Eq. gradient-matching).
        """
        batch = collate(samples, self.pad_id, self.device)
        self.optimizer.zero_grad(set_to_none=True)

        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,  # compute per-sample loss ourselves; HF's outputs.loss is a global mean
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
        """Headline metric: MMLU eval/test answer perplexity (matches the GREATS
        trainer's reporting, for direct comparability in results tables) plus
        few-shot test accuracy. This is reporting ONLY -- GhostMatch's training
        selection above never touches val_samples or these MMLU val questions."""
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
