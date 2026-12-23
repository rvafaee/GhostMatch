"""Proxy-directed, redundancy-aware OPUS adaptation (Eq. 15 of OPUS).

This variant uses the same held-out proxy pool as GREATS, identity
preconditioning (the SGD special case), exact gradient inner products
instead of CountSketch estimates, and greedy top-k selection rather
than Boltzmann sampling. It is not a reproduction of the full OPUS
pipeline.

The marginal utility is
    U_z = eta_t <g_z, g_proxy> - eta_t^2 <g_z, G>
where G is the running sum of selected candidate gradients. The
running-subtraction selection rule follows OPUS/train/data_selection.py
(https://github.com/gszfwsb/OPUS).
"""

import numpy as np
import torch
from torch import nn


class OPUSScorer:
    """Alignment-minus-redundancy scorer (OPUS Eq. 15, Pt ~ I, exact Gram,
    proxy estimated from a held-out slice of the candidate stream)."""

    def __init__(self, model: nn.Module, eta: float = 1.0):
        self.model = model
        self.eta = eta
        self._enabled = False
        self._handles = []
        self.layers = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and ("lora_A" in name or "lora_B" in name):
                if any(p.requires_grad for p in mod.parameters(recurse=False)):
                    self.layers.append(mod)
        if not self.layers:
            raise RuntimeError("OPUSScorer found no trainable LoRA Linear layers.")
        self._register()

    def _register(self):
        for layer in self.layers:
            def fwd_pre(mod, args):
                if self._enabled and args and isinstance(args[0], torch.Tensor):
                    mod._opus_A = args[0].detach()

            def fwd(mod, args, out):
                if self._enabled and isinstance(out, torch.Tensor) and out.requires_grad:
                    def _save(grad, m=mod):
                        m._opus_B = grad.detach()
                    out.register_hook(_save)

            self._handles.append(layer.register_forward_pre_hook(fwd_pre))
            self._handles.append(layer.register_forward_hook(fwd))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _per_sample_gradients(self, input_ids, attention_mask, labels, n):
        """One forward/backward capturing per-sample LoRA gradients for all n
        rows (candidates + proxy concatenated by the caller); returns G [n, D]
        (flattened, concatenated across LoRA layers) and per-sample loss [n]."""
        self._enabled = True
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(reduction="none")
        pos_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        ).view(shift_labels.size())
        mask = (shift_labels != -100).float()
        per_sample = (pos_loss * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
        per_sample.mean().backward()
        self._enabled = False

        per_layer_G = []
        for layer in self.layers:
            A = getattr(layer, "_opus_A", None)
            B = getattr(layer, "_opus_B", None)
            if A is None or B is None:
                continue
            G_layer = torch.bmm(B.float().transpose(1, 2), A.float()).flatten(1)  # [n, d_out*d_in]
            per_layer_G.append(G_layer)
            if hasattr(layer, "_opus_A"):
                del layer._opus_A
            if hasattr(layer, "_opus_B"):
                del layer._opus_B
        self.model.zero_grad(set_to_none=True)
        G = torch.cat(per_layer_G, dim=1)  # [n, D] full concatenated per-sample gradient
        return G.float(), per_sample.detach().float()

    def score_and_select(self, candidate_batch, proxy_batch, pad_id, collate_fn, device, k):
        """Score `candidate_batch` (list of encoded samples) against a proxy
        direction estimated from `proxy_batch` (a small held-out slice of the
        SAME candidate stream -- see module docstring, item 1), then greedily
        select k candidates by OPUS's alignment-minus-redundancy rule.

        Returns (selected_local_indices, per_sample_loss[n_candidates]) --
        NOTE: OPUS does not produce facility-location-style representative
        weights gamma; each selected candidate is trained with equal weight,
        matching their actual training loop (Sec 3.3, "plain LoRA step on Bt-hat").
        """
        n_cand = len(candidate_batch)
        n_proxy = len(proxy_batch)
        combined = candidate_batch + proxy_batch
        batch = collate_fn(combined, pad_id, device)
        G, per_sample_loss = self._per_sample_gradients(
            batch["input_ids"], batch["attention_mask"], batch["labels"], n_cand + n_proxy
        )
        G_cand = G[:n_cand]              # [n_cand, D]
        G_proxy_mean = G[n_cand:].mean(dim=0)  # [D] -- unpreconditioned proxy gradient direction

        alignment = self.eta * (G_cand @ G_proxy_mean)  # [n_cand]

        selected = []
        remaining = set(range(n_cand))
        running_sum = torch.zeros_like(G_proxy_mean)
        for _ in range(k):
            redundancy = (self.eta ** 2) * (G_cand @ running_sum)  # [n_cand]
            utility = alignment - redundancy
            utility_masked = utility.clone()
            for i in range(n_cand):
                if i not in remaining:
                    utility_masked[i] = -float("inf")
            j_star = int(torch.argmax(utility_masked).item())
            selected.append(j_star)
            remaining.discard(j_star)
            running_sum = running_sum + G_cand[j_star]

        return selected, per_sample_loss[:n_cand].cpu().numpy()
