"""GhostMatch scoring: validation-free per-sample LoRA gradient Gram matrix.

Computes the candidate-batch gradient Gram matrix K_t (Section 3 of the GhostMatch
paper) in a single forward/backward pass over the candidate batch ALONE -- no
validation or proxy data is used anywhere, in contrast to GREATS/OPUS-style scorers.

The per-sample LoRA gradient G_i = sum_t b_{i,t} a_{i,t}^T is materialized per layer
(cheap: LoRA factors are r x d_in / d_out x r), so K_t = sum_layers (G_layer @
G_layer^T). This reuses the same ghost/outer-product capture technique as GREATS'
GramScorer (examples/greats/sft/gram_scorer.py) -- same hooks, same per-sample
gradient construction -- but omits the val-batch concatenation and the first-order
TracIN term entirely, since GhostMatch's objective (Eq. gradient-matching in the
paper) only ever needs candidate-candidate gradient geometry.
"""

import numpy as np
import torch
from torch import nn


class GhostMatchScorer:
    """Captures per-LoRA-layer (input activation, output grad) and builds the
    candidate-batch gradient Gram matrix K_t. No validation/proxy data involved."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._enabled = False
        self._handles = []
        self.layers = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and ("lora_A" in name or "lora_B" in name):
                if any(p.requires_grad for p in mod.parameters(recurse=False)):
                    self.layers.append(mod)
        if not self.layers:
            raise RuntimeError("GhostMatchScorer found no trainable LoRA Linear layers.")
        self._register()

    def _register(self):
        for layer in self.layers:
            def fwd_pre(mod, args):
                if self._enabled and args and isinstance(args[0], torch.Tensor):
                    mod._gm_A = args[0].detach()

            def fwd(mod, args, out):
                if self._enabled and isinstance(out, torch.Tensor) and out.requires_grad:
                    def _save(grad, m=mod):
                        m._gm_B = grad.detach()
                    out.register_hook(_save)

            self._handles.append(layer.register_forward_pre_hook(fwd_pre))
            self._handles.append(layer.register_forward_hook(fwd))

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def score(self, input_ids, attention_mask, labels, n_candidates):
        """Return (per_sample_loss[n_candidates], K[n_candidates, n_candidates]) as
        numpy arrays.

        K_t is the candidate-batch gradient Gram matrix from Section 3:
            K_t[i, j] = <g_{t,i}, g_{t,j}>
        computed by summing per-LoRA-layer outer-product Grams. There is NO
        validation or proxy batch anywhere in this pass -- input_ids/attention_mask/
        labels must contain ONLY the n_candidates rows of the current candidate
        batch B_t.
        """
        if input_ids.shape[0] != n_candidates:
            raise ValueError(
                "GhostMatchScorer.score expects ONLY the candidate batch (no val "
                f"rows concatenated); got {input_ids.shape[0]} rows for "
                f"n_candidates={n_candidates}."
            )
        self._enabled = True
        self.model.zero_grad(set_to_none=True)
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        # Per-sample loss = mean CE over each sample's own valid (non-masked)
        # tokens, so each sample is weighted equally regardless of length.
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(reduction="none")
        pos_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        ).view(shift_labels.size())
        mask = (shift_labels != -100).float()
        per_sample = (pos_loss * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

        # Backprop the mean candidate-batch loss -- this IS f_hat's reference
        # gradient g_bar_t (Section 2): the mean of per-example gradients over B_t.
        per_sample.mean().backward()
        self._enabled = False

        K = torch.zeros(n_candidates, n_candidates, dtype=torch.float64)
        for layer in self.layers:
            A = getattr(layer, "_gm_A", None)
            B = getattr(layer, "_gm_B", None)
            if A is None or B is None:
                continue
            # Per-sample weight grad G_i = sum_t b_{i,t} a_{i,t}^T -> [n, d_out, d_in]
            G = torch.bmm(B.float().transpose(1, 2), A.float()).flatten(1)  # [n, d_out*d_in]
            K += (G @ G.T).double().cpu()
            if hasattr(layer, "_gm_A"):
                del layer._gm_A
            if hasattr(layer, "_gm_B"):
                del layer._gm_B
        self.model.zero_grad(set_to_none=True)
        return per_sample.detach().double().cpu().numpy(), K.numpy()
