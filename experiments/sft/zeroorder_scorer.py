"""Zeroth-order scoring for the GhostMatch exactness ablation.

Uses the CoLM-style single-direction last-layer gradient estimator
(Sec. 4.3, Eq. 6): two forward passes at positive and negative perturbations
estimate a directional derivative, which is multiplied by the perturbation
direction. Facility-location selection and weighted updates are identical to
GhostMatch. The ablation does not use Phi-specific backbone caching, historical
Adam-moment normalization, or per-source handling.
"""

import re

import numpy as np
import torch
from torch import nn


def _find_last_v_proj_lora_B(model: nn.Module):
    """Find the LoRA B parameter of the LAST transformer layer's v_proj (or
    equivalent value-projection module), matching CoLM's default target
    (Sec 4.3: "last (LoRA) V-projection matrix"). Architecture-agnostic: works
    for any HF model whose layers are named `...layers.<idx>....v_proj...lora_B...`
    (true for Llama, TinyLlama, Mistral, Phi, etc.)."""
    pattern = re.compile(r"layers\.(\d+)\..*v_proj.*lora_B")
    candidates = []
    for name, p in model.named_parameters():
        m = pattern.search(name)
        if m and p.requires_grad:
            candidates.append((int(m.group(1)), name, p))
    if not candidates:
        raise RuntimeError(
            "ZeroOrderScorer found no trainable '...layers.N....v_proj...lora_B...' "
            "parameter. Check that LoRA targets include v_proj."
        )
    candidates.sort(key=lambda x: x[0])
    last_idx, name, param = candidates[-1]
    return name, param


class ZeroOrderScorer:
    """Estimates a per-candidate Gram matrix from a single-direction zeroth-order
    (SPSA) gradient estimate of the last layer's LoRA-B v_proj matrix, then
    sparsifies to the top-h magnitude dimensions -- CoLM's exact scoring math
    (Eqs 6-7 of their paper), architecture-agnostic, no backbone caching."""

    def __init__(self, model: nn.Module, eps: float = 1e-3, sparsify_dim: int = 2560, seed: int = 1234):
        self.model = model
        self.eps = eps
        self.sparsify_dim = sparsify_dim
        self._seed_counter = seed
        self.param_name, self.param = _find_last_v_proj_lora_B(model)

    def _perturb(self, z, scaling_factor):
        with torch.no_grad():
            self.param.data.add_(scaling_factor * z * self.eps)

    def score(self, input_ids, attention_mask, labels, n_candidates):
        """Same signature/contract as GhostMatchScorer.score(): returns
        (per_sample_loss[n_candidates], K[n_candidates, n_candidates])."""
        if input_ids.shape[0] != n_candidates:
            raise ValueError(
                f"ZeroOrderScorer.score expects only the candidate batch; got "
                f"{input_ids.shape[0]} rows for n_candidates={n_candidates}."
            )
        n = n_candidates
        self.model.eval()
        with torch.inference_mode():
            self._seed_counter += 1
            torch.manual_seed(self._seed_counter)
            z = torch.normal(mean=0, std=1, size=self.param.data.size(),
                              device=self.param.device, dtype=self.param.dtype)

            def per_sample_loss_pass():
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits.float()
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = nn.CrossEntropyLoss(reduction="none")
                pos_loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                ).view(shift_labels.size())
                mask = (shift_labels != -100).float()
                return (pos_loss * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)

            # +eps perturbation
            self._perturb(z, +1)
            loss1 = per_sample_loss_pass()
            # -2*eps -> net -eps from original
            self._perturb(z, -2)
            loss2 = per_sample_loss_pass()
            # restore original parameters
            self._perturb(z, +1)

            projected_grads = (loss1 - loss2) / (2 * self.eps)  # [n]
            grad_updates = projected_grads.view(-1, *([1] * len(self.param.shape))) * z.unsqueeze(0)
            res = grad_updates.reshape(n, -1)  # [n, num_params_in_layer]

            magnitude = res.abs().mean(dim=0)
            h = min(self.sparsify_dim, res.shape[1])
            top_idx = torch.topk(magnitude, h).indices
            sparse_res = res[:, top_idx].float()

            K = (sparse_res @ sparse_res.T).double().cpu().numpy()
            per_sample_loss = ((loss1 + loss2) / 2).double().cpu().numpy()  # logging proxy only

        self.model.train()
        return per_sample_loss, K

    def remove(self):
        pass  # no hooks registered; present for interface parity with GhostMatchScorer
