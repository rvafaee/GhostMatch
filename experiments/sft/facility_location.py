"""Facility-location greedy selection and representative-weight recovery for
GhostMatch (Sections 3.2-3.3 and Algorithm 1 of the paper).

Given the candidate-batch gradient Gram matrix K_t produced by
`ghostmatch_scorer.GhostMatchScorer`, this module:

  1. Converts K_t to pairwise distances d_ij and similarities s_ij = m_t - d_ij
     (Section 3.2).
  2. Greedily maximizes the monotone submodular facility-location objective
     F(S) = sum_i max_{j in S} s_ij -- the classical (1-1/e)-approximation
     greedy of Nemhauser, Wolsey & Fisher (1978), exactly as specified in
     Algorithm 1. This is a DIFFERENT algorithm from the score-minus-interaction
     heuristic in GhostSuite's ghostEngines.selection.greedy_selection (used by
     GREATS/OPUS): that one subtracts each pick's interaction row from a
     validation-derived score vector and has no facility-location interpretation
     or submodularity guarantee. GhostMatch's greedy below has neither a score
     vector nor a validation dependency -- it operates purely on within-batch
     similarities.
  3. Recovers the representative assignment sigma and integer weights gamma_j
     (Section 3.2), which the training loop uses to reweight the selected
     examples' losses before the final weighted backward pass (Algorithm 1,
     lines 14-16).
"""

import numpy as np


def gram_to_similarity(K: np.ndarray):
    """K -> (distance matrix d, similarity matrix s, max distance m).

    d_ij = ||g_i - g_j|| = sqrt(K_ii + K_jj - 2 K_ij), clamped at 0 for numerical
    safety (K may be very slightly non-PSD in float64 after summation).
    s_ij = m - d_ij with m = max_ij d_ij, matching Section 3.2's
    s_{t,ij} := m_t - d_{t,ij}.
    """
    diag = np.diag(K)
    d2 = diag[:, None] + diag[None, :] - 2.0 * K
    d = np.sqrt(np.clip(d2, 0.0, None))
    m = d.max()
    s = m - d
    return d, s, m


def facility_location_greedy(s: np.ndarray, k: int):
    """Greedily select k indices maximizing F(S) = sum_i max_{j in S} s_ij.

    This is the classical (1-1/e)-approximation greedy for monotone submodular
    facility-location maximization (Nemhauser, Wolsey & Fisher, 1978), matching
    Algorithm 1 / Section 3.3 of the GhostMatch paper exactly: at each of the k
    rounds, pick argmax_j [F(S + {j}) - F(S)], where the marginal gain has the
    closed form sum_i max(0, s_ij - best_i) once `best_i := max_{j in S} s_ij`
    is tracked incrementally (so no re-evaluation of F from scratch is needed).

    Returns the list of selected indices, in selection order (selected[0] is the
    first (highest facility-location-value) pick).
    """
    b = s.shape[0]
    if k > b:
        raise ValueError(f"facility_location_greedy: k={k} exceeds candidate pool size {b}.")
    best = np.zeros(b)  # best_i := max_{j in S so far} s_ij  (0 for S = empty set)
    selected = []
    remaining_mask = np.ones(b, dtype=bool)
    for _ in range(k):
        # Marginal gain of adding candidate j (for j still remaining):
        #   sum_i max(0, s_ij - best_i)
        # Vectorized over all j at once: [b, b] broadcast, then reduce over i.
        candidate_gain = np.maximum(0.0, s - best[:, None]).sum(axis=0)  # [b], indexed by j
        candidate_gain = np.where(remaining_mask, candidate_gain, -np.inf)
        j_star = int(np.argmax(candidate_gain))
        selected.append(j_star)
        remaining_mask[j_star] = False
        best = np.maximum(best, s[:, j_star])
    return selected


def representative_weights(d: np.ndarray, selected):
    """Assign each of the b candidates to its nearest selected index (ties broken
    toward the lowest position in `selected`), then count how many candidates map
    to each selected example.

    Implements the representative assignment of Section 3.2: each selected
    example z_j receives weight gamma_j equal to the number of candidates whose
    closest selected gradient is z_j (sigma_S(i) = argmin_{j in S} d_ij).

    Returns (sigma, gamma):
      - sigma: length-b int array; sigma[i] is an index INTO `selected` (not the
        original candidate index), i.e. the representative of candidate i is
        selected[sigma[i]].
      - gamma: length-len(selected) int array of weights; sum(gamma) == b.
    """
    sub_d = d[:, selected]           # [b, k]: distance from every candidate to every selected point
    sigma = np.argmin(sub_d, axis=1)  # [b], index into `selected`
    k = len(selected)
    gamma = np.bincount(sigma, minlength=k)
    return sigma, gamma


def ghostmatch_select(K: np.ndarray, k: int):
    """End-to-end GhostMatch selection: Gram matrix -> (selected indices, weights).

    Wraps gram_to_similarity + facility_location_greedy + representative_weights
    (Algorithm 1, lines 2-13 of the paper) into a single call.

    Args:
        K: [b, b] candidate-batch gradient Gram matrix from GhostMatchScorer.score().
        k: subset size (k < b).

    Returns:
        selected: list of k candidate indices into the original size-b candidate
            batch B_t (selected[i] is the i-th pick, in greedy order).
        gamma: integer array of length k; gamma[i] is the training weight for
            selected[i] (Eq. gamma_j in Section 3.2). sum(gamma) == b, so the
            weighted loss (1/b) * sum_i gamma_i * loss(selected[i]) has the same
            normalization as the full candidate-batch mean loss.
    """
    d, s, _ = gram_to_similarity(K)
    selected = facility_location_greedy(s, k)
    _, gamma = representative_weights(d, selected)
    return selected, gamma
