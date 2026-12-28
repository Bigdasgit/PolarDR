# Residual Orthogonality Review

The current implementation removes the PRE-direction projection from the
positive and negative embeddings. It then applies `max(0, cosine)` to the
resulting residuals and averages the loss over nodes. The PRE embedding is
detached in the loss calculation.

An earlier experiment added a squared cosine alternative (commit `cbcb832`).
CPU tests covered loss behavior and gradients (commits `a8609a6` and
`131c3e5`). The experimental code was subsequently reverted in `165f8c1`.

Full training and recommendation metric comparisons were not performed for
that experiment. The alternative's effect on MRR and NDCG@10 remains unverified.
