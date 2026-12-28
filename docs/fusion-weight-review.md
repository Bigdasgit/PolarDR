# Polarity Fusion Weight Review

The original fusion is `PRE + POS - NEG`. An earlier experiment introduced
configurable positive and negative weights while preserving this expression
as the default for weights of `1.0`. The selected weights were passed to both
user and item fusion in the training and evaluation paths.

CPU tests covered default and weighted outputs and gradients. Full training
and recommendation metric comparisons were not performed, so the effect of
the weights on MRR and NDCG@10 is unknown. The experimental code was
reverted in commit `bdaf234`.
