# Polarity-Balanced Neighbor Selection Review

The earlier experiment added an optional strategy that first reserved
`floor(budget / 2)` slots for each polarity and filled remaining slots by
recency. Selected interactions retained their original order. The default
remained the existing recent-neighbor strategy.

Training and evaluation used the same selection helper for user and item
histories. Both retained the existing interaction boundary, which included the
current interaction. Balanced training retained older history, potentially
increasing memory use. The implementation was reverted in commit `01cd9f2`.

CPU examples checked mixed, odd-budget, empty and invalid-input cases. Full
training and recommendation metric comparisons were not performed.
