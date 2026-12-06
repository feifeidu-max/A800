# Route29 BCS-ULFR Prospective Protocol

This is a protocol artifact, not a new paper markdown.

1. Generate candidate configs only; do not train the full candidate pool.
2. Run label-free diagnostics for each candidate.
3. Apply the frozen bounded_cleanup rule and screen_score.
4. Train only top2 pass candidates, or pass+reference when only one passes.
5. Use ULFR-v1 for final selection after screened training.
6. Log rejected candidates to audit missed-best risk.

Forbidden inputs: dataset id, split id, HM, IoU, query/test labels.
Training constraint: batch_size=12, GPU6/GPU7 only.
