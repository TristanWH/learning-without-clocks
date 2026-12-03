# Frozen evaluation protocol

| Scope | Evaluation rule |
|---|---|
| First blind evaluation | Models and input handling are frozen on development evidence. Freeze label-free logits before an independent ID join with labels. |
| Registered amendment | Keep the original exposure history and panel provenance. Freeze the amendment before its evaluation. |
| Grouped holdout | Split by person, object, or acquisition block before fitting. Preserve the unit in the paired interval. |

The released records contain the original input and weight digests when available, plus aggregate metrics. Public metadata uses portable aliases and includes the digest of the original record so redaction is traceable. An original prediction lock points to its original release bytes. The new scorer writes and verifies a new lock for portable experiments.

WISDM's phone baseline was reconstructed on its original fit windows using CPU SciPy LSQR. The batched CPU numerical path gave 192/9,873 development predictions different from the historical file. The original fit partition and fusion coefficients were used for the single official phone score.

Percentile intervals use paired draws on the recorded unit. A person-equal result first scores each person, then averages the persons. A performance difference in a fixed-window sampling-rate baseline cannot establish superiority over rate-scaled framing.
