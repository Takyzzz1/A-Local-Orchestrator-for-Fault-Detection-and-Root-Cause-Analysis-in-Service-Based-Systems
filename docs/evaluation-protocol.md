# Evaluation protocol

The development evaluation uses the frozen RCAEval-derived inputs and two holdout axes: fault type (11 folds) and system (3 folds). Calibration and model selection use out-of-fold predictions as specified by the preregistered experiment files under `experiments/`. Reported development metrics are aggregated across seeds 1305, 1306, and 1307 where the experiment summary specifies those seeds. Paired bootstrap intervals are computed over matched evaluation units; see the experiment summaries for each table's unit and interval.

External GAIA and Hotel results are reported separately from development cross-validation. They are not pooled with development scores. Hotel is a small descriptive evaluation with seven valid cases. Raw external labels are not included.

A transcription discrepancy in the published GAIA hash was identified after evaluation. The released aggregate score is unchanged; the original external result was not recomputed. This note documents provenance uncertainty and does not alter the registered model or evaluation outcome.
