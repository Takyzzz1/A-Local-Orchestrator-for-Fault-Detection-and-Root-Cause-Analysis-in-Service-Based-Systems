# Sandbox

**Giai đoạn thăm dò trước, không dùng làm kết quả đề án.**

The paper separates two sandbox corpora and keeps the unit and denominator for each task explicit. Corpus A uses proxy or rule-derived labels; Corpus B contains injector-verified root labels and post-cutoff impact measurements. Development results informed model selection. The held-out Test splits were opened once for reference evaluation and were not used to choose the models.

The historical sandbox comparison used **P0 Independent**, **P2 Joint**, and **P3 Late Fusion**. P1 was outside that comparison and is part of the RCAEval workbench above.

The results are intentionally qualified:

- On v4 holdout, the trivial root rule also reaches Hit@1 **1.000**, so this cohort is a ceiling benchmark.
- On v5 holdout, root Hit@1 for P0, P2, and the cascade is **0.000**, below the conditional prior **0.333**; this is a negative result. The v5 holdout contains one family, so a cluster confidence interval is unavailable.
- v3 is degenerate for root ranking because it has one candidate. The 26R result is near chance (kind accuracy **0.000**, fault AUC **0.564**).
- GNN3 is the **action-recommendation stage, BLOCKED** because verified action and outcome data are unavailable. Advisor output is a playbook-based suggestion requiring human confirmation.

Tên công cụ trên đây thuộc giao thức lịch sử. Đề án v7 dùng T4 cho đề xuất xử lý và T3 cho diễn giải.
