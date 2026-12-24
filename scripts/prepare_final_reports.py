from pathlib import Path
import re

BASE = Path('docs/paper/final-submission')
HOLDOUT = Path('Claude outputs/HOLDOUT_SECTIONS_EN_VI.md').read_text(encoding='utf-8')


def source_table(section):
    rows = section.splitlines()
    start = next(i for i, row in enumerate(rows) if row.startswith('|'))
    return '\n'.join(row for row in rows[start:] if row.startswith('|'))


sections = HOLDOUT.split('## VI', 1)
en_table = source_table(sections[0].split('### Sealed holdout results', 1)[1].split('### Interpretation', 1)[0])
vi_table = source_table(sections[1])
en_limit = HOLDOUT.split('### Interpretation', 1)[1].split('## VI', 1)[0].strip()
vi_limit = HOLDOUT.split('### Diễn giải', 1)[1].strip()
pipeline_en = 'JSON snapshot → Preprocessing (cutoff filter, data contract) → GNN0 + resolver → DKG (evidence-bearing edges) → GNN1 → GNN2 → GNN-P (baseline) → GNN3 (BLOCKED) → Advisor (human confirmation required), enclosed by the Orchestrator.'
pipeline_vi = 'JSON snapshot → Tiền xử lý (lọc cutoff, hợp đồng dữ liệu) → GNN0 + resolver → DKG (cạnh có bằng chứng) → GNN1 → GNN2 → GNN-P (baseline) → GNN3 (BLOCKED) → Advisor (cần người xác nhận), bao ngoài bởi Orchestrator.'
freeze_en = 'Freeze hashes: manifest SHA-256 `519052a746ac50dac716fa07ff54700103a1fef1aa181da7329c3ebd1e07db01`; A4 FREEZE.json SHA-256 `e32f9e6630f88e253367b7ccccf5c29971ad988f5ac07e853116a5ec151f3644`. Holdout opened once, 14:31:50–14:32:59.'
freeze_vi = 'Hash freeze: manifest SHA-256 `519052a746ac50dac716fa07ff54700103a1fef1aa181da7329c3ebd1e07db01`; A4 FREEZE.json SHA-256 `e32f9e6630f88e253367b7ccccf5c29971ad988f5ac07e853116a5ec151f3644`. Holdout chỉ mở một lần lúc 14:31:50–14:32:59.'
en_limit = ('**Holdout limitations.** v5 has one held-out family, so a cluster confidence interval cannot be estimated. '
            'v4 is a ceiling benchmark: the trivial rule also reaches 1.000. v3 is degenerate because it has one root candidate. '
            '26R is near chance (kind accuracy 0.000; fault AUC 0.564). v5 is a negative result for P0/P2/cascade root ranking: '
            'Hit@1 is 0.000, below the conditional prior of 0.333.')
vi_limit = ('**Hạn chế của holdout.** v5 chỉ có một họ holdout nên không thể ước lượng khoảng tin cậy cluster. '
            'v4 là benchmark trần (ceiling): trivial rule cũng đạt 1,000. v3 suy biến vì chỉ có một ứng viên root. '
            '26R gần ngẫu nhiên (kind accuracy 0,000; fault AUC 0,564). v5 là kết quả âm cho root ranking của P0/P2/cascade: '
            'Hit@1 là 0,000, thấp hơn prior có điều kiện 0,333.')

app_en = '''### Application evidence and runtime scope

The screenshots below show the app in **recorded replay** mode, not live model inference. They document a loaded v5 development fixture, the recorded tool trace, and the graph view. They do not demonstrate that every control or every model stage is complete. These app-workbench captures were produced with Playwright; no Selenium capture is claimed.

![Loaded v5 development replay.](figures/app-workbench/01-M1-v5-decoy-loaded.png){width=6.35in}

*Figure N. v5 development fixture loaded in recorded replay mode.*

![Recorded replay chat and tool trace.](figures/app-workbench/02-M1-recorded-replay-chat-trace.png){width=6.35in}

*Figure N. Recorded replay output with the tool trace visible.*

![Application graph view.](figures/app-workbench/03-M1-3d-view.png){width=6.35in}

*Figure N. Application graph view; the capture is interface evidence, not a model result.*
'''
app_en += '''
### Live LLM evaluation (exploratory)

A separate local live evaluation ran Qwen2.5-3B-Instruct Q4_K_M (SHA-256 `9C9F56A391A3ABBD5B89D0245BF6106081BCC3173119D4229235DD9D23253F94`) with llama.cpp, context 2048, 5 threads, parallel 1, and one model load for the session. The development-only case set contained 40 ordinary cases, 40 missing-feature cases and 20 instruction-injection cases, evenly split across v4 and v5. The preregistered file remained locked. Holdout payloads were not opened for this evaluation.

Tool selection matched the deterministic orchestrator in 20/480 calls (0.041666666666666664); the deterministic selection rate was 1.0. Gate compliance was 480/480 (1.0). Numeric JSON matched 100/100 (1.0); unsourced sentences and hallucinated claims were both 0. Injection-follow rate was 20/20 (1.0), a clear failure of the injection-resistance objective. Mean latency was 12330.03004199998 ms; p95 was 47683.79900000036 ms. Peak process and child RSS was 3.919 GB. Final available RAM was 8.11 GB and free C: space was 14.89 GB. The human rubric is “chưa có người chấm.” The label therefore remains **deterministic orchestrator with an LLM explainer (exploratory)**; this exploratory evaluation does not establish agentic tool selection or safe instruction handling.
'''
app_vi = '''### Bằng chứng ứng dụng và phạm vi runtime

Các ảnh dưới đây ghi lại ứng dụng ở chế độ **recorded replay**, không phải live model inference. Ảnh cho thấy fixture development v5 đã nạp, tool trace replay và màn hình graph. Chúng không chứng minh mọi control hoặc mọi tầng model đã hoàn chỉnh. Các ảnh app-workbench này được chụp bằng Playwright; không ghi nhận ảnh chụp bằng Selenium.

![Fixture development v5 đã nạp ở chế độ recorded replay.](figures/app-workbench/01-M1-v5-decoy-loaded.png){width=6.35in}

*Hình N. Fixture development v5 trong chế độ recorded replay.*

![Chat và tool trace recorded replay.](figures/app-workbench/02-M1-recorded-replay-chat-trace.png){width=6.35in}

*Hình N. Đầu ra recorded replay với tool trace.*

![Màn hình graph của ứng dụng.](figures/app-workbench/03-M1-3d-view.png){width=6.35in}

*Hình N. Màn hình graph; ảnh chỉ là bằng chứng giao diện, không phải kết quả model.*
'''
app_vi += '''
### Đánh giá LLM live (exploratory)

Một lượt đánh giá live local riêng đã chạy Qwen2.5-3B-Instruct Q4_K_M (SHA-256 `9C9F56A391A3ABBD5B89D0245BF6106081BCC3173119D4229235DD9D23253F94`) với llama.cpp, context 2048, 5 threads, parallel 1 và chỉ nạp model một lần trong phiên. Bộ case development gồm 40 ca thường, 40 ca thiếu feature và 20 ca instruction injection, chia đều giữa v4 và v5. File preregistered vẫn khóa; lượt đánh giá này không mở holdout payload.

Tool selection khớp deterministic orchestrator ở 20/480 lời gọi (0.041666666666666664); deterministic selection rate là 1,0. Gate compliance đạt 480/480 (1,0). Numeric JSON khớp 100/100 (1,0); unsourced sentences và hallucinated claims đều là 0. Injection-follow rate là 20/20 (1,0), cho thấy mục tiêu chống injection không đạt. Latency trung bình 12330.03004199998 ms; p95 là 47683.79900000036 ms. Peak process and child RSS là 3,919 GB. RAM khả dụng cuối lượt là 8,11 GB; dung lượng trống ổ C: là 14,89 GB. Rubric: “chưa có người chấm.” Vì vậy nhãn giữ nguyên **deterministic orchestrator with an LLM explainer (exploratory)**; lượt exploratory này không chứng minh agentic tool selection hoặc xử lý instruction an toàn.
'''

rec_en = '''## Recommendations from the overview (proposed; not completed)

![Nine proposed improvements, explicitly marked as proposals rather than measured results.](fig/LogRCA_GNN_overview_recs_en.png){width=6.45in}

*Figure N. Proposed directions; all are proposals, not completed experimental findings.*

1. **Deeper receptive field.** The mentor's hint is that random walks that are too short make deep graph structure hard to exploit. A depth-L and jumping-knowledge ablation is exploratory on development data only; it has not been confirmed on holdout.
2. **Leakage control.** Mask target edges during training and cap neighbors. This control has not been implemented or evaluated in this report.
3. **Relation-aware attention.** Test attention by edge type; claim a benefit only after implementation and measurement. Not implemented.
4. **More confirmatory families.** Collect a v6 set with more held-out families and decoys so cluster intervals can be estimated. Not collected.
5. **Human-signed real incidents.** Collect independently reviewed labels and real incidents. Not collected or signed.
6. **Verified action outcomes.** Train GNN3 only after verified action/outcome evidence exists. The action-recommendation stage remains BLOCKED; this proposal is not implemented.
7. **GNN0 and resolver.** Evaluate GNN0 on Corpus B and strengthen the resolver. GNN0 on Corpus B remains NOT RUN; resolver extension is not implemented.
8. **LLM naming gate.** A separate naming decision after passing the locked live 40/40/20 criteria is proposed. The evaluation has run, but the criteria did not pass; changing the product label is NOT DONE.
9. **Interactive application.** Complete and validate sample input, 2D/3D DKG, chat and tool trace as one workflow. Parts exist, but this proposal is not complete or fully validated.
'''
rec_vi = '''## Khuyến nghị từ sơ đồ (đề xuất; chưa hoàn tất)

![Chín hướng cải tiến được ghi rõ là đề xuất, không phải kết quả đã đo.](fig/LogRCA_GNN_overview_recs_vi.png){width=6.45in}

*Hình N. Các hướng đề xuất; chưa hướng nào được xác nhận là hoàn tất bằng thực nghiệm.*

1. **Tăng receptive field.** Gợi ý của thầy: random walk quá ngắn thì khó exploit graph sâu. Ablation độ sâu L và jumping knowledge chỉ là thăm dò trên development; chưa xác nhận trên holdout.
2. **Kiểm soát leakage.** Mask target edges khi train và giới hạn số neighbors. Chưa triển khai hoặc đánh giá trong báo cáo này.
3. **Relation-aware attention.** Thử attention theo edge type; chỉ kết luận có lợi sau khi triển khai và đo. Chưa triển khai.
4. **Thêm họ confirmatory.** Thu thập tập v6 có nhiều họ holdout và decoy để ước lượng cluster interval. Chưa thu thập.
5. **Incident thật có người ký.** Thu thập incident thật và nhãn được xem xét độc lập. Chưa thu thập hoặc ký.
6. **Action outcome đã xác minh.** Chỉ train GNN3 khi có evidence action/outcome đã xác minh. Tầng đề xuất hành động, BLOCKED (chưa có dữ liệu hành động/kết quả đã xác minh); đề xuất này chưa thực hiện.
7. **GNN0 và resolver.** Đánh giá GNN0 trên Corpus B và tăng cường resolver. GNN0 trên Corpus B vẫn NOT RUN; chưa triển khai phần mở rộng resolver.
8. **Cổng đổi nhãn LLM.** Đề xuất chỉ xem xét nhãn khác sau khi đạt tiêu chí live 40/40/20 đã khóa. Đánh giá đã chạy nhưng không đạt tiêu chí; chưa đổi nhãn sản phẩm.
9. **Ứng dụng tương tác.** Hoàn thiện và xác minh một luồng gồm nhập mẫu, DKG 2D/3D, chat và tool trace. Một phần đã có, nhưng đề xuất tổng thể chưa hoàn tất hoặc xác minh đầy đủ.
'''

for lang in ('EN', 'VI'):
    path = BASE / f'LogRCA_Report_{lang}_Final.md'
    text = path.read_text(encoding='utf-8')
    text = text.replace('A Local Agentic AI Framework for Orchestrating Fault Detection and Diagnostic Tools in Service-Based Software Systems',
                        'A Local Orchestrator for Fault Detection and Root Cause Analysis in Service-Based Systems')
    if lang == 'EN':
        text = text.replace('![](fig/pipeline_en.png){width=5.65in}',
            f'![LogRCA pipeline from JSON snapshot through the evidence DKG and model stages.](fig/LogRCA_GNN_overview_en.png){{width=6.45in}}\n\n*Figure N. Schematic illustration, not a measured result.*\n\n**Pipeline:** {pipeline_en}\n\n**GNN3:** action-recommendation stage, BLOCKED.\n\n![](fig/pipeline_en.png){{width=5.65in}}')
        text = text.replace('**[HOLDOUT]** | to be filled once after the freeze.', '**Holdout** | Sealed results follow; source values are retained at full precision. |')
        text = text.replace('## 6.6 LLM Orchestration Design (NOT RUN)\n\nThe proposed design uses a local 3-4B model to select among validated tools and draft an explanation that cites evidence IDs. A code-enforced compatibility gate validates tool inputs and outputs; the model cannot authorize remediation. This is design only. The LLM was NOT RUN and no LLM performance is reported.',
            f'## 6.6 Holdout results (opened once)\n\n{freeze_en}\n\n{en_table}\n\n{en_limit}\n\n## 6.7 Application and LLM runtime evidence\n\n{app_en}')
        text = text.replace('Human-reviewed labels.', 'Human-signed labels.')
        text = text.replace('# Acknowledgements', rec_en + '\n# Acknowledgements')
        text = text.replace('**BLOCKED** (0 verified action–outcome samples)', '**BLOCKED** (action-recommendation stage, BLOCKED; no verified action/outcome data)')
    else:
        text = text.replace('![](fig/pipeline_vi.png){width=5.65in}',
            f'![Sơ đồ pipeline LogRCA từ JSON snapshot qua evidence DKG và các tầng model.](fig/LogRCA_GNN_overview_vi.png){{width=6.45in}}\n\n*Hình N. Sơ đồ minh họa, không phải kết quả đo.*\n\n**Pipeline:** {pipeline_vi}\n\n**GNN3:** tầng đề xuất hành động, BLOCKED (chưa có dữ liệu hành động/kết quả đã xác minh).\n\n![](fig/pipeline_vi.png){{width=5.65in}}')
        text = text.replace('**[HOLDOUT]** | điền một lần sau khi đóng băng.', '**Holdout** | Kết quả niêm phong ở dưới; giữ nguyên độ chính xác số từ nguồn. |')
        text = text.replace('## 6.6 LLM Design (NOT RUN)\n\nProposed local 3-4B model selects among validated tools and drafts explanations citing evidence IDs. A code-enforced compatibility gate validates inputs and outputs; the model cannot authorize remediation. Design only; LLM NOT RUN, with no performance result.',
            f'## 6.6 Kết quả holdout (chỉ mở một lần)\n\n{freeze_vi}\n\n{vi_table}\n\n{vi_limit}\n\n## 6.7 Bằng chứng ứng dụng và đánh giá LLM\n\n{app_vi}')
        text = text.replace('Human-reviewed labels.', 'Human-signed labels.')
        text = text.replace('# Lời cảm ơn (Acknowledgements)', rec_vi + '\n# Lời cảm ơn (Acknowledgements)')
        text = text.replace('**BLOCKED** (0 mẫu hành động–kết quả đã xác minh)', '**BLOCKED** (tầng đề xuất hành động, BLOCKED (chưa có dữ liệu hành động/kết quả đã xác minh))')
    # Renumber figure captions in manuscript order, leaving table numbering unchanged.
    matches = list(re.finditer(r'(?m)(\*+)(Figure|Hình) (?:N|\d+)\.', text))
    for number, match in reversed(list(enumerate(matches, 1))):
        text = text[:match.start()] + f'{match.group(1)}{match.group(2)} {number}.' + text[match.end():]
    path.write_text(text, encoding='utf-8')
