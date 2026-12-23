from pathlib import Path
import re
p=Path('docs/thesis_src/05_ch4.txt')
s=p.read_text(encoding='utf-8')
start=s.index('@IMG workbench-overview-vi.png')
end=s.index('\n',start)
insert=r'''

Các hình 4.9–4.12 ghi lại giao diện Workbench đang chạy. Ảnh kết quả của một ca RCAEval được ghi là development – kiểm định chéo; ảnh checkout tổng hợp chỉ minh họa thao tác giao diện, không dùng làm bằng chứng hiệu năng.

@IMG fig_4_9_overview_input.png | 16 | Hình 4.9. (A) Tổng quan Workbench với dữ liệu demo minh họa giao diện; (B) kiểm tra đầu vào của ca RCAEval RE2-OB re2ob_checkoutservice_cpu_1.

@IMG fig_4_10_graph_and_diagnosis.png | 16 | Hình 4.10. (A–B) Đồ thị DKG ở chế độ 2D và 3D trên dữ liệu demo minh họa giao diện; (C) các điểm nguồn P1 trong lượt development của ca RCAEval 223aedca59a40f525a41e85f.

@IMG fig_4_11_impact_recommendation.png | 16 | Hình 4.11. Dự báo ảnh hưởng và phần gợi ý T4/diễn giải T3 trong lượt development của ca RCAEval 223aedca59a40f525a41e85f.

@IMG fig_4_12_telemetry_abstain.png | 16 | Hình 4.12. Trace, spans và logs của dữ liệu demo minh họa giao diện; trạng thái từ chối là replay development. Demo không phải ca RCAEval hay kết quả kiểm định độc lập.
'''
s=s[:end]+insert+s[end:]
s=s.replace('H\u00ecnh 4.9 cho th\u1ea5y \u0111i\u1ec3m v\u1eadn h\u00e0nh G2','H\u00ecnh 4.13 cho th\u1ea5y \u0111i\u1ec3m v\u1eadn h\u00e0nh G2')
s=s.replace('@IMG g3_accuracy_coverage.png | 14.5 | H\u00ecnh 4.9.','@IMG g3_accuracy_coverage.png | 14.5 | H\u00ecnh 4.13.')
p.write_text(s,encoding='utf-8')

p=Path('docs/thesis_src/FIGURES.md')
s=p.read_text(encoding='utf-8')
s=s.replace('| H\u00ecnh 4.9 | img/g3_accuracy_coverage.png |','| H\u00ecnh 4.13 | img/g3_accuracy_coverage.png |')
marker='## C\u1eadp nh\u1eadt v24 r4'
rows='''| H\u00ecnh 4.9 | img/fig_4_9_overview_input.png | scripts/figures/capture_workbench.py + compose_workbench_figures.py | [05_ch4.txt:420](05_ch4.txt#L420) | Workbench overview (demo UI) and input validation for RCAEval RE2-OB `re2ob_checkoutservice_cpu_1` | 2026-12-12 |
| H\u00ecnh 4.10 | img/fig_4_10_graph_and_diagnosis.png | scripts/figures/capture_workbench.py + compose_workbench_figures.py | [05_ch4.txt:422](05_ch4.txt#L422) | DKG 2D/3D from synthetic checkout demo; P1 source scores from development replay case `223aedca59a40f525a41e85f` | 2026-12-12 |
| H\u00ecnh 4.11 | img/fig_4_11_impact_recommendation.png | scripts/figures/capture_workbench.py + compose_workbench_figures.py | [05_ch4.txt:424](05_ch4.txt#L424) | TP impact and T4/T3 recommendation views from development replay case `223aedca59a40f525a41e85f` | 2026-12-12 |
| H\u00ecnh 4.12 | img/fig_4_12_telemetry_abstain.png | scripts/figures/capture_workbench.py + compose_workbench_figures.py | [05_ch4.txt:426](05_ch4.txt#L426) | Trace/spans/logs from synthetic demo plus development abstention replay | 2026-12-12 |

'''
assert marker in s
s=s.replace(marker,rows+marker,1)
p.write_text(s,encoding='utf-8')

p=Path('docs/thesis_src/CHECKLIST_DOCX.md')
s=p.read_text(encoding='utf-8')
s += r'''

## Cập nhật 2026-12-12 · ảnh Workbench hiện hành
- [x] Chụp trực tiếp Workbench `/v3/` ở viewport 1600×1000, DPR 2 bằng Playwright; đầu vào gồm RE2-OB `re2ob_checkoutservice_cpu_1` để kiểm tra nạp và demo tổng hợp checkout để minh họa phân tích/trace/span/log.
- [x] Tạo bốn hình ghép A/B/C/D trong `docs/thesis_src/img/`, ghi nguồn và case ID trong chú thích; nhãn development và demo được phân biệt.
- [x] Chèn Hình 4.9–4.12 sau Hình 4.8; đổi hình cũ accuracy/coverage thành Hình 4.13.
- [ ] Dựng hai bản DOCX v25 từ nguồn; chưa kiểm tra PDF/render trang vì máy không có Word/LibreOffice.
'''
p.write_text(s,encoding='utf-8')
