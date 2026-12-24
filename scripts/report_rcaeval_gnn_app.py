"""Build the short application report from completed stage artifacts."""
import csv
import json
from collections import defaultdict
from statistics import mean

from summarize_rcaeval_gnn_app import BASE, load


def scores(rows, metric, *, method='kind'):
    metrics = defaultdict(list)
    for r in rows:
        if r['system'] == 'all' and r[metric]:
            metrics[r[method], r['condition']].append(float(r[metric]))
    return {key: mean(value) for key, value in metrics.items()}


def row(label, measures, references):
    mode = max(('scratch', 'transfer'), key=lambda k: measures[k, 'real'])
    v = [measures[mode, condition] for condition in ('real', 'edge_free', 'shuffled')]
    real, none, shuffle = v
    return (f'| {label} | {mode} | {real:.4f} | {none:.4f} | {shuffle:.4f} | {real-shuffle:+.4f} | {references} |',
            f'{label} scratch {measures["scratch","real"]:.4f}, chuyển encoder {measures["transfer","real"]:.4f}')


def main():
    impact = [r for r in load('gnnp') if r['root'] == 'gatv2_top1' and r['subset'] == 'new']
    fault = [r for r in load('gnn1') if r['window'] == 'real']
    modes = [
        row('GNN0 · macro-F1 L1', scores([dict(r, system='all') for r in load('gnn0')], 'macro_f1_l1'), 'RF STRICT lịch sử 0,3462 · RF + node2vec 0,2751'),
        row('GNN1 · AUC', scores(fault, 'auc'), 'RF cùng đặc trưng {:.4f}'.format(scores(fault, 'auc')['RF','none'])),
        row('GNN2 · Hit@1', scores(load('gnn2'), 'hit_at_1'), 'RF đầy đủ lịch sử 0,8392 · PPR 0,5540 / 0,5890'),
        row('GNN-P · AP ca nhóm mới', scores(impact, 'ap_case', method='method'), 'max z sớm {:.4f} · PPR gốc RF 0,9057 / 0,8968'.format(scores(impact, 'ap_case', method='method')['max_z','none'])),
    ]
    checks = json.loads((BASE / 'demo' / 'CHECKS.json').read_text(encoding='utf-8'))
    gnn2 = scores(load('gnn2'), 'hit_at_1')
    with (BASE / 'gnn2' / 'REPRODUCTION.csv').open(encoding='utf-8', newline='') as f:
        legacy = mean(float(r['hit_at_1']) for r in csv.DictReader(f))
    content = ['# LogRCA · Đánh giá ứng dụng GATv2', '',
        'Kết quả thăm dò trên RCAEval đã dùng để chọn mô hình. Dùng phép chia khóa của từng nhiệm vụ và ghi dự đoán trước khi ghép nhãn. GNN1/GNN2/GNN-P chấm trên val nội bộ của 14 fold, sau khi bỏ hệ thống hoặc họ lỗi theo split. Hai trục dùng chung ca. Bảng mô tả bên dưới lấy trung bình các lượt fold.', '',
        '| Nhiệm vụ | Cấu hình | Cạnh thật | Bỏ cạnh | Xáo giữ bậc | Thật − xáo | Mốc tham khảo |',
        '|---|---|---:|---:|---:|---:|---|', *(m[0] for m in modes),
        '| GNN3 · chức năng | GATv2 chưa fit | 105 ca mô phỏng | Đã kiểm tra | — | — | Chưa có outcome thực |', '',
        'Bảng dùng cấu hình thuần có trung bình cao hơn để mô tả hậu nghiệm. Mô hình sử dụng trong demo được chọn bằng validation nội bộ trong tập học. Hai giá trị PPR của GNN2 lần lượt là trục hệ thống và họ lỗi. Xem từng bảng fold, hệ thống và SD bên dưới.', '',
        '## Cấu trúc, onset và pretraining', '',
        'Loss tái tạo P2 trên cạnh thật 0,3280 và cạnh xáo 0,3278. Chưa có bằng chứng encoder học cấu trúc gọi cho phân loại vai trò. ' + '. '.join(m[1] for m in modes) + '.',
        f'GNN2 tái lập bản lịch sử ở {legacy:.4f}. Bản thêm ONSET từ đầu đạt {gnn2["scratch","real"]:.4f}; hai bản khác điều kiện mô hình nên số chênh chỉ mô tả. GNN-hybrid nhận điểm RF và đạt {gnn2["GNN-hybrid","real"]:.4f}, báo riêng. Cạnh host tắt vì không thể nối đủ pod–host từ Parquet đã khóa.',
        'v2-rule là nguồn vai trò chính. GNN0 abstain 13/13 dịch vụ T4/unknown trong khảo sát. GNN1 scratch có AUC placebo 0,5051 và FAR placebo 11,72%. GNN-P đọc đặc trưng sớm để dự báo ba horizon muộn, áp cổng chính trên nhóm mới bị ảnh hưởng. Kiểm tra GNN3 xác nhận kích thước, mặt nạ và gradient. Prior theo họ lỗi đoán được 20/20 trong val mô phỏng cũ.', '',
        '## Giải thích và giới hạn', '',
        f'Demo CPU: {mean(checks["cpu_seconds"]):.3f} s/case; top-5 with robust z and a two-hop subgraph.',
        'Ba hệ thống và dữ liệu đã dùng để chọn mô hình giới hạn khả năng tổng quát. GNN3 cần tập hành động–kết quả thực và chiến dịch thí điểm theo cổng 40 nhóm trên máy chủ. Nhãn niêm phong RCAEval được giữ nguyên.', '',
        '[Chẩn đoán](DIAGNOSIS.md) · [Pretraining](PRETRAIN_SUMMARY.md) · [GNN0](gnn0/SUMMARY.md) · [GNN1](gnn1/SUMMARY.md) · [GNN2](gnn2/SUMMARY.md) · [GNN-P](gnnp/SUMMARY.md) · [GNN3](gnn3/SUMMARY.md) · [Cách chạy](pipeline/USAGE.md) · [Demo](demo/index.html)', '']
    with (BASE / 'SUMMARY.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(content))


if __name__ == '__main__':
    main()
