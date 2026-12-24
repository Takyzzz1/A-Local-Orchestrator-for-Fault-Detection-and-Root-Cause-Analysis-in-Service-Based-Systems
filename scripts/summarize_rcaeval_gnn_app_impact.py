"""Tabulate completed impact predictions by horizon and apply paired fold gates."""
from collections import defaultdict
from statistics import mean, stdev

from summarize_rcaeval_gnn_app import BASE, describe, load


def main():
    rows = load('gnnp')
    limited = defaultdict(list)
    paired = defaultdict(list)
    for r in rows:
        if r['ap_case'] == '':
            continue
        group = tuple(r[k] for k in ('root', 'horizon', 'subset', 'system', 'method', 'condition', 'seed'))
        limited[group].append(r)
        if r['root'] == 'gatv2_top1' and r['system'] == 'all' and r['subset'] == 'new':
            paired[r['method'], r['condition'], r['axis'], r['outer'], r['seed']].append(float(r['ap_case']))
    horizon = defaultdict(lambda: defaultdict(list))
    for key, group in limited.items():
        for metric in ('ap_case', 'ap_pooled', 'prevalence'):
            horizon[key[:-1]][metric].append(mean(float(g[metric]) for g in group))
    out = ['# GNN-P · Dự báo lan truyền', '',
           'Thăm dò trên dữ liệu đã dùng. Đầu vào quan sát trước +60 giây, nhãn lấy ở các horizon về sau. 279 lượt dương mới theo cổng dữ liệu A1. AP theo ca lấy trung bình trên các ca có dương; AP gộp tính trên dịch vụ có nhãn trong từng lát. Bảng dưới tính trung bình qua fold và SD giữa seed.', '',
           '[Chi tiết fold](RESULTS.csv) · [Mốc PageRank và BFS lịch sử](../../rw-baselines/GNNP.csv)', '',
           '| Gốc | Horizon | Nhóm | Hệ thống | Phương pháp | Cạnh | AP ca | AP gộp | Tỷ lệ dương |',
           '|---|---:|---|---|---|---|---:|---:|---:|']
    for key, values in sorted(horizon.items()):
        out.append('| ' + ' | '.join([*key, *(describe(values[m]) for m in ('ap_case', 'ap_pooled', 'prevalence'))]) + ' |')
    out += ['', '## Cổng trên nhóm mới với gốc dự đoán', '',
            '| Cấu hình | Đối chứng | Chênh trung bình ± SD seed | Fold thắng | Đạt |', '|---|---|---:|---:|---|']
    for mode in ('scratch', 'transfer'):
        for method, condition in ((mode, 'edge_free'), (mode, 'shuffled'), ('max_z', 'none'), ('RF', 'none'), ('MLP', 'none')):
            seed_deltas, fold_deltas = defaultdict(list), defaultdict(list)
            for (kind, edge, axis, outer, seed), values in paired.items():
                if kind == mode and edge == 'real':
                    other = paired.get((method, condition, axis, outer, seed), paired.get((method, condition, axis, outer, '1305')))
                    if other:
                        delta = mean(values) - mean(other)
                        seed_deltas[seed].append(delta)
                        fold_deltas[axis, outer].append(delta)
            scores = list(map(mean, seed_deltas.values()))
            n = len(fold_deltas)
            if not n:
                continue
            wins = sum(mean(x) > 0 for x in fold_deltas.values())
            passed = wins > n / 2 and mean(scores) > (stdev(scores) if len(scores) > 1 else 0.)
            out.append(f'| {mode} | {method} / {condition} | {describe(scores)} | {wins}/{n} | {"Có" if passed else "Không"} |')
    with (BASE / 'gnnp' / 'SUMMARY.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
