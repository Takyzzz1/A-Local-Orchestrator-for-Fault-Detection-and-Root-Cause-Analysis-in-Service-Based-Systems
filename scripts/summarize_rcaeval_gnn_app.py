"""Summarize fold-weighted application results and paired graph controls."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


BASE = Path('runs/rcaeval-v2/gnn-app')


def load(task):
    with (BASE / task / 'RESULTS.csv').open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def describe(values):
    return f'{mean(values):.4f} ± {stdev(values) if len(values) > 1 else 0:.4f}'


def score_summary(rows, stats, window):
    by_seed = defaultdict(list)
    for row in rows:
        if row.get('window') != window or not all(row[s] for s in stats):
            continue
        by_seed[row['kind'], row['condition'], row['system'], row['seed']].append(row)
    grouped = defaultdict(lambda: defaultdict(list))
    for (kind, edge, system, _), fold in by_seed.items():
        for stat in stats:
            grouped[kind, edge, system][stat].append(mean(float(row[stat]) for row in fold))
    out = ['| Mô hình | Cạnh | Hệ thống | ' + ' | '.join(stats) + ' |', '|---|---|---|' + '---:|' * len(stats)]
    for (kind, edge, system), entries in sorted(grouped.items()):
        out.append('| ' + ' | '.join([kind, edge, system, *[describe(entries[key]) for key in stats]]) + ' |')
    return out


def paired(rows, score, window):
    fold = defaultdict(dict)
    for r in rows:
        if r['system'] == 'all' and r.get('window') == window and r[score]:
            fold[r['kind'], r['condition']][r['axis'], r['outer'], r['seed']] = float(r[score])
    out = ['| Mô hình | Đối chứng | Chênh trung bình ± SD seed | Fold thắng | Cổng |', '|---|---|---:|---:|---|']
    for kind, edge in sorted(fold):
        if edge != 'real':
            continue
        for baseline in ((kind, 'edge_free'), (kind, 'shuffled'), ('RF', 'none'), ('MLP', 'none'), ('max_z', 'none')):
            control = fold.get(baseline)
            if not control:
                continue
            differences, seeds = defaultdict(list), defaultdict(list)
            for (axis, outer, seed), real in fold[kind, edge].items():
                key = (axis, outer, seed)
                fallback = (axis, outer, '1305')
                if key in control or fallback in control:
                    delta = real - control.get(key, control.get(fallback))
                    differences[axis, outer].append(delta)
                    seeds[seed].append(delta)
            means = [mean(v) for v in seeds.values()]
            n = len(differences)
            if not n:
                continue
            wins = sum(mean(v) > 0 for v in differences.values())
            passed = wins > n / 2 and mean(means) > (stdev(means) if len(means) > 1 else 0)
            out.append(f'| {kind} | {" / ".join(baseline)} | {describe(means)} | {wins}/{n} | {"Đạt" if passed else "Không đạt"} |')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['gnn1', 'gnn2'])
    task = parser.parse_args().task
    rows = load(task)
    metrics = ('auc', 'far') if task == 'gnn1' else ('hit_at_1', 'hit_at_3', 'mrr')
    windows = ('real', 'placebo') if task == 'gnn1' else (None,)
    title = 'GNN1 phát hiện lỗi' if task == 'gnn1' else 'GNN2 xếp hạng nguyên nhân gốc'
    out = [f'# {title}', '', 'Thăm dò trên dữ liệu đã dùng để chọn mô hình. Các số bên dưới là trung bình fold trong từng seed rồi trung bình ± SD giữa các seed. Xem `RESULTS.csv` để tra từng fold và hệ thống.', '']
    if task == 'gnn1':
        out.extend(['Mốc RF lịch sử, dùng bộ đặc trưng cũ, tái lập AUC 0,94791091. FAR placebo lấy tỷ lệ dự đoán dương ở cả hai cửa sổ trước inject; AUC placebo tách cửa sổ sớm và muộn. Đọc riêng các hàng TT để theo dõi trôi theo thời gian.', ''])
    else:
        out.extend(['`GNN-hybrid` nhận thêm điểm RF cross-fit, và được báo riêng. Gốc cấp cho GNN-P lấy từ GATv2 thuần được chọn trong tập học.', '', '[Pha B và mốc lịch sử](../../gnn12-phaseA/GNN2_PHASEB.csv) · [Personalized PageRank](../../rw-baselines/GNN2.csv) · [Ca sai theo khoảng cách](ERRORS.csv)', ''])
    for window in windows:
        if window:
            out.extend([f'## {window}', ''])
        out.extend(score_summary(rows, metrics, window) + [''])
    out.extend(['## Chênh lệch cạnh thật', '', *paired(rows, metrics[0], windows[0]), ''])
    with (BASE / task / 'SUMMARY.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(out))


if __name__ == '__main__':
    main()
