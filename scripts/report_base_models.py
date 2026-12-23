"""Summarize Prompt A with paired OOF-backed MLP and GATv2 scores."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import report_rw_shared_encoder as old
import train_base_models as base


def benchmark():
    for row in old.benchmark():
        if row['status']!='OK':
            yield row
            continue
        d,t,a,o,s=(row[k] for k in ('dataset','task','axis','outer','seed'))
        path=base.OUT/f'BASE-{d}-{t}-{a}-{o}-{s}.json'
        if not path.is_file():
            yield dict(dataset=d,task=t,axis=a,outer=o,status='INCOMPLETE')
            continue
        doc=old.payload(path)
        source=Path(doc['source']['path'])
        if base.gat.digest(source)!=doc['source']['sha256']:
            raise ValueError(f'GATv2 source hash changed: {path}')
        base.validate_oof(old.payload(source))
        row['values'].update(doc['scores'])
        row['baseline']=[k for k in ('MLP','RF_full','RF_STRICT','RF_diagnostic','max_z','probe','prior',
                                     'prior_có_điều_kiện') if k in row['values']]
        yield row


def n(x):
    return '—' if x is None else f'{x:.4f}'


def markdown(scopes):
    text=['# Prompt A · Mô hình gốc MLP và GATv2 FULL',
          '', 'Đánh giá development theo split đã khóa, seed 1305–1307. GATv2 và MLP dùng cùng đặc trưng '
              'và cùng 15 epoch. MLP hai lớp ẩn không truyền tin qua cạnh. n đếm ID duy nhất; '
              'lượt val đếm số lần xuất hiện qua fold trước khi nhân số seed.',
          '', '| Tập / head / trục | n | Lượt val | Mốc mạnh nhất | MLP | GATv2 P0 cũ | GATv2 FULL | Bỏ cạnh | Xáo cạnh | CI 95% chênh lệch | SD | Cổng |',
          '|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|']
    for scope,row in scopes.items():
        m=row.get('means',{})
        ci=row.get('ci')
        interval=f'[{n(ci[0])}; {n(ci[1])}]' if ci else '—'
        text.append(f"| {scope} | {row.get('n','—')} | {row.get('appearances','—')} | "
                    f"{row.get('strongest','—')} {n(row.get('reference'))} | {n(m.get('MLP'))} | "
                    f"{n(m.get('P0_cũ'))} | {n(m.get('P0-FULL'))} | {n(m.get('isolated'))} | "
                    f"{n(m.get('shuffled'))} | {interval} | {n(row.get('sd_seed'))} | {row['status']} |")
    text.extend(('', '## Độ sâu, ablation và mốc bổ sung','',
                 '| Phạm vi | Biến thể | Điểm chính |','|---|---|---:|'))
    for scope,row in scopes.items():
        for key,value in sorted(row.get('means',{}).items()):
            text.append(f'| {scope} | {key} | {n(value)} |')
    text.extend(('', 'GNN0 Corpus B thiếu nhãn vai trò cùng mapping. GNN1 RCAEval thiếu luật probe tương ứng '
                'để xét cổng đã đăng ký. Đối chứng bỏ cạnh cô lập nút thật sự; ablation chỉ bỏ cạnh gọi '
                'vẫn giữ virtual node và xuất riêng trong bảng. Các tệp BASE lưu checksum, khóa ca, '
                'thứ tự nút, phạm vi học của từng lượt OOF và logit val. Đây là kết quả thăm dò trên development.'))
    return '\n'.join(text)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    base.lock()
    table=list(benchmark())
    scopes=old.summarize(table)
    folds=defaultdict(dict)
    for row in table:
        if row['status']=='OK':
            scope='/'.join(row[k] for k in ('dataset','task','axis'))
            folds[scope][row['outer']]=len(row['samples'])
    for k,v in scopes.items():
        if v['status']!='INCOMPLETE':
            v['appearances']=sum(folds[k].values())
    if args.partial:
        print(json.dumps(scopes,ensure_ascii=True,indent=2))
        return
    if any(r['status']!='OK' for r in table):
        raise SystemExit('Incomplete Prompt A pairs')
    base.write(base.OUT/'PROMPT_A_RESULTS.json',dict(folds=table,gates=scopes))
    with (base.OUT/'STEP2_SUMMARY.md').open('x',encoding='utf-8',newline='\n') as f:
        f.write(markdown(scopes))
    artifacts=sorted(base.OUT.glob('BASE-*.json'))
    if len(artifacts)!=180:
        raise ValueError('Prompt A expected exactly 180 paired seed artifacts')
    paired={p for p in base.OUT.iterdir()}
    for path in artifacts:
        doc=old.payload(path)
        source=Path(doc['source']['path'])
        if base.gat.digest(source)!=doc['source']['sha256']:
            raise ValueError(f'Changed GATv2 artifact: {source}')
        paired.add(source)
        paired.add(source.with_suffix('.sha256'))
    with (base.OUT/'PROMPT_A_ARTIFACTS.sha256').open('x',encoding='ascii',newline='\n') as f:
        for path in sorted(paired):
            f.write(f'{base.gat.digest(path)}  {path.as_posix()}\n')


if __name__=='__main__':
    main()
