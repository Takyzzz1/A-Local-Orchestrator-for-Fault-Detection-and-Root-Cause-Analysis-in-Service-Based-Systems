"""Write the two development-stage reports from verified artifact files."""
import argparse
from collections import Counter, defaultdict
from statistics import mean, stdev

import report_rw_features as gates
import report_rw_shared_encoder as p0
import run_rw_shared_encoder as run


def number(n):
    return '—' if n is None else f'{n:.4f}'


def write(name,lines):
    with (run.OUT/name).open('x',encoding='utf-8',newline='\n') as target:
        target.write('\n'.join(lines)+'\n')


def p0_summary(results):
    lines=['# Bước 2 · Encoder GATv2 dùng chung kiến trúc',
           '', 'P0 fit một encoder độc lập cho mỗi head. Chỉ dùng development và các split đã khóa. '
               'Điểm trung bình đồng trọng số theo fold và seed. n đếm định danh duy nhất trong phạm vi từng trục; '
               'các fold RCAEval có ID lặp.', '',
           '| Tập / head / trục | n | Mốc mạnh nhất | P0 cũ | P0-FULL | P1 | P2 | P3-Dense | P3-GATv2 | Bỏ cạnh | Xáo cạnh | CI 95% chênh lệch | SD | Cổng |',
           '|---|---:|---|---:|---:|---|---|---|---|---:|---:|---|---:|---|']
    for key,r in results['gates'].items():
        m=r.get('means',{})
        ci=r.get('ci')
        interval=f'[{number(ci[0])}, {number(ci[1])}]' if ci else '—'
        reference=f"{r.get('strongest','—')} {number(r.get('reference'))}"
        lines.append(f"| {key} | {r.get('n','—')} | {reference} | {number(m.get('P0_cũ'))} | "
                     f"{number(m.get('P0-FULL'))} | B3 | B3 | B3 | B3 | {number(m.get('isolated'))} | "
                     f"{number(m.get('shuffled'))} | {interval} | {number(r.get('sd_seed'))} | {r['status']} |")
    lines.extend(('', 'Cột bỏ cạnh dùng đối chứng cô lập nút thật sự. Điểm ablation chỉ bỏ cạnh call và giữ virtual node nằm ở bảng dưới.',
                  '', '## Độ sâu, đối chứng và ablation', '',
                  '| Tập / head / trục | Biến thể | Điểm chính |',
                  '|---|---|---:|'))
    for key,r in results['gates'].items():
        for name,value in sorted(r.get('means',{}).items()):
            lines.append(f'| {key} | {name} | {number(value)} |')
    lines.extend(('', 'Độ sâu được chọn trên fit. Đường cong FULL dùng đủ L2/L3/L4/L6 trên val, '
                  'với cùng epoch. Xem kết quả Hit@3/MRR, AP theo horizon, điểm từng seed, '
                  'danh sách mốc so sánh tương thích và logit có checksum trong các tệp STEP2.',
                  '', 'GNN0 Corpus B bị chặn vì thiếu nhãn vai trò cùng mapping. '
                  'GNN1 RCAEval thiếu luật probe tương ứng để xét cổng. Không dùng nhãn niêm phong.'))
    write('STEP2_SUMMARY.md',lines)


def aggregate(records,baseline):
    seeds=run.rw.app.SEEDS
    by=defaultdict(dict)
    for doc,v in records:
        if v['scores']['primary'] is not None:
            by[doc['seed']][doc['outer']]=v['scores']['primary']
    scope=set(baseline)
    if not scope or any(set(by[s])!=scope for s in seeds):
        return dict(status='BLOCKED')
    delta={f:mean(by[s][f] for s in seeds)-baseline[f] for f in scope}
    return dict(mean=mean(by[s][f] for s in seeds for f in scope),ci=gates.exp.bootstrap(list(delta.values())),
                sd=stdev(mean(by[s].values()) for s in seeds),
                weakest=min(delta[f] for f in scope if baseline[f]==min(baseline.values())))


def fusion_summary(results):
    lines=['# Bước 3 · Fusion từ logit OOF trên development', '',
           'Đối chiếu khóa ca, nhóm, catalog và cutoff trước khi ghép. P2 cố định, Kendall và GradNorm '
           'cho đủ bốn head bị chặn vì thiếu ánh xạ row/group/time. P3 đủ bốn head cũng bị chặn. '
           'Các cột P3 dưới đây chỉ áp dụng cho hai head GNN2 và GNN-P có cùng snapshot sớm.',
           '', '| Tập / head / trục | n | Baseline mạnh nhất | P0 cũ | P0-FULL | P1 | P2 | P3-Dense | P3-GATv2 | Bỏ cạnh GATv2 | Xáo cạnh GATv2 |',
           '|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|']
    records=defaultdict(list)
    risks=defaultdict(list)
    for dataset in ('rcaeval','corpus'):
        paths=sorted(run.OUT.glob(f'STEP3-{dataset}-*.json'))
        expected=(14 if dataset=='rcaeval' else 5)*3
        paths=[p for p in paths if '-role-' not in p.name]
        if len(paths)!=expected:
            raise ValueError(f'Incomplete fusion data: {dataset}')
        for path in paths:
            doc=p0.payload(path)
            for task in ('root','impact'):
                key=f"{dataset}/{task}/{doc['axis']}"
                records[key].append(doc)
                chosen=doc['results']['risk_by_task'][task]
                risks[key].append((chosen['selected_on_fit'],chosen['by_method'][chosen['selected_on_fit']]['risk']['val']))
            risks[f"{dataset}/fault/{doc['axis']}"].append(('P0-FULL',doc['results']['GNN1_P0_risk']['val']))
    for path in run.OUT.glob('STEP3-rcaeval-role-*.json'):
        risks['rcaeval/role/system'].append(('P0-FULL',p0.payload(path)['val']))

    inference=[]
    for key,ref in results['gates'].items():
        if key not in records:
            m=ref.get('means',{})
            lines.append(f"| {key} | {ref.get('n','—')} | {ref.get('strongest','—')} | {number(m.get('P0_cũ'))} | "
                         f"{number(m.get('P0-FULL'))} | — | BLOCKED | BLOCKED | BLOCKED | "
                         f"{number(m.get('isolated'))} | {number(m.get('shuffled'))} |")
            continue
        dataset,task,axis=key.split('/')
        docs=records[key]
        strong=ref['strongest']
        baseline={}
        for fold in {d['outer'] for d in docs}:
            baseline[fold]=mean(r['values'][strong]['primary'] for r in results['folds']
                 if (r['dataset'],r['task'],r['axis'],r['outer'])==(dataset,task,axis,fold))
        def variant(method, condition):
            return [(d,d['results'][task][condition] if method=='P1' else
                     d['results']['P3_aligned_root_impact'][f'{method}/{condition}'][task]) for d in docs]

        means={}
        for method in ('P1','dense','gatv2'):
            full,zero,permuted=(variant(method,c) for c in ('full','isolated','shuffled'))
            fm,zm,pm=(aggregate(r,baseline) for r in (full,zero,permuted))
            means[method]=(fm.get('mean'),zm.get('mean'),pm.get('mean'))
            if 'mean' not in fm or 'mean' not in zm or 'mean' not in pm:
                inference.append((key,method,'BLOCKED',fm,None))
                continue
            effect=fm['mean']-mean(baseline.values())
            passed=(fm['ci'][0]>0 and fm['weakest']>=0 and fm['mean']-zm['mean']>=effect/2
                    and fm['mean']-pm['mean']>=effect/2)
            w=None
            if method=='P1':
                w_by=[mean(x['w'][0] for d,x in full if d['outer']==fold) for fold in sorted(baseline)]
                w=(mean(w_by),gates.exp.bootstrap(w_by))
            inference.append((key,method,'PASS' if passed else 'FAIL',fm,w))
        m=ref['means']
        lines.append(f"| {key} | {ref['n']} | {strong} {number(mean(baseline.values()))} | "
                     f"{number(m['P0_cũ'])} | {number(m['P0-FULL'])} | {number(means['P1'][0])} | BLOCKED | "
                     f"{number(means['dense'][0])} | {number(means['gatv2'][0])} | "
                     f"{number(means['gatv2'][1])} | {number(means['gatv2'][2])} |")
    lines.extend(('', '## Cổng và trọng số', '',
                  '| Phạm vi | Phương pháp | CI 95% chênh lệch | SD seed | w_GATv2 [CI 95% theo fold] | Cổng |',
                  '|---|---|---|---:|---|---|'))
    for key,method,mark,result,w in inference:
        weight=f'{number(w[0])} [{number(w[1][0])}, {number(w[1][1])}]' if w else '—'
        ci=result.get('ci')
        interval=f'[{number(ci[0])}, {number(ci[1])}]' if ci else '—'
        lines.append(f"| {key} | {method} | {interval} | {number(result.get('sd'))} | {weight} | {mark} |")
    lines.extend(('', '## Risk–coverage', '', 'Chọn ứng viên và ngưỡng trên fit. Accuracy là tỷ lệ đúng trong các dự đoán '
                  'được giữ lại. Coverage là tỷ lệ dự đoán được giữ lại. Số đếm val là lượt chấm qua fold/seed, '
                  'trong đó có các ca lặp. Mốc lịch sử thiếu logit fit không tham gia chọn ngưỡng.',
                  '', '| Phạm vi | Phương pháp được chọn theo fit | Accuracy val | Coverage val |',
                  '|---|---|---:|---:|'))
    for key,r in sorted(risks.items()):
        picked=Counter(m for m,_ in r)
        count=sum(a['accepted'] for _,a in r)
        n=sum(a['n'] for _,a in r)
        ok=sum(a['accepted']*(a['accuracy'] or 0) for _,a in r)
        lines.append(f"| {key} | {', '.join(f'{m} ({k})' for m,k in sorted(picked.items()))} | "
                     f"{number(ok/count if count else None)} | {number(count/n if n else None)} |")
    lines.extend(('', 'Mọi kết quả là thăm dò trên development. Fold RCAEval có ID lặp giữa các lát val.'))
    write('STEP3_SUMMARY.md',lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('2','3'))
    args=parser.parse_args()
    results=p0.payload(run.OUT/'STEP2-RESULTS.json')
    (p0_summary if args.stage=='2' else fusion_summary)(results)


if __name__=='__main__':
    main()
