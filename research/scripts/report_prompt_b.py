"""Report paired development results for Prompt B."""
from collections import Counter, defaultdict
from statistics import mean, stdev

import report_rw_features as gate
from run_prompt_b import OUT, base, gat, lock


SEEDS=(1305,1306,1307)
METHODS=('P1','P3-dense','P3-gatv2')


def num(v):
    return '—' if v is None else f'{v:.4f}'


def summarize(a,outputs):
    scopes=defaultdict(list)
    for r in a['folds']:
        scopes['/'.join(r[k] for k in ('dataset','task','axis'))].append(r)
    result={}
    for scope,rows in sorted(scopes.items()):
        old=a['gates'][scope]
        strongest=old['strongest']
        folds={r['outer'] for r in rows}
        ref={f:mean(r['values'][strongest]['primary'] for r in rows if r['outer']==f) for f in folds}
        methods={}
        for name in METHODS:
            by=defaultdict(dict)
            for r in rows:
                k=tuple(r[s] for s in ('dataset','task','axis','outer','seed'))
                d=outputs[k]
                for c in ('real','no_edge','shuffled','no_gat'):
                    by[c,r['seed']][r['outer']]=d['scores'][f'{name}/{c}']['primary']
            if any(set(x)!=folds or None in x.values() for x in by.values()):
                raise ValueError(f'Incomplete paired score: {scope}/{name}')
            stats={}
            for c in ('real','no_edge','shuffled','no_gat'):
                seed={s:mean(by[c,s].values()) for s in SEEDS}
                stats[c]=dict(mean=mean(seed.values()),sd=stdev(seed.values()),seeds=seed)
            control={(canonical,s):by[c,s] for canonical,c in
                     (('edge_free','no_edge'),('shuffled','shuffled')) for s in SEEDS}
            comp=gate.comparison({s:by['real',s] for s in SEEDS},control,ref,folds)
            if scope.startswith('rcaeval/fault/'):
                comp.update(status='BLOCKED',reason='Registered probe unavailable')
            methods[name]=dict(conditions=stats,gate=comp)
        result[scope]=dict(n=old['n'],appearances=old['appearances'],strongest=strongest,
                           reference=mean(ref.values()),MLP=old['means']['MLP'],
                           GAT=old['means']['P0-FULL'],methods=methods)
    return result


def markdown(result,a,outputs):
    lines=['# Prompt B · Late Fusion trên development','',
           'Fit trên logit OOF, chấm trên val. GATv2 FULL giữ nguyên độ sâu L chọn trên fit ở Prompt A. '
           'P1 và P3 nhận RF_full cho GNN2 RCAEval, RF_diagnostic và max_z sớm cho GNN-P, RF_diagnostic '
           'cho GNN1 và RF_STRICT cho GNN0. GNN2 Corpus B dùng RF chẩn đoán cùng hợp đồng dữ liệu.', '',
           'MLP dùng đặc trưng random walk tính từ cạnh. So sánh GATv2 với MLP đo phần giá trị bổ sung của truyền tin '
           'khi đã có đặc trưng đồ thị. P3-Dense bỏ cạnh và xáo cạnh chỉ thay logit nguồn GATv2, giữ nguyên '
           'MLP, RF và max_z. P3-GATv2 đồng thời áp đối chứng vào cạnh của tầng hợp nhất. '
           'Dense không GAT bỏ hẳn kênh logit GATv2.', '',
           'P2 bốn head bị chặn vì thiếu ánh xạ chung theo hàng, nhóm và thời điểm. GNN0 là snapshot hệ thống, '
           'GNN1 có hai cửa sổ, còn GNN2 và GNN-P dùng snapshot sớm theo ca. P3 ghép GNN2–GNN-P '
           'khi khóa, catalog, cutoff và từng block OOF khớp. Các head còn lại dùng kênh cùng nhiệm vụ.', '',
           '| Tập / head / trục | n duy nhất / lượt val | Mốc mạnh nhất | MLP | GATv2 FULL | P1 | P2 | P3-Dense | P3-GATv2 | Dense không GAT | Dense bỏ cạnh | Dense xáo cạnh |',
           '|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|']
    for k,r in result.items():
        def score(name,c='real'):
            return num(r['methods'][name]['conditions'][c]['mean'])
        lines.append(f"| {k} | {r['n']} / {r['appearances']} | {r['strongest']} {num(r['reference'])} | "
                     f"{num(r['MLP'])} | {num(r['GAT'])} | {score('P1')} | BLOCKED | {score('P3-dense')} | "
                     f"{score('P3-gatv2')} | {score('P3-dense','no_gat')} | {score('P3-dense','no_edge')} | "
                     f"{score('P3-dense','shuffled')} |")
    lines+=['','## CI theo fold và SD giữa seed','',
            '| Phạm vi | Mô hình | Δ so với mốc | CI 95% | SD | Bỏ cạnh | Xáo cạnh | Cổng |',
            '|---|---|---:|---|---:|---:|---:|---|']
    for k,r in result.items():
        for name,v in r['methods'].items():
            d=v['gate']
            ci=d['ci']
            lines.append(f"| {k} | {name} | {num(d['delta'])} | [{num(ci[0])}; {num(ci[1])}] | "
                         f"{num(d['sd_seed'])} | {num(v['conditions']['no_edge']['mean'])} | "
                         f"{num(v['conditions']['shuffled']['mean'])} | {d['status']} |")
    lines+=['','## GNN2 Corpus B theo từng seed','',
            '| Mô hình | 1305 | 1306 | 1307 | SD |','|---|---:|---:|---:|---:|']
    rows=[r for r in a['folds'] if (r['dataset'],r['task'])==('corpus','root')]
    stats={}
    for orig,tag in [('MLP','MLP P0'),('P0-FULL','GATv2 FULL P0')]:
        stats[tag]={s:mean(r['values'][orig]['primary'] for r in rows if r['seed']==s) for s in SEEDS}
    for name,entry in result['corpus/root/family']['methods'].items():
        stats[name]=entry['conditions']['real']['seeds']
    for label,v in stats.items():
        lines.append(f"| {label} | "+' | '.join(num(v[s]) for s in SEEDS)+f" | {num(stdev(v.values()))} |")
    lines+=['','## Trọng số P1','',
            'Từng tệp FUSION lưu trọng số các nguồn và CI 95% bootstrap theo nhóm fit. '
            'Bảng dưới báo trọng số trung bình của từng nguồn và CI 95% của GATv2, '
            'bootstrap theo fold sau khi lấy trung bình ba seed.',
            '', '| Phạm vi | Trọng số theo nguồn | CI 95% của GATv2 |','|---|---|---|']
    for scope in result:
        pooled=defaultdict(lambda:defaultdict(list))
        for (dataset,task,axis,outer,_),row in outputs.items():
            if '/'.join((dataset,task,axis))==scope:
                for name,value in row['weights']['P1/real']['values'].items():
                    pooled[name][outer].append(value)
        vals=[mean(pooled['GATv2_FULL'][k]) for k in sorted(pooled['GATv2_FULL'])]
        l,h=gate.exp.bootstrap(vals)
        weights=', '.join(f'{name} {num(mean(mean(f) for f in by_fold.values()))}'
                          for name,by_fold in pooled.items())
        lines.append(f'| {scope} | {weights} | [{num(l)}; {num(h)}] |')
    best=max(v['conditions']['real']['mean'] for v in result['rcaeval/role/system']['methods'].values())
    lines+=['', f'GNN0: macro-F1 L1 tốt nhất của P1/P3 đạt {num(best)}. '+
            ('Khuyến nghị dùng resolver luật làm chính vì điểm dưới 0,70.' if best<.70 else
             'Điểm vượt 0,70 trên development. Quyết định triển khai vẫn cần xét cổng.'),
            '', 'GNN1 RCAEval thiếu probe tương ứng nên cổng vẫn BLOCKED. Corpus B thiếu nhãn vai trò cùng taxonomy. '
            'Fold RCAEval có ID lặp giữa các lát val. Các kết quả chỉ có tính thăm dò. Holdout vẫn niêm phong.']
    return '\n'.join(lines)+'\n'


def main():
    lock()
    a=base.report.payload(base.OUT/'PROMPT_A_RESULTS.json')
    outputs={}
    for path in sorted(OUT.glob('FUSION-*.json')):
        row=base.report.payload(path)
        source=base.OUT/path.name.replace('FUSION-','BASE-',1)
        if gat.digest(source)!=row['source_sha256']:
            raise ValueError('Prompt B source hash differs')
        k=tuple(row[x] for x in ('dataset','task','axis','outer','seed'))
        if k in outputs:
            raise ValueError('Duplicate fold seed')
        outputs[k]=row
    assert len(outputs)==180,len(outputs)
    result=summarize(a,outputs)
    rendered=markdown(result,a,outputs)
    base.write(OUT/'PROMPT_B_RESULTS.json',dict(scopes=result,rows=[
        {k:v for k,v in row.items() if k not in ('logits','keys')} for row in outputs.values()]))
    with (OUT/'STEP3_SUMMARY.md').open('x',encoding='utf-8',newline='\n') as f:
        f.write(rendered)
    paths=sorted(OUT.iterdir())
    with (OUT/'PROMPT_B_ARTIFACTS.sha256').open('x',encoding='ascii',newline='\n') as f:
        for path in paths:
            f.write(f'{gat.digest(path)}  {path.as_posix()}\n')
    print(Counter(v['gate']['status'] for r in result.values() for v in r['methods'].values()))


if __name__=='__main__':
    main()
