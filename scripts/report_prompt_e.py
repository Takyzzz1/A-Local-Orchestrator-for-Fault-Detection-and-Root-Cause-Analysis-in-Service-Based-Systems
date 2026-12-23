"""Produce acceptance and diagnostic tables for the preregistered Prompt E."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from statistics import mean, stdev

import joblib
import numpy as np
from sklearn.metrics import f1_score

from run_prompt_e import OUT, SEEDS, SYSTEMS, c, lock

AXES=('fault_type','system')


def values(a):
    n,t,h=map(int,np.asarray(a).sum(axis=0))
    return dict(n=n,answered=t,correct=h,accuracy=h/t if t else None,coverage=t/n if n else None)


def distribution(datasets):
    by=defaultdict(lambda:np.zeros(3,dtype=int))
    for d in datasets:
        for k,v in d.items():
            by[k]+=v
    return np.stack(list(by.values()))


def statistics(rows, cluster):
    by_seed={s:values(distribution(d for seed,d in rows if seed==s)) for s in SEEDS}
    array=distribution(d for _,d in rows)
    out=values(array)
    rng=np.random.default_rng(1305)
    sample=[]
    for _ in range(20):
        indexes=rng.integers(0,len(array),(500,len(array)))
        sample.append(array[indexes].sum(axis=1))
    boot=np.concatenate(sample)
    for k,j in [('accuracy',2),('coverage',1)]:
        den=boot[:,1 if k=='accuracy' else 0]
        q=boot[den>0,j]/den[den>0]
        out[k+'_ci']=np.quantile(q,[.025,.975]).tolist() if len(q) else None
        seeds=[v[k] for v in by_seed.values()]
        out[k+'_sd']=stdev(seeds) if all(v is not None for v in seeds) else None
    out.update(seeds=by_seed,clusters=len(array),cluster_unit=cluster)
    return out


def impact(base):
    assert len(base)==42
    names=tuple(base[0]['results'])
    results={}
    for name in names:
        results[name]={axis:statistics([(r['seed'],r['results'][name]['rows']) for r in base if r['axis']==axis], 'case')
                       for axis in AXES}
        results[name]['systems']={s:values(distribution(r['results'][name]['rows'] for r in base
                                   if r['axis']=='system' and r['outer']==s)) for s in SYSTEMS}
    baseline_file=c.base.report.payload(c.OUT/'IMPACT_PAIR_CALIBRATION.json')
    old={axis:values([list(x['val'][k] for k in ('n','accepted','correct')) for x in baseline_file['records'] if x['axis']==axis])
         for axis in AXES}
    ref_a=mean(old[a]['accuracy'] for a in AXES)
    ref_c=mean(old[a]['coverage'] for a in AXES)
    ranked=[]
    for name,r in results.items():
        a=[r[axis]['accuracy'] or 0 for axis in AXES]
        p=[r[axis]['coverage'] or 0 for axis in AXES]
        checks=dict(accuracy=min(a)>=.70,coverage=min(p)>=.85,
                    no_zero=all((x['coverage'] or 0)>0 for x in r['systems'].values()),
                    comparative=mean(a)>=ref_a-.01 or mean(p)>=ref_c+.05)
        r['checks']=checks
        ranked.append((not all(checks.values()),-mean(a),-mean(p),name))
    ranked.sort()
    best=ranked[0][3] if not ranked[0][0] else None
    graph=next(row[3] for row in ranked if row[3].startswith(('E1','E2')))
    return dict(baseline=old,candidates=results,winner=best,control_candidate=graph)


def roles(base):
    assert len(base)==9
    results={}
    for model in base[0]['results']:
        rows=[]
        for r in base:
            v=r['results'][model]['rows']; s=r['outer']
            rows.append((r['seed'],{f'{s}/{i}':x for i,x in enumerate(v)}))
        out=statistics(rows,'service')
        out['systems']={s:values([x for r in base if r['outer']==s for x in r['results'][model]['rows']]) for s in SYSTEMS}
        if model!='resolver':
            out['forced_macro_f1']=mean(f1_score(
                [y for r in base if r['seed']==s for y in r['results'][model]['truth']],
                [y for r in base if r['seed']==s for y in r['results'][model]['forced']],average='macro',zero_division=0)
                for s in SEEDS)
        out['checks']=dict(accuracy=(out['accuracy'] or 0)>=.85,coverage=(out['coverage'] or 0)>=.6843,
                           per_system=all((x['accuracy'] or 0)>=.70 for x in out['systems'].values()))
        results[model]=out
    wins=[(x,a) for x,a in results.items() if x.startswith('R2') and all(a['checks'].values())]
    best=min(wins,key=lambda r:(-r[1]['accuracy'],-r[1]['coverage'],r[0]))[0] if wins else None
    return dict(candidates=results,winner=best)


def parity():
    from logrca import prompt_d
    freeze=prompt_d.config()
    fixture=json.loads((prompt_d.FIXTURES/'index.json').read_bytes())[:3]
    result={}
    for t in ('fault','root'):
        name=f'GNN-{t}.joblib'
        raw=prompt_d.artifact(freeze,name)
        a=joblib.load(BytesIO(raw)); b=joblib.load(BytesIO(raw))
        for entry in fixture:
            doc=json.loads((prompt_d.FIXTURES/f"{entry['id']}.json").read_bytes())
            case,edges=doc['case'],doc['edges']
            if t=='fault':
                keys=[(case,i) for i in range(2)]
                features=[(f'{case}-{i}',x,edges,np.expm1(x[:,:7]).max(1),-1) for i,x in enumerate(np.float32(doc['fault']))]
                static=None
            else:
                keys=[case]; features=[(case,np.float32(doc['root']),edges,np.float32(doc['max_z']),-1)]
                static=[np.float32(doc['old_root'])]
            def logit(v):
                row=c.frozen_sources(t,v['checkpoint'],features,keys,static)
                return c.frozen_logits(t,v['config'],row,keys)
            assert all(np.array_equal(x,y) for x,y in zip(logit(a),logit(b),strict=True))
        result[t]=dict(cases=[x['id'] for x in fixture],exact_logit_parity=True)
    return result


def format_stats(d):
    def f(v): return '—' if v is None else f'{v:.4f}'
    def entry(k):
        bounds=d.get(k+'_ci')
        return f"{f(d[k])}"+(f" [{f(bounds[0])}; {f(bounds[1])}], SD {f(d.get(k+'_sd'))}" if bounds else '')
    return entry('accuracy')+' / '+entry('coverage')


def markdown(a,r,base,role_rows,control,verification):
    l=['# Prompt E · Hiệu chỉnh GNN-P và GNN0','',
       'Development – kiểm định chéo. Các khoảng dưới đây là CI 95% bootstrap theo ca (GNN-P) hoặc dịch vụ (GNN0). '
       'SD là độ lệch chuẩn mẫu giữa ba seed. Accuracy chỉ tính trên đơn vị được trả lời.','',
       '## GNN-P theo cặp dịch vụ–horizon','',
       '| Phương pháp | Giữ riêng loại lỗi | Giữ riêng hệ thống | Coverage OB / SS / TT | Qua cổng |',
       '|---|---|---|---|---|',
       f"| max_z v1 | {format_stats(a['baseline']['fault_type'])} | {format_stats(a['baseline']['system'])} | — | Mốc |"]
    for n,v in a['candidates'].items():
        scopes=' / '.join(f"{v['systems'][s]['coverage'] or 0:.4f}" for s in SYSTEMS)
        failed=', '.join(k for k,yes in v['checks'].items() if not yes)
        l.append(f"| {n} | {format_stats(v['fault_type'])} | {format_stats(v['system'])} | {scopes} | {failed or 'Có'} |")
    l+=['','### Sock Shop','',
        '| Chỉ tiêu | v1 / E3 gộp |','|---|---|']
    ss=[x for x in base if x['axis']=='system' and x['outer']=='SS']
    result=ss[0]['results']['E3-max_z/pooled']
    n=values(list(result['rows'].values()))
    l.append(f"| Lượt val mỗi seed | {len(ss[0]['observable'])} ca, {n['n']} cặp có nhãn, {sum(x['edges']>0 for x in ss[0]['observable'].values())} ca có cạnh |")
    l.append(f"| E3 | {n['answered']} cặp trả lời, T={result['calibration']['pooled']['T']:.4f}, ngưỡng {result['calibration']['pooled']['threshold']} |")
    l+=['| Nguyên nhân v1 | Ca có nhãn nhưng điểm tin cậy không qua ngưỡng: T đạt 54,5978, ngưỡng khoảng 0,5135; 0/45 cặp được trả lời mỗi seed. |','',
        'Đối chứng cạnh và gốc áp cho '+a['control_candidate']+'.','',
        '| Đối chứng | Giữ riêng loại lỗi | Giữ riêng hệ thống |','|---|---|---|']
    reference=a['candidates'][a['control_candidate']]
    l.append(f"| Cạnh thật, gốc P1 | {format_stats(reference['fault_type'])} | {format_stats(reference['system'])} |")
    for k,v in control.items():
        l.append(f"| {k} | {format_stats(v['fault_type'])} | {format_stats(v['system'])} |")
    random=control['random_root']
    for axis in AXES:
        v,ref=random[axis],reference[axis]
        if v['accuracy'] is not None and ref['accuracy'] is not None:
            l.append(f"\n- `{axis}`: gốc ngẫu nhiên trừ gốc P1, Δ accuracy {v['accuracy']-ref['accuracy']:+.4f}, "
                     f"Δ coverage {v['coverage']-ref['coverage']:+.4f}. "
                     + ('Hai chỉ số đều giảm.' if v['accuracy']<ref['accuracy'] and v['coverage']<ref['coverage']
                        else 'Đối chứng chưa cho thấy lợi ích nhất quán của gốc P1 trên cả hai chỉ số.'))
    l+=['','Quyết định GNN-P: '+(a['winner'] or 'giữ max_z v1')+'.','','## GNN0 theo dịch vụ','','| Phương pháp | Accuracy / coverage | Accuracy OB / SS / TT | Macro-F1 bắt buộc | Qua cổng |','|---|---|---|---:|---|']
    for n,v in r['candidates'].items():
        systems=' / '.join('—' if v['systems'][s]['accuracy'] is None else f"{v['systems'][s]['accuracy']:.4f}" for s in SYSTEMS)
        f1=f"{v['forced_macro_f1']:.4f}" if 'forced_macro_f1' in v else '—'
        l.append(f"| {n} | {format_stats(v)} | {systems} | {f1} | {'Có' if n.startswith('R2') and all(v['checks'].values()) else '—' if not n.startswith('R2') else 'Không'} |")
    l+=['','Quyết định GNN0: '+(r['winner'] or 'giữ resolver và vai trò gợi ý cho ML')+'.','',
        '## Bảng sản phẩm','',
        '| Nhiệm vụ | Phương pháp | Loại lỗi | Hệ thống | Đánh giá |','|---|---|---|---|---|',
        '| GNN1 | P1 | 79,78% / 99,83% | 85,88% / 100% | Giữ v1 |',
        '| GNN2 | P1 | 86,30% / 99,83% | 88,31% / 99,55% | Giữ v1 |']
    p=a['candidates'].get(a['winner'],a['baseline'])
    rr=r['candidates'][r['winner'] or 'resolver']
    l.append(f"| GNN-P | {a['winner'] or 'max_z v1'} | {format_stats(p['fault_type'])} | {format_stats(p['system'])} | {'Qua cổng' if a['winner'] else 'Giữ v1'} |")
    l.append(f"| GNN0 | {r['winner'] or 'Resolver v2-rule'} | — | {format_stats(rr)} | {'Qua cổng' if r['winner'] else 'Giữ v1'} |")
    l+=['','## CPU và xác minh','',
        f"- GNN-P lượt chính: {sum(q['cpu_seconds'] for q in base):.2f} giây CPU. GNN0: {sum(q['cpu_seconds'] for q in role_rows):.2f} giây CPU cho fit/chấm, chưa gồm chuẩn bị catalog.",
        '- CPU đối chứng GNN-P: '+', '.join(f"{k} {v['cpu_seconds']:.2f} giây" for k,v in control.items())+'.',
        '- Logit GNN1 và GNN2 khớp chính xác sau hai lượt nạp độc lập checkpoint v1 trên ba ca development.',
        '- '+('Ứng viên qua cổng cần được kiểm tra refit trước khi phát hành.' if a['winner'] or r['winner'] else 'Không tạo FREEZE_v2.json vì không có ứng viên qua cổng; FREEZE v1 giữ nguyên.'),
        '- Không dùng tập kiểm tra độc lập.']
    return '\n'.join(l)+'\n'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--select',action='store_true')
    args=parser.parse_args()
    lock()
    load=lambda g:[c.base.report.payload(p) for p in sorted(OUT.glob(g))]
    base,role_rows=load('IMPACT-real-*.json'),load('ROLE-*.json')
    a,r=impact(base),roles(role_rows)
    if args.select:
        print(json.dumps(dict(impact=a['winner'],role=r['winner'],control=a['control_candidate'])))
        return
    controls={}
    for condition in ('no_edge','shuffled','random_root'):
        rows=load(f'IMPACT-{condition}-*.json')
        assert len(rows)==42
        controls[condition]={axis:statistics([(d['seed'],d['results'][a['control_candidate']]['rows']) for d in rows if d['axis']==axis], 'case') for axis in AXES}
        controls[condition]['cpu_seconds']=sum(d['cpu_seconds'] for d in rows)
    verification=parity()
    c.base.write(OUT/'E_RESULTS.json',dict(impact=a,role=r,controls=controls,verification=verification))
    (OUT/'E_SUMMARY.md').write_text(markdown(a,r,base,role_rows,controls,verification),encoding='utf8')


if __name__=='__main__':
    main()
