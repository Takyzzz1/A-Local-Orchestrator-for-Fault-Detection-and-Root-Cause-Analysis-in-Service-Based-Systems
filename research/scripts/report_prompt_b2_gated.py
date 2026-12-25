"""Report paired comparison, gate weights and seed stability for Prompt B2."""
from collections import defaultdict
import csv
import json
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import report_rw_features as gate
from run_prompt_b2_gated import CONTROLS, OUT, VARIANTS, b, lock

SEEDS = (1305,1306,1307)


def sample(deltas, seed=1305):
    rng=np.random.default_rng(seed)
    return deltas[rng.integers(0,len(deltas),(10000,len(deltas)))].mean(1)


def ci(samples):
    return np.quantile(samples,[.025,.975]).tolist()


def distribution(rows):
    weights=defaultdict(list)
    histogram=defaultdict(list)
    for d in rows:
        for labels,g,pi in zip(d['scope'],d['variants']['real']['G2']['weights'],d['variants']['real']['G3']['weights'],strict=True):
            for axis,label in zip(('system','family','edge_count'),labels,strict=True):
                for kind,channels in [('G2',np.asarray(g)[:,:1]),('G3',np.asarray(pi))]:
                    for expert,col in zip(('GATv2','RF','MLP','max_z'),channels.T):
                        weights[d['dataset'],d['task'],axis,label,kind,expert].extend(col)
            if d['dataset']=='rcaeval':
                histogram[d['task'],labels[0]].extend(p[0] for p in g)
    with (OUT/'GATE_DISTRIBUTION.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dataset','task','group_by','group','gate','expert','n','mean','median'])
        for k,v in sorted(weights.items()):
            w.writerow([*k,len(v),np.mean(v),np.median(v)])
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
    for ax,t in zip(axes,('fault','root','impact'),strict=True):
        ax.set_title({'fault':'GNN1','root':'GNN2','impact':'GNN-P'}[t])
        for s in ('OB','SS','TT'):
            values=histogram[t,s]
            if values:
                h,bins=np.histogram(values,bins=np.linspace(0,1,21))
                ax.stairs(h/h.sum(),bins,label=s,linewidth=1.6)
        ax.set_xlabel('G2 · GATv2 weight')
    axes[0].set_ylabel('Share of validation gate values')
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(OUT/'G2_HISTOGRAM.png',dpi=160)
    plt.close(fig)


def stats(rows, a):
    by=defaultdict(list)
    for r in rows:
        by[r['dataset'],r['task'],r['axis']].append(r)
    old={(r['dataset'],r['task'],r['axis'],r['outer'],r['seed']):r['values'] for r in a['folds']}
    output={}
    for k,r in sorted(by.items()):
        scope='/'.join(k)
        baseline=a['gates'][scope]['strongest']
        folds=sorted({v['outer'] for v in r})
        dic={(v['seed'],v['outer']):v for v in r}
        assert len(dic)==len(r)==len(SEEDS)*len(folds)
        def grid(fn):
            return np.asarray([[fn(dic[s,f]) for f in folds] for s in SEEDS])
        ref=grid(lambda v:old[(*k,v['outer'],v['seed'])][baseline]['primary'])
        p1=grid(lambda v:v['comparison']['P1/real'])
        p3=grid(lambda v:v['comparison']['P3-dense/real'])
        data=dict(baseline=baseline, reference=float(ref.mean()), P1=float(p1.mean()), P3=float(p3.mean()),
                  P1_seeds=p1.mean(1).tolist(), P3_seeds=p3.mean(1).tolist(), baseline_sd=float(ref.mean(1).std(ddof=1)),
                  n=len({c for v in r for c in v['val']}),folds=len(folds),methods={})
        for kind in VARIANTS:
            cells={c:grid(lambda v:v['variants'][c][kind]['score']) for c in CONTROLS}
            real=cells['real']
            delta=(real-p1).mean(0)
            against_ref=(real-ref).mean(0)
            def fold_dict(x):
                return {s:dict(zip(folds,row,strict=True)) for s,row in zip(SEEDS,x,strict=True)}
            controls={(label,s):rows for c,label in [('no_edge','edge_free'),('shuffled','shuffled')]
                      for s,rows in fold_dict(cells[c]).items()}
            g=gate.comparison(fold_dict(real),controls,dict(zip(folds,ref.mean(0),strict=True)),set(folds))
            if k[:2]==('rcaeval','fault'):
                g.update(status='BLOCKED',reason='thiếu probe đăng ký')
            data['methods'][kind]=dict(means={c:float(v.mean()) for c,v in cells.items()},
                sd={c:float(v.mean(1).std(ddof=1)) for c,v in cells.items()},
                control_ci={name:{'delta_p1':float((v-p1).mean()),'ci_p1':ci(sample((v-p1).mean(0))),
                                  'delta_baseline':float((v-ref).mean()),'ci_baseline':ci(sample((v-ref).mean(0)))}
                            for name,v in cells.items() if name!='real'},
                seeds=real.mean(1).tolist(), vs_p1=float(delta.mean()), ci_p1=ci(sample(delta)),
                vs_baseline=float(against_ref.mean()), ci_baseline=ci(sample(against_ref)),
                delta_folds=delta.tolist(),research_gate=g)
        output[scope]=data
    return output


def f(x):
    return f'{x:.4f}'


def interval(a):
    return f'[{f(a[0])}; {f(a[1])}]'


def report(data):
    lines=['# Prompt B2 · Gated fusion trên development','',
           'Chỉ fit cổng trên logit OOF đã lưu. So sánh trên đúng các lượt val Prompt A/B. '
           'Các chỉ số chính là AUC (GNN1), Hit@1 (GNN2) và AP trung bình theo ca (GNN-P) theo đặc tả từng tập. '
           'CI lấy mẫu ghép cặp theo fold sau khi trung bình seed. Đây là so sánh thăm dò trên dữ liệu đã dùng.', '',
           '| Tập / nhiệm vụ / trục | n ca / fold | Mốc mạnh nhất (SD) | P1 (SD) | P3-Dense (SD) | G1 | G2 | G3 |',
           '|---|---:|---|---:|---:|---:|---:|---:|']
    for scope,d in data.items():
        lines.append(f"| {scope} | {d['n']} / {d['folds']} | {d['baseline']} {f(d['reference'])} ({f(d['baseline_sd'])}) | "
                     f"{f(d['P1'])} ({f(stdev(d['P1_seeds']))}) | {f(d['P3'])} ({f(stdev(d['P3_seeds']))}) | "
                     +' | '.join(f(v['means']['real']) for v in d['methods'].values())+' |')
    lines+=['','| Phạm vi | Cổng | Bỏ cạnh | Xáo cạnh | Bỏ meta đồ thị | SD seed thật / bỏ / xáo / bỏ meta | Δ so P1 [CI] | Δ so mốc [CI] | Cổng nghiên cứu |',
            '|---|---|---:|---:|---:|---|---|---|---|']
    for k,d in data.items():
        for name,v in d['methods'].items():
            controls=' | '.join(f(v['means'][c]) for c in CONTROLS[1:])
            sd=' / '.join(f(v['sd'][c]) for c in CONTROLS)
            lines.append(f"| {k} | {name} | {controls} | {sd} | {f(v['vs_p1'])} {interval(v['ci_p1'])} | "
                         f"{f(v['vs_baseline'])} {interval(v['ci_baseline'])} | {v['research_gate']['status']} |")
    lines+=['','## Quy tắc đề xuất sản phẩm trên hai trục RCAEval','',
            '| Nhiệm vụ | Cổng | Δ so P1 | CI 95% | SD cổng / P1 | Đề xuất |','|---|---|---:|---|---|---|']
    for task in ('fault','root','impact'):
        a,b=[data[f'rcaeval/{task}/{axis}'] for axis in ('fault_type','system')]
        p1sd=stdev(np.mean([x['P1_seeds'] for x in (a,b)],axis=0))
        for kind in VARIANTS:
            x,y=(d['methods'][kind] for d in (a,b))
            dx,dy=(np.asarray(v['delta_folds']) for v in (x,y))
            d=float((dx.mean()+dy.mean())/2)
            bounds=ci((sample(dx)+sample(dy,1306))/2)
            sd=stdev(np.mean([x['seeds'],y['seeds']],axis=0))
            status='Đủ điều kiện đề xuất' if d>=.005 and bounds[0]>0 and sd<=p1sd else 'So sánh'
            lines.append(f'| {task} | {kind} | {f(d)} | {interval(bounds)} | {f(sd)} / {f(p1sd)} | {status} |')
    lines+=['','## GNN2 Corpus B theo seed','', '| Phương pháp | 1305 | 1306 | 1307 | SD |','|---|---:|---:|---:|---:|']
    d=data['corpus/root/family']
    for n,vals in [('P1',d['P1_seeds']),('P3-Dense',d['P3_seeds'])]+[(n,v['seeds']) for n,v in d['methods'].items()]:
        lines.append(f'| {n} | '+' | '.join(map(f,vals))+f' | {f(stdev(vals))} |')
    lines+=['','GNN1 RCAEval thiếu probe cùng phạm vi nên cổng nghiên cứu bị chặn. G1 bỏ meta trùng G1 cạnh thật theo định nghĩa. '
            'Các điểm tin cậy của nguồn dùng làm meta là biến dẫn xuất từ điểm nguồn. Ứng dụng và FREEZE.json giữ nguyên.', '',
            '[Phân phối g và π theo nhóm](GATE_DISTRIBUTION.csv) · [Histogram g theo hệ thống](G2_HISTOGRAM.png) · [Chi tiết CI và điều kiện](GATED_RESULTS.json)']
    return '\n'.join(lines)+'\n'


def main():
    lock()
    rows=[b.base.report.payload(p) for p in sorted(OUT.glob('GATED-*.json'))]
    assert len(rows)==171
    data=stats(rows,b.base.report.payload(b.base.OUT/'PROMPT_A_RESULTS.json'))
    distribution(rows)
    b.base.write(OUT/'GATED_RESULTS.json',data)
    (OUT/'STEP_GATED_SUMMARY.md').write_text(report(data),encoding='utf-8')


if __name__=='__main__':
    main()
