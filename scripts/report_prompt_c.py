"""Seal Prompt C development calibrators and write the product report."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from run_prompt_c import OUT, RULE, CHOICE, base, fusion, gat, lock


def num(x):
    return '—' if x is None else f'{x:.4f}'


def combine(rows):
    n=sum(r['val']['n'] for r in rows)
    ok=sum(r['val']['correct'] for r in rows)
    accepted=sum(r['val']['accepted'] for r in rows)
    ece_rows=[r for r in rows if r['n_ece']]
    def ece(k):
        v=[(r[k],r['n_ece']) for r in ece_rows if r[k] is not None]
        return sum(a*b for a,b in v)/sum(b for _,b in v) if v else None
    return dict(n=n,accepted=accepted,accuracy=ok/accepted if accepted else None,
                coverage=accepted/n if n else None,n_val=sum(r['n_val'] for r in rows),
                ece_before=ece('ECE_before'),ece_after=ece('ECE_after'),
                folds_under_70=sum(r['val']['accuracy'] is not None and r['val']['accuracy']<.70 for r in rows),
                folds_abstain_all=sum(r['val']['accepted']==0 for r in rows))


def report(rows,b,freeze):
    lines=['# Prompt C · Ngưỡng sản phẩm và đóng băng trên development','',
           'Chọn P1 cho GNN1 và GNN2, max_z sớm cho GNN-P, resolver v2-rule cho GNN0. '
           'Ngưỡng và temperature được fit trên OOF development. GNN1 chấm đúng cả hai cửa sổ của ca. '
           'GNN-P chấm đúng tất cả quyết định dịch vụ–horizon có nhãn trong ca; ca thiếu toàn bộ nhãn muộn '
           'không vào mẫu số accuracy/coverage. Số ca chấm lặp giữa các fold và seed; các kết quả này chưa được xác nhận độc lập.', '',
           '## Risk–coverage trên val','',
           '| Nhiệm vụ / trục | Ca duy nhất đủ chấm | Lượt đủ chấm / tổng lượt | Accuracy ca trả lời | Coverage | Lượt fold–seed dưới 0,70 | Lượt abstain tất cả | ECE trước | ECE sau |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    by=defaultdict(list)
    for r in rows:
        by[r['task'],r['axis']].append(r)
    for (task,axis),records in sorted(by.items()):
        d=combine(records)
        unique=(sum(x['val']['n'] for x in records) if task=='role'
                else len({k for r in records for k in r['val_cases']}))
        lines.append(f"| {task}/{axis} | {unique} | {d['n']} / {d['n_val']} | {num(d['accuracy'])} | "
                     f"{num(d['coverage'])} | {d['folds_under_70']} | {d['folds_abstain_all']} | "
                     f"{num(d['ece_before'])} | {num(d['ece_after'])} |")
    lines+=['','ECE là trung bình trọng số theo số điểm chấm của từng fold. Đơn vị ECE là cửa sổ cho GNN1, '
            'ứng viên top-1 theo ca cho GNN2, dịch vụ–horizon có nhãn cho GNN-P và dịch vụ cho resolver. '
            'Resolver không phát xác suất thô nên ECE trước và temperature là N/A; độ tin cậy là tần suất '
            'đúng theo tier được làm trơn. Mục tiêu 0,70 được áp khi chọn ngưỡng trên fit; '
            'mọi lượt val dưới 0,70 được giữ nguyên trong bảng và tệp CAL.', '',
            '| Phạm vi | Tối thiểu / tối đa ngưỡng fit hữu hạn | Tối thiểu / tối đa temperature |',
            '|---|---|---|']
    for (task,axis),records in sorted(by.items()):
        def span(k):
            v=[r[k] for r in records if r[k] is not None]
            return f'{num(min(v))} / {num(max(v))}' if v else '—'
        lines.append(f'| {task}/{axis} | {span("threshold")} | {span("T")} |')
    lines+=['','## Độ ổn định GNN2 Corpus B','',
            '| Phương pháp | 1305 | 1306 | 1307 | SD |',
            '|---|---:|---:|---:|---:|']
    p=b['scopes']['corpus/root/family']['methods']['P1']['conditions']['real']
    values=[p['seeds'][str(i)] for i in (1305,1306,1307)]
    lines.append(f'| P1 | {num(values[0])} | {num(values[1])} | {num(values[2])} | {num(stdev(values))} |')
    lines+=['','## Cổng nghiên cứu và checkpoint','',
            'P1 GNN2 vượt RF_full trên hai trục dev với CI dương. Bỏ cạnh chỉ làm giảm Hit@1 0,0027 và 0,0024, '
            'dưới một nửa mức tăng. Đối chứng này phù hợp với giá trị của đặc trưng sẵn có, gồm random walk, '
            'và phối hợp điểm. Kết quả chưa xác định riêng tỷ trọng do random walk so với telemetry và RF, '
            'và chưa chứng minh giá trị riêng của truyền tin.', '',
            '| Nhiệm vụ | Phương pháp | Seed | L / K / alpha | Temperature | Ngưỡng phát hành |',
            '|---|---|---:|---|---:|---:|']
    for task,d in freeze['pipeline'].items():
        hyper=' / '.join(str(d[k]) for k in ('L','K','alpha')) if 'L' in d else '—'
        lines.append(f"| {task} | {d.get('method',d.get('resolver'))} | {d.get('seed','—')} | {hyper} | "
                     f"{num(d['temperature'])} | {num(d['threshold'])} |")
    lines+=['','GNN1/GNN2 đã refit GATv2, MLP, RF và SVD trên 735 ca dev, cùng P1 học từ các nguồn OOF dev. '
            'Checkpoint được nạp lại và đối chiếu logit trên ba ca dev. GNN-P lưu điểm cắt max_z và calibrator. '
            'GNN0 lưu bảng tier cùng mã resolver được khóa theo hash. Toàn bộ RCAEval dùng cho development. '
            'Đánh giá bằng kiểm định chéo theo hệ thống (3 fold) và loại lỗi (11 fold).']
    return '\n'.join(lines)+'\n'


def main():
    lock()
    records=[base.report.payload(p) for p in sorted(OUT.glob('CAL-*.json'))]
    assert len(records)==126
    roles=base.report.payload(OUT/'ROLE_CALIBRATION.json')
    p={task:base.report.payload(OUT/f'REFIT-{task}.json') for task in ('fault','root','impact')}
    p['role']=roles['resolver']
    frozen=gat.rw.blind.read(RULE/'FROZEN_V2.json')
    resolver_files={k:v for k,v in frozen['files'].items() if k in (
        'scripts/name_v2_candidates.py','scripts/name_rule_v1.py','scripts/name_rule_v2_mapping.json',
        'scripts/name_v2_llm_prompt.txt')}
    assert len(resolver_files)==4 and all(gat.digest(k)==h for k,h in resolver_files.items())
    manifest_paths=[OUT/'GNN-fault.joblib',OUT/'GNN-root.joblib',OUT/'REFIT-impact.json',
                    OUT/'ROLE_CALIBRATION.json',*(Path(k) for k in resolver_files)]
    checkpoints={q.as_posix():gat.digest(q) for q in manifest_paths}
    freeze=dict(scope='All RCAEval cases used for development; system (3 folds) and fault type (11 folds)',
                independent_evaluation=dict(status='unavailable',outer_catalog_cases=735,overlap_with_refit=735),
                inputs_sha256={q.as_posix():gat.digest(q) for q in
                               (OUT/'PROMPT_C_INPUTS.sha256',base.OUT/'PROMPT_A_ARTIFACTS.sha256',
                                fusion.OUT/'PROMPT_B_ARTIFACTS.sha256')},
                pipeline=p,checkpoints=checkpoints,calibration_unit='case',fit_accuracy_target=.70,
                inference_code=Path('scripts/run_prompt_c.py').as_posix(),
                inference_code_sha256=gat.digest('scripts/run_prompt_c.py'))
    rows=records+roles['rows']
    b=base.report.payload(fusion.OUT/'PROMPT_B_RESULTS.json')
    summary=report(rows,b,freeze)
    with (OUT/'CHECKPOINTS.sha256').open('x',encoding='ascii',newline='\n') as f:
        for name,h in sorted(checkpoints.items()):
            f.write(f'{h}  {name}\n')
    base.write(OUT/'FREEZE.json',freeze)
    base.write(OUT/'CALIBRATION_RESULTS.json',dict(rows=[
        {k:v for k,v in r.items() if k not in ('fit_logits','fit_keys','provenance')} for r in rows]))
    with (OUT/'FINAL_RESULTS.md').open('x',encoding='utf-8',newline='\n') as f:
        f.write(summary)
    paths=sorted(OUT.iterdir())
    with (OUT/'PROMPT_C_ARTIFACTS.sha256').open('x',encoding='ascii',newline='\n') as f:
        for path in paths:
            f.write(f'{gat.digest(path)}  {path.as_posix()}\n')


if __name__=='__main__':
    main()
