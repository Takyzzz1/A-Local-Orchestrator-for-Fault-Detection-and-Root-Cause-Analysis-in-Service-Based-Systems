"""Run and summarize the locked Qwen sample without changing the historical run."""
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

OUT = Path("experiments/logrca-prompt-g2-20261210")
HISTORY = Path("experiments/logrca-prompt-g-20261210/QWEN_NARRATION.csv")
from logrca.local_llm import _generate, _stop_server, local_model_status
from logrca.prompt_g import narrate


def load(path):
    if not path.exists():
        return []
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def wilson(k,n):
    z=1.95996398454
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-half,center+half


def summary(records,selected):
    rows=[records[k] for k in selected if k in records]
    counts=Counter(r['status'] for r in rows)
    n=len(rows)
    json_errors=sum(r.get('detail')=='json_error' for r in rows)
    known_violations=counts['violation']-json_errors
    scored=counts['valid']+known_violations
    timings=[[float(r['seconds']) for r in rows if ('detail' in r)==is_new]
             for is_new in (False,True)]
    timing_text=' / '.join(f'{sum(x)/len(x):.2f} giây' if x else '—' for x in timings)
    lines=['# Qwen T3 — Mẫu development G3','',
           f'{n}/150 ca đã có nhật ký. Hợp lệ {counts["valid"]}, vi phạm {counts["violation"]}, lỗi runtime {counts["runtime_error"]}.',
           f'Lỗi JSON xác định được ở các lượt mới: {sum(r.get("detail")=="json_error" for r in rows)}. Các lượt lịch sử không có trường phân loại parse riêng.',
           f'Thời gian trung bình: {timing_text} (lịch sử / lượt mẫu mới; lượt đầu của mẫu mới có thể gồm dựng đầu vào).',
           'Cấu hình: Qwen local, mẫu cố định, chạy tuần tự và giữ nguyên cổng tài nguyên cùng giới hạn 384 token của Prompt G.']
    if n==150:
        def metric(label,k,total):
            if not total:
                return f'{label}: — (không có lượt chấm được).'
            lo,hi=wilson(k,total)
            return f'{label}: {k}/{total} ({k/total:.2%}), Wilson 95% [{lo:.2%}, {hi:.2%}].'
        lines+=['','Tỷ lệ vi phạm loại các lượt lỗi runtime và lỗi parse đã nhận diện. Nhật ký lịch sử gộp schema và nội dung trong cùng một nhãn, nên không phân giải hồi cứu được lỗi parse trong các lượt đó.',
                metric('Vi phạm trong phản hồi chấm được',known_violations,scored),
                metric('Lỗi runtime',counts['runtime_error'],n),
                metric('Rơi về mẫu cố định',counts['violation']+counts['runtime_error'],n),
                f'Lỗi parse JSON xác định được: {json_errors}. Các dòng lịch sử không tách loại lỗi parse.']
    else:
        lines+=['','Chưa có tỷ lệ cho toàn bộ mẫu.']
    p=OUT/'QWEN_SAMPLE_STATUS.md'
    tmp=p.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf8')
    tmp.replace(p)


def main():
    idfile=OUT/'QWEN_SAMPLE_IDS.csv'
    deadline=time.monotonic()+900
    while not idfile.with_suffix('.sha256').exists():
        if time.monotonic()>deadline:
            raise RuntimeError('Locked sample did not arrive')
        time.sleep(10)
    assert hashlib.sha256(idfile.read_bytes()).hexdigest()==idfile.with_suffix('.sha256').read_text().strip()
    ids=[r['case'] for r in load(idfile)]
    assert len(ids)==len(set(ids))==150
    output=OUT/'QWEN_SAMPLE_RUN.csv'
    records={}
    for row in load(HISTORY)+load(output):
        records.setdefault(row['case'],row)
    summary(records,ids)
    payload=json.loads((OUT/'QWEN_SAMPLE_PAYLOADS.json').read_text(encoding='utf8'))
    with output.open('a',newline='',encoding='utf8') as f:
        fields=('case','status','seconds','detail')
        writer=csv.DictWriter(f,fieldnames=fields)
        if f.tell()==0:
            writer.writeheader()
        try:
            for case in ids:
                if case in records:
                    continue
                state=local_model_status()
                if not state['available']:
                    print(state['reason'],flush=True)
                    break
                detail=''
                def generate(*args,**kwargs):
                    nonlocal detail
                    try:
                        return _generate(*args,**kwargs)
                    except json.JSONDecodeError:
                        detail='json_error'
                        raise
                    except (RuntimeError,OSError,ValueError,KeyError) as e:
                        detail=type(e).__name__
                        raise
                started=time.perf_counter()
                result=narrate(payload[case],generate)
                row=dict(case=case,status=result['status'],seconds=round(time.perf_counter()-started,3),detail=detail)
                writer.writerow(row)
                f.flush()
                records[case]=row
                summary(records,ids)
                if result['status']=='runtime_error':
                    print(f'Qwen runtime stopped at {case}: {detail}',flush=True)
                    break
        finally:
            _stop_server()


if __name__=='__main__':
    main()
