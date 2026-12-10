"""Summarize G2 metrics, case-cluster CIs and selected-label confusion matrices."""
from collections import Counter
from pathlib import Path
import csv
import json

import numpy as np

OUT=Path('experiments/logrca-prompt-g2-20261210')
OLD=Path('experiments/logrca-prompt-g-20261210/T4_PREDICTIONS.csv')
CLASSES=('cpu','memory','disk','delay','connection','application','unknown')


def load(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def estimate(rows):
    keys={}
    for r in rows:
        row=keys.setdefault(r['case'],np.zeros(4))
        accepted=r['predicted']!='unknown'
        row += (1, r['guess']==r['family'], accepted, accepted and r['predicted']==r['family'])
    a=np.asarray(list(keys.values()))
    rng=np.random.default_rng(1305)
    boots=a[rng.integers(len(a),size=(2000,len(a)))].sum(axis=1)
    def ratio(s):
        with np.errstate(divide='ignore',invalid='ignore'):
            return np.stack((s[...,1]/s[...,0],s[...,3]/s[...,2],s[...,2]/s[...,0]),axis=-1)
    point=ratio(a.sum(axis=0))
    sample=ratio(boots)
    cells=[]
    for x,b in zip(point,sample.T):
        if np.isfinite(x):
            lower,upper=np.quantile(b[np.isfinite(b)],[.025,.975])
            cells.append(f'{x:.2%} [{lower:.2%}, {upper:.2%}]')
        else:
            cells.append('—')
    return cells,point,len(a)


def main():
    original=load(OLD)
    fits=load(OUT/'T4A_ML.csv')
    d=json.loads((OUT/'CHANNEL_AUDIT.json').read_text())
    lines=['# Prompt G2 – T4a có giám sát','', 'Development – kiểm định chéo. Đăng ký trước ở commit 72eca7d. Giữ FREEZE v1.','',
           '## Kiểm kê kênh', '',
           'Mỗi ô là số ca có kênh hữu hạn tại gốc / số ca của nhóm. Danh sách mã metric nguyên gốc, ánh xạ G và G2, số ca có cột và số ca có đủ thời điểm nằm trong METRIC_INVENTORY.csv.','',
           '| RE | Hệ thống | n | CPU | Bộ nhớ | Đĩa | Độ trễ | Kết nối proxy | Ứng dụng |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for dataset,system,n,available,capped in d['availability']:
        counts=' | '.join(str(available.get(k,0)) for k in CLASSES[:-1])
        lines.append(f'| {dataset} | {system} | {n} | {counts} |')
    totals=Counter()
    for _,_,pred,n in d['wins']:
        totals[pred]+=n
    lines+=['',f'Trên 735 gốc oracle duy nhất, luật bắt buộc chọn: {dict(totals)}.',
        'Trong ma trận lịch sử fault_type/oracle, CPU bị đoán thành bộ nhớ 633/882 lượt, đĩa và ứng dụng không được chọn, kết nối được chọn 9 lần nhưng đều sai. “Cột bằng 0” chỉ đúng cho phần trả lời qua cổng hoặc một số cột, không đúng cho mọi ma trận bắt buộc.',
        'Bộ nhớ chạm z=30 trong 474/735 ca, độ trễ trong 599/735 ca. Một số nhóm có nhiều chuỗi metric hơn, trong khi kênh chỉ giữ max và cắt trần. Thứ tự giải hòa còn ưu tiên CPU rồi bộ nhớ. Chưa xác nhận bộ nhớ tăng đơn điệu là nguyên nhân chung.',
        'Không phát hiện lỗi thứ tự channel. Ánh xạ kiểu substring ở luật cũ làm token drop/error đi vào kênh lỗi chung trước khi xét kênh mạng, còn network/socket/bandwidth là proxy gộp. G2 tách các token kết nối ở bộ đặc trưng mới, không thay đổi kết quả luật lịch sử.',
        'RE2 có logts theo dịch vụ và mã template nhưng thiếu severity trong các cột đếm. RE3 có timestamp ns, container_name và message để đếm nhóm log lỗi, chỉ dùng số lượt và số template chuẩn hóa. RE1 giữ thiếu log.','',
        '## Accuracy, coverage và CI 95% bootstrap theo ID','',
        '| Trục | Gốc | Mô hình | ID | Accuracy bắt buộc | Accuracy chọn lọc | Coverage |','|---|---|---|---:|---:|---:|---:|']
    matrices=[]
    metrics={}
    for axis in ('fault_type','system'):
        for mode in ('oracle','P1'):
            for m in ('rule','LR','RF'):
                source=original if m=='rule' else fits
                rows=[r for r in source if r['axis']==axis and r['mode']==mode and r.get('method','rule')==m]
                stats,point,n=estimate(rows)
                metrics[axis,mode,m]=point
                lines.append(f'| {axis} | {mode} | {m} | {n} | '+ ' | '.join(stats)+' |')
                for column in ('guess','predicted'):
                    count=Counter((r['family'],r[column]) for r in rows)
                    matrices+=['',f'### {axis} / {mode} / {m} / {column}','',
                               '| Nhãn thật | '+' | '.join(CLASSES)+' |','|---|'+'---:|'*len(CLASSES)]
                    for f in CLASSES[:-1]:
                        matrices.append('| '+f+' | '+' | '.join(str(count[f,p]) for p in CLASSES)+' |')
    candidates=[m for m in ('LR','RF') if all(metrics[a,'P1',m][1]>=.70 and metrics[a,'P1',m][2]>=.30 for a in ('fault_type','system'))]
    lines+=['','## Quyết định phát hành','',
            ('Qua cổng: '+', '.join(candidates)+'.' if candidates else
             'Không ứng viên nào đạt đồng thời accuracy chọn lọc ≥ 70% và coverage ≥ 30% trên hai trục với gốc P1. Workbench dùng hướng điều tra chung.'),'',
            '## Ma trận nhầm lẫn','', 'Hàng là nhãn thật. Guess là dự đoán bắt buộc. Predicted là dự đoán sau từ chối.']+matrices
    (OUT/'G2_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('\n'.join(lines[:35]))


if __name__=='__main__':
    main()

