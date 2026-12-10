"""Offline diagnostics of G2 confidence cutoffs. No threshold is released."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT=Path('experiments/logrca-prompt-g2-20261210')


def read(name):
    with (OUT/name).open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))


def main():
    archived=read('T4A_ML.csv')
    inner=read('G3_INNER_THRESHOLDS.csv')
    vals=defaultdict(list)
    for r in archived:
        if r['mode']=='P1':
            vals[r['axis'],r['fold'],r['seed'],r['method']].append(r)
    output=[]
    for r in inner:
        key=tuple(r[k] for k in ('axis','fold','seed','method'))
        rows=vals[key]
        val_rate=np.mean([v['guess']==v['family'] for v in rows])
        output.append(dict(r,val_forced=val_rate,n_val=len(rows)))
    with (OUT/'G3_FOLD_SEED.csv').open('x',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
    lines=['# G3 – Phân tích sau đánh giá về ngưỡng T4a','',
           'Chỉ dùng phát lại đúng cấu hình G2. Logit suy ra từ xác suất của lượt lặp lại được đối chiếu qua confidence, nhãn dự đoán, nhiệt độ và ngưỡng với bảng G2. Không thay đổi quy tắc phát hành.','',
           '| Trục | Mô hình | Inner OOF bắt buộc | Val bắt buộc | Số lượt inner thấp hơn val | Gamma vô hạn |', '|---|---|---:|---:|---:|---:|']
    notes=[]
    for ax,(axis,title) in zip(axes,(('fault_type','Giữ riêng loại lỗi'),('system','Giữ riêng hệ thống'))):
        for method,color in [('LR','#176493'),('RF','#a54032')]:
            cuts=[r for r in output if r['axis']==axis and r['method']==method]
            a=np.array([float(r['inner_accuracy']) for r in cuts])
            b=np.array([float(r['val_forced']) for r in cuts])
            lines.append(f"| {title} | {method} | {a.mean():.2%} | {b.mean():.2%} | "
                         f"{int((a<b).sum())}/{len(cuts)} | {sum(np.isinf(float(r['gamma'])) for r in cuts)} |")
            rows=[r for r in archived if r['mode']=='P1' and r['axis']==axis and r['method']==method]
            confidence=np.array([float(r['confidence']) for r in rows])
            hit=np.array([r['guess']==r['family'] for r in rows])
            order=np.argsort(-confidence,kind='stable')
            end=np.r_[np.flatnonzero(np.diff(confidence[order])),len(order)-1]
            coverage=(end+1)/len(rows)
            accuracy=np.cumsum(hit[order])[end]/(end+1)
            ax.step(coverage,accuracy,where='post',color=color,label=method)
            selected=np.array([r['predicted']!='unknown' for r in rows])
            point=(selected.mean(),hit[selected].mean() if selected.any() else np.nan)
            ax.scatter(*point,color=color,marker='D',edgecolors='white',s=55,zorder=5)
            if (accuracy>=.7).any():
                attainable=coverage[accuracy>=.7].max()
                notes.append(f'- {axis}/{method}: coverage tối đa trên đường quét hồi cứu đạt ≥70% là {attainable:.2%}. Điểm G2: {point[0]:.2%} coverage.')
        ax.axhline(.7,linestyle='--',color='#606974',linewidth=1)
        ax.set(title=title,xlabel='Độ phủ',xlim=(0,1.01),ylim=(0,1.02))
        ax.legend(loc='lower left')
    axes[0].set_ylabel('Độ chính xác trên phần trả lời')
    fig.text(.5,.015,'Hình thoi: điểm vận hành G2 (ngưỡng theo fold–seed, có cổng T2)',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.055,1,1))
    fig.savefig(OUT/'G3_ACCURACY_COVERAGE.png',dpi=280,bbox_inches='tight')
    lines+=['','Bảng tính trung bình mỗi lượt fold–seed, cùng thước đo bắt buộc. '
            'G3_FOLD_SEED.csv ghi đầy đủ từng γ và độ phủ T2 ở fit. Ngưỡng vô hạn nghĩa là không có mức hợp lệ trên fit.',
            '', 'Đường quét val dùng một ngưỡng chung trên confidence và giữ cả lượt T2 từ chối để mô tả khả năng phân biệt của T4a. '
            'Hình thoi dùng đúng γ riêng từng fold–seed và cổng T2. Hai phép tính phục vụ chẩn đoán, nên hình thoi không nhất thiết nằm trên đường quét.','']
    lines+=notes
    lines+=['','Inner và outer có cấu trúc nhóm khác nhau. Chênh lệch inner–val và khoảng cách giữa điểm G2 với đường cong val cho thấy '
            'ngưỡng fit bảo thủ trong phép chấm này. Đây là quan sát sau khi xem kết quả. Nó chưa tách riêng được tác động của nhóm inner, '
            'nhãn vắng, kích thước phần học và hiệu chỉnh. Đề xuất thử inner CV khớp với trục bên ngoài trong một giao thức đăng ký mới. '
            'Giữ quyết định G2 và không dùng đường quét val để chọn ngưỡng.']
    (OUT/'G3_THRESHOLD_NOTE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
