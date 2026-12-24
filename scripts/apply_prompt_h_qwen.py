"""Insert the completed, locked Qwen sample into the Prompt H thesis source."""
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from run_qwen_g3_sample import HISTORY, OUT, load, summary, wilson


def main():
    ids_path=OUT/'QWEN_SAMPLE_IDS.csv'
    assert hashlib.sha256(ids_path.read_bytes()).hexdigest()==ids_path.with_suffix('.sha256').read_text().strip()
    ids=[r['case'] for r in load(ids_path)]
    records={}
    for row in load(HISTORY)+load(OUT/'QWEN_SAMPLE_RUN.csv'):
        records.setdefault(row['case'],row)
    if len(set(ids))!=150 or not all(i in records for i in ids):
        raise ValueError('Mẫu Qwen chưa đủ 150 ID đã chấm.')
    selected=[records[i] for i in ids]
    counts=Counter(r['status'] for r in selected)
    json_errors=sum(r.get('detail')=='json_error' for r in selected)
    violations=counts['violation']-json_errors
    scored=counts['valid']+violations

    def percentage(value):
        return f'{value:.2%}'.replace('.',',')

    def result(label,k,n):
        lo,hi=wilson(k,n)
        return f'{label}: {k}/{n}, {percentage(k/n)}, CI Wilson 95% [{percentage(lo)} đến {percentage(hi)}].'

    summary(records,ids)
    paragraph=(
        'Mẫu Qwen gồm 150 ca development thuộc nhánh T2 trả lời. Trong kiểm định chéo, '
        'tỷ lệ từ chối của T2 dưới 0,5% trên cả hai trục. Nhánh từ chối dùng mẫu cố định. '
        + result('Vi phạm trong phản hồi chấm được',violations,scored)+' '
        + result('Lỗi runtime',counts['runtime_error'],150)+' '
        + result('Rơi về mẫu cố định',counts['violation']+counts['runtime_error'],150)+' '
        + 'Các lượt lỗi runtime và parse đã nhận diện được tách khỏi mẫu số của tỷ lệ vi phạm. '
        'Nhật ký lịch sử gộp lỗi schema và nội dung, nên một số lỗi parse cũ không thể phân loại lại.'
    )
    manuscript=Path('docs/thesis_src/05_ch4.txt')
    text=manuscript.read_text(encoding='utf8')
    updated,count=re.subn(r'^@PENDING Tỷ lệ vi phạm Qwen.*$',lambda _:paragraph,text,flags=re.M)
    if count!=1:
        if paragraph not in text:
            raise ValueError('Không tìm thấy vị trí dành cho số liệu Qwen.')
    else:
        manuscript.write_text(updated,encoding='utf8')
    out=OUT/'H_QWEN_RESULTS.md'
    out.write_text('# Qwen T3 – Số liệu đưa vào đề án v5\n\n'+paragraph+'\n',encoding='utf8')


if __name__=='__main__':
    main()
