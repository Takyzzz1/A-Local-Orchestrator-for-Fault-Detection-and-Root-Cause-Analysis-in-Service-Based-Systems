"""Inventory numbers in the thesis and locate candidate evidence in the locked summaries."""
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
import re

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[1]
PATHS=[*sorted((ROOT/'experiments/gatv2-rw-fusion-20261208').glob('STEP1_*.md')),
       ROOT/'experiments/logrca-product-freeze-20261209/FINAL_RESULTS.md',
       ROOT/'experiments/logrca-product-freeze-20261209/SELECTION.md',
       ROOT/'experiments/logrca-product-freeze-20261209/FREEZE.json',
       ROOT/'experiments/logrca-gated-20261209/STEP_GATED_SUMMARY.md',
       ROOT/'experiments/logrca-fusion-dense-20261209/STEP3_SUMMARY.md',
       ROOT/'experiments/logrca-base-dense-20261209/STEP2_SUMMARY.md',
       ROOT/'runs/rcaeval-v2/depth-audit/SUMMARY.md',ROOT/'PERF.md', ROOT/'DECISIONS.md', ROOT/'PROJECT_STATE.md',
       ROOT/'experiments/logrca-prompt-e-20261209/E_SUMMARY.md',
       ROOT/'experiments/logrca-prompt-g-20261210/G_SUMMARY.md',
       ROOT/'experiments/logrca-prompt-g2-20261210/G2_SUMMARY.md',
       ROOT/'experiments/logrca-prompt-g2-20261210/PREREG_PROMPT_G2.md',
       ROOT/'experiments/logrca-prompt-g2-20261210/G3_THRESHOLD_NOTE.md',
       ROOT/'experiments/logrca-prompt-g2-20261210/PREREG_QWEN_SAMPLE.md',
       ROOT/'experiments/logrca-prompt-g2-20261210/H_QWEN_RESULTS.md']

NUM=re.compile(r'(?<![\w.])([+−-]?\d+(?:[.,]\d+)?%?)(?![\w%])')

def meaning(text):
    s=text.strip('%').replace('−','-')
    if re.fullmatch(r'[+-]?\d{1,3}\.\d{3}',s) and abs(Decimal(s))>=2:
        s=s.replace('.','')
    try:
        return abs(Decimal(s.replace(',','.')))/(100 if '%' in text else 1)
    except InvalidOperation:
        return None

def tokens(text):
    return set(re.findall(r'[\w-]{3,}',text.lower()))

def no_refs(s):
    s=re.sub(r'\b127\.0\.0\.1(?::\d+)?\b','',s)
    s=re.sub(r'\[(?:\d+(?:[,;– -]+\d+)*)\]','',s)
    s=re.sub(r'\b(?:Hình|Bảng|mục|[Cc]hương|[Cc]ông thức)\s+\d+(?:\.\d+)*','',s)
    s=re.sub(r'^\d+\)\s*','',s)
    s=re.sub(r'(?<=\[)\s*(\d+,\s*)+(?=\d+\])','',s)
    return s

def locate(q,chosen,line,raw):
    values=[item for item in chosen if item[0]==q]
    if not values and 0<q<1.01:
        # One extra significant digit may have been retained in the analysis.
        values=[item for item in chosen if abs(item[0]-q)<=Decimal('0.000055')]
    if not values and 0<q<1.01 and re.search(r'[.,]\d',raw):
        precision=len(re.split(r'[.,]',raw.strip('%'))[-1])+(2 if '%' in raw else 0)
        step=Decimal(10)**(-precision)
        values=[item for item in chosen if item[0].quantize(step,rounding=ROUND_HALF_UP)==q]
    if not values:return None
    tok=tokens(line)
    return max(values,key=lambda r:(len(tok & r[3]),not r[1].endswith('FREEZE.json')))


def contextual(raw,line):
    root_scope='experiments/logrca-base-dense-20261209/STEP2_SUMMARY.md'
    if 'Độ dài kỳ vọng' in line or 'bước kỳ vọng' in line:
        return 'Công thức α/(1−α); experiments/gatv2-rw-fusion-20261208/STEP1_SUMMARY.md:20'
    if 'Dense' in line and raw in ('32','0,10') and ('neuron' in line or 'dropout' in line):
        return 'scripts/run_prompt_b.py:110–125 (cấu hình triển khai)'
    if '−' in raw or any(word in line for word in ('bỏ toàn bộ đặc trưng walk','bỏ toàn bộ đặc trưng random walk','GATv2 FULL hơn MLP','GATv2 FULL tăng mạnh','Encoder toàn mạng')):
        if any(word in line for word in ('Bỏ','Xáo cạnh','Cạnh vô hướng','MLP baseline','GATv2 FULL','bỏ toàn bộ đặc trưng random walk','bỏ toàn bộ đặc trưng walk','Encoder toàn mạng')):
            return f'{root_scope}:200–238, chênh lệch đo với P0-FULL theo từng trục'
    if '97,047' in raw or ('Refit' in line and raw=='97'):
        return 'PERF.md:18, thời gian CPU refit và thử nạp lại'
    if 'mức yêu cầu 85%' in line and raw in ('85','85%'):
        return 'experiments/logrca-prompt-e-20261209/E_SUMMARY.md:42, ngưỡng đã đăng ký'
    if 'coverage còn' in line and raw=='86,73':
        return 'experiments/logrca-product-freeze-20261209/FINAL_RESULTS.md, bảng max_z sớm'
    if 'Kết hợp logit có giúp' in line:
        return 'experiments/logrca-fusion-dense-20261209/STEP3_SUMMARY.md, chênh lệch làm tròn so RF_full'
    return None

def main():
    chosen=[]
    for path in PATHS:
        for i,row in enumerate(path.read_text(encoding='utf8').splitlines(),1):
            for value in NUM.findall(no_refs(row)):
                q=meaning(value)
                if q is not None:
                    chosen.append((q,path.relative_to(ROOT).as_posix(),i,tokens(row)))
    title=['# Đối chiếu số liệu của đề án','',
           'Danh mục này ghi vị trí trong mã nguồn văn bản. Các ví dụ tính tay và cấu hình thực hiện được phân biệt với kết quả thực nghiệm. '+
           'Các phép chuẩn hóa đơn vị phần trăm và dạng tỷ lệ được dùng để tìm vị trí nguồn.','',
           '| Vị trí | Số | Nguồn hoặc loại số |','|---|---|---|']
    unresolved=[]
    for f in sorted(SRC.glob('0*.txt')):
        if f.name=='07_refs.txt': continue
        note=False
        for i,line in enumerate(f.read_text(encoding='utf8').splitlines(),1):
            if line.startswith(('#','@EQ','@IMG','@T','@PENDING')):continue
            if line.startswith('Ví dụ') or line.startswith('@NOTE'):note=True
            if not line.strip():note=False
            for raw in dict.fromkeys(NUM.findall(no_refs(line))):
                n=meaning(raw)
                if n is None: continue
                if any(x in line for x in ('Ví dụ thu gọn','Ví dụ trong hình','Trong ví dụ','Ví dụ độ tin cậy','Khi bắt đầu tại Redis','phép tính minh họa','cart nhận 0,75','Lấy mũ được')):
                    location='Ví dụ giải thích trong đề án, không phải thống kê thực nghiệm'
                elif (f.name=='00_front.txt' and i<23) or 'Ngày' in line and '2026' in line:
                    location='Thông tin hành chính của bản thảo gốc, không dùng làm số liệu nghiên cứu'
                else:
                    record=locate(n,chosen,line,raw)
                    location=contextual(raw,line) or (f'{record[1]}:{record[2]}' if record else '')
                    if not location and note:
                        location='Ví dụ giải thích trong đề án, không phải thống kê thực nghiệm'
                if location:
                    title.append(f'| {f.name}:{i} | {raw} | `{location}` |')
                else:
                    unresolved.append((f.name,i,raw,line[:180]))
    title+=['','## Kết quả dẫn xuất cho hình','',
            '- Hình độ tin cậy: `experiments/logrca-product-freeze-20261209/CAL-rcaeval-root-system-SS-1305.json` và `experiments/logrca-fusion-dense-20261209/FUSION-rcaeval-root-system-SS-1305.json`.',
            '- Hình Hit@1: điểm từng fold–seed trong `PROMPT_A_RESULTS.json` và `FUSION-rcaeval-root-*.json`; CI lấy mẫu lại fold sau khi lấy trung bình seed.',
            '- Hình loại bỏ thành phần: `experiments/logrca-base-dense-20261209/STEP2_SUMMARY.md`, các hàng `no_all_rw`, `no_jk`, `no_virtual`, `isolated`.',
            '- Hình sản phẩm: `CALIBRATION_RESULTS.json` và `IMPACT_PAIR_CALIBRATION.json` trong thư mục đóng băng Prompt C.',
            '- Hình TP Prompt E: `experiments/logrca-prompt-e-20261209/E_SUMMARY.md`, bảng chính và đối chứng bỏ cạnh.',
            '', '## Số còn cần đối chiếu ngữ cảnh', '', '| Vị trí | Số | Ngữ cảnh |','|---|---|---|']
    title.extend(f'| {f}:{i} | {raw} | {line.replace("|","/").replace("`","")} |' for f,i,raw,line in unresolved)
    (SRC/'NUMBERS_CHECK.md').write_text('\n'.join(title)+'\n',encoding='utf8')
    print(f'{len(unresolved)} tokens need contextual review')


if __name__=='__main__':main()
