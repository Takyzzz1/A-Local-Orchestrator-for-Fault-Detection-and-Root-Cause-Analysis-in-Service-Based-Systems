from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
src = root / 'docs/app/screenshots'
out = src / 'composites'
imgdir = root / 'docs/thesis_src/img'
out.mkdir(parents=True, exist_ok=True)
imgdir.mkdir(parents=True, exist_ok=True)
W = 3200
BG = '#f4f6f8'
INK = '#1d2b36'
ACCENT = '#dce8ef'
font_path = r'C:\Windows\Fonts\segoeui.ttf'
font_bold_path = r'C:\Windows\Fonts\segoeuib.ttf'
font = ImageFont.truetype(font_path, 40)
font_small = ImageFont.truetype(font_path, 32)
font_bold = ImageFont.truetype(font_bold_path, 44)

def load(name):
    return Image.open(src / name).convert('RGB')

def label(text, width=W, height=92):
    im = Image.new('RGB', (width, height), ACCENT)
    d = ImageDraw.Draw(im)
    d.text((36, 18), text, fill=INK, font=font_bold)
    return im

def fit(im, width):
    h = round(im.height * width / im.width)
    return im.resize((width, h), Image.Resampling.LANCZOS)

def stack(items, path):
    # items are (title, Image)
    blocks=[]
    for title, im in items:
        head=label(title)
        fitted=fit(im, W)
        blocks.extend([head, fitted])
    canvas=Image.new('RGB', (W, sum(x.height for x in blocks)), BG)
    y=0
    for block in blocks:
        canvas.paste(block, (0,y)); y += block.height
    canvas.save(path, format='PNG', optimize=True)

def paired_row(left_title, left, right_title, right):
    half=W//2
    a=fit(left, half); b=fit(right, half)
    h=max(a.height,b.height)
    row=Image.new('RGB',(W,h),BG)
    row.paste(a,(0,0)); row.paste(b,(half,0))
    # short split labels are placed in distinct caption bands outside the screenshot area
    cap=Image.new('RGB',(W,84),ACCENT)
    d=ImageDraw.Draw(cap)
    d.text((28,16),left_title,fill=INK,font=font_small)
    d.text((half+28,16),right_title,fill=INK,font=font_small)
    return cap,row

# Figure 4.9: overview and validated real RE2 input, paired to fit a thesis page.
cap,row=paired_row('A · Tổng quan · demo minh họa giao diện',load('overview__demo.png'),
                   'B · Nạp và kiểm tra đầu vào · ca RE2-OB re2ob_checkoutservice_cpu_1',
                   load('input-parsed__re2ob_checkoutservice_cpu_1.png'))
canvas=Image.new('RGB',(W,cap.height+row.height),BG)
canvas.paste(cap,(0,0)); canvas.paste(row,(0,cap.height))
canvas.save(out/'fig_4_9_overview_input.png',format='PNG',optimize=True)

# Figure 4.10: graph views and the actual candidate confidence/source contributions.
rowcap1,row1=paired_row('A · DKG 2D · dữ liệu demo',load('dkg-2d__demo.png'),
                        'B · DKG 3D · dữ liệu demo',load('dkg-3d__demo.png'))
rowcap2,row2=paired_row('C · Ứng viên gốc và độ tin cậy · development 223aedca59a40f525a41e85f',
                        load('t1-t2-confidence__223aedca59a40f525a41e85f.png'),
                        'D · Đóng góp từng nguồn P1 · cùng ca development',
                        load('p1-source-points__223aedca59a40f525a41e85f.png'))
canvas=Image.new('RGB',(W,rowcap1.height+row1.height+rowcap2.height+row2.height),BG)
y=0
for part in (rowcap1,row1,rowcap2,row2): canvas.paste(part,(0,y)); y+=part.height
canvas.save(out/'fig_4_10_graph_and_diagnosis.png',format='PNG',optimize=True)

# Figure 4.11: impact paths and T4/T3 are explicitly illustrative synthetic-demo output.
stack([
 ('A · TP và đường gọi mô tả · dữ liệu demo checkout mô phỏng',load('tp-paths__demo.png')),
 ('B · Gợi ý T4 và diễn giải T3 thăm dò · cùng dữ liệu demo mô phỏng',load('t4-t3-explanation__demo.png')),
],out/'fig_4_11_impact_recommendation.png')

# Figure 4.12: synthetic demo for raw trace/span/log views and a recorded development abstention.
cap1,row1=paired_row('A · Trace · dữ liệu demo minh họa giao diện',load('trace-span-log__demo.png'),'B · Spans · dữ liệu demo minh họa giao diện',load('spans__demo.png'))
cap2,row2=paired_row('C · Logs · dữ liệu demo minh họa giao diện',load('logs__demo.png'),'D · Từ chối / degraded · development replay',load('abstain__development-replay.png'))
canvas=Image.new('RGB',(W,cap1.height+row1.height+cap2.height+row2.height),BG)
y=0
for part in (cap1,row1,cap2,row2): canvas.paste(part,(0,y)); y+=part.height
canvas.save(out/'fig_4_12_telemetry_abstain.png',format='PNG',optimize=True)

for p in out.glob('fig_4_*.png'):
    target=imgdir/p.name
    target.write_bytes(p.read_bytes())
    with Image.open(p) as im:
        print(p.name, im.size, f'{p.stat().st_size/1024/1024:.2f} MiB', '->', target)
