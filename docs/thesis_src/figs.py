import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
import json
import re
import numpy as np

plt.rcParams['font.family'] = 'DejaVu Serif'

def box(ax, x, y, w, h, text, fc, ec='#1F3864', fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1.3))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', wrap=True)

def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=14, lw=1.3, color='#404040'))

# Figure: proposed architecture
fig, ax = plt.subplots(figsize=(12, 7.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 7.2); ax.axis('off')
box(ax, 0.2, 5.9, 2.1, 0.9, 'JSON snapshot\n(thực thể, quan hệ,\ntelemetry, cutoff)', '#F2F2F2')
box(ax, 2.8, 5.9, 2.3, 0.9, 'Tiền xử lý\nlọc theo thời điểm cắt\nkiểm tra hợp đồng', '#F2F2F2')
box(ax, 5.6, 5.9, 2.4, 0.9, 'Đồ thị tri thức động\n(DKG) có bằng chứng', '#DEEBF7', bold=True)
box(ax, 8.5, 5.9, 3.3, 0.9, 'Bước 0: đo độ sâu cần thiết\n(khoảng cách gốc–nạn nhân)\nkết quả: K* = 2', '#FFF2CC')
arrow(ax, 2.3, 6.35, 2.8, 6.35); arrow(ax, 5.1, 6.35, 5.6, 6.35); arrow(ax, 8.0, 6.35, 8.5, 6.35)
# features
box(ax, 0.2, 4.0, 3.6, 1.3, 'ĐẶC TRƯNG ĐẦU VÀO\n• Telemetry + chỉ báo thiếu\n• RWPE (k = 1…16)\n• PPR theo ứng viên, 2 chiều', '#E2F0D9')
box(ax, 4.3, 4.0, 3.6, 1.3, 'RANDOM WALK ĐỦ SÂU\n• Thêm cạnh ngược, không dừng ở nút cụt\n• Cửa sổ ±K, K ∈ {2, 3, 4}\n• Token = bậc + mức bất thường', '#E2F0D9')
arrow(ax, 6.8, 5.9, 6.1, 5.3); arrow(ax, 10.1, 5.9, 7.0, 5.3); arrow(ax, 4.3, 4.65, 3.8, 4.65)
# encoder row: MLP baseline + GATv2 FULL
box(ax, 0.2, 2.3, 3.6, 1.2, 'MLP BASELINE\n2 lớp ẩn, cùng đặc trưng nút\nkhông truyền tin qua cạnh', '#EDEDED', bold=True, fs=10)
box(ax, 4.1, 2.3, 7.7, 1.2, 'GATv2 FULL (cùng kiến trúc cho mọi nhiệm vụ)\nCạnh có hướng nhiều loại  •  Residual + LayerNorm  •  Jumping Knowledge  •  Nút ảo', '#BDD7EE', bold=True, fs=10)
arrow(ax, 2.0, 4.0, 2.0, 3.5); arrow(ax, 6.1, 4.0, 7.0, 3.5); arrow(ax, 2.0, 4.0, 6.0, 3.5)
# heads (logit OOF)
heads = ['T0\nvai trò', 'T1\nphát hiện lỗi', 'T2\nxếp hạng gốc', 'TP\nảnh hưởng']
for i, h in enumerate(heads):
    x = 0.4 + i * 2.25
    box(ax, x, 1.15, 2.0, 0.8, h + '\n(logit OOF)', '#FBE5D6')
    arrow(ax, x + 1.0, 2.3, x + 1.0, 1.95)
box(ax, 9.5, 1.15, 2.3, 0.8, 'Mốc tham chiếu\nRF, max_z, luật', '#EDEDED')
box(ax, 0.4, 0.1, 11.4, 0.7, 'KẾT HỢP LOGIT:  P1 cộng có trọng số (CHÍNH – sản phẩm)  |  P3 Late Fusion mạng Dense (so sánh)  |  P0, P3-GATv2  |  P2 (bị chặn)', '#FFE699', bold=True, fs=10)
for i in range(4):
    arrow(ax, 1.4 + i * 2.25, 1.15, 1.4 + i * 2.25, 0.8)
arrow(ax, 10.65, 1.15, 10.65, 0.8)
plt.tight_layout(); plt.savefig('img/kien_truc_de_xuat.png', dpi=200); plt.close()

# Figure: walk before/after
import networkx as nx
G = nx.DiGraph([('gateway', 'frontend'), ('frontend', 'cart'), ('frontend', 'catalog'), ('cart', 'redis'), ('catalog', 'db'), ('frontend', 'checkout'), ('checkout', 'payment'), ('checkout', 'cart')])
pos = {'gateway': (0, 1), 'frontend': (1, 1), 'cart': (2, 1.6), 'catalog': (2, 0.4), 'redis': (3, 1.6), 'db': (3, 0.4), 'checkout': (2, 1), 'payment': (3, 1)}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, title, walk, extra in [
    (axes[0], 'TRƯỚC: walk dừng ở nút cụt (thực tế 3 bước)', ['gateway', 'frontend', 'cart', 'redis'], []),
    (axes[1], 'SAU: thêm cạnh ngược, walk đi tiếp (đủ sâu)', ['gateway', 'frontend', 'cart', 'redis', 'cart', 'checkout', 'payment', 'checkout', 'frontend', 'catalog', 'db'], [('redis', 'cart'), ('cart', 'checkout'), ('payment', 'checkout'), ('checkout', 'frontend'), ('db', 'catalog')]),
]:
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#BBBBBB', arrows=True, arrowsize=12, node_size=1500)
    wedges = list(zip(walk[:-1], walk[1:]))
    H = nx.DiGraph(wedges)
    nx.draw_networkx_edges(H, pos, ax=ax, edge_color='#C00000', width=2.4, arrows=True, arrowsize=16, node_size=1500, connectionstyle='arc3,rad=0.15')
    colors = ['#F4B183' if n in walk else '#DEEBF7' for n in G.nodes]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=1500, edgecolors='#1F3864')
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
    if title.startswith('TRƯỚC'):
        ax.text(3, 2.0, 'redis không có cạnh ra\n→ walk dừng', ha='center', fontsize=9, color='#C00000')
    ax.set_title(title, fontsize=11, weight='bold'); ax.axis('off'); ax.set_ylim(0, 2.3); ax.set_xlim(-0.4, 3.5)
plt.tight_layout(); plt.savefig('img/walk_truoc_sau.png', dpi=200); plt.close()

# Figure: P1 vs P3-Dense
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
for ax in axes: ax.set_xlim(0, 6.5); ax.set_ylim(0, 4.4); ax.axis('off')
srcs = [('MLP', '#EDEDED'), ('GATv2 FULL', '#BDD7EE'), ('RF / max_z', '#E2F0D9')]
ax = axes[0]; ax.set_title('P1 – cộng logit có trọng số (chính)', fontsize=12, weight='bold')
for i, (n, c) in enumerate(srcs):
    y = 3.2 - i * 1.1
    box(ax, 0.1, y, 1.6, 0.7, n + '\n(logit OOF)', c, fs=9)
    box(ax, 2.0, y, 1.3, 0.7, 'chuẩn hóa\ntheo ca', '#F2F2F2', fs=9)
    arrow(ax, 1.7, y + 0.35, 2.0, y + 0.35)
    ax.text(3.45, y + 0.35, f'× w{i+1}', fontsize=11, va='center', weight='bold')
    arrow(ax, 3.95, y + 0.35, 4.6, 2.25)
box(ax, 4.6, 1.85, 0.8, 0.8, 'Σ', '#FFE699', fs=14, bold=True)
box(ax, 5.55, 1.75, 0.9, 1.0, 'kết quả\ncuối', '#DEEBF7', fs=9, bold=True)
arrow(ax, 5.4, 2.25, 5.55, 2.25)
ax = axes[1]; ax.set_title('P3 – Late Fusion mạng Dense (so sánh)', fontsize=12, weight='bold')
for i, (n, c) in enumerate(srcs):
    y = 3.2 - i * 1.1
    box(ax, 0.1, y, 1.6, 0.7, n + '\n(logit OOF)', c, fs=9)
    arrow(ax, 1.7, y + 0.35, 2.3, 2.25)
box(ax, 2.3, 1.75, 1.0, 1.0, 'ghép\n[ ‖ ‖ ]', '#F2F2F2', fs=10)
box(ax, 3.6, 1.55, 1.3, 1.4, 'Dense\n1 lớp ẩn\nReLU', '#FFE699', fs=10, bold=True)
box(ax, 5.25, 1.75, 1.2, 1.0, 'head riêng\nmỗi nhiệm vụ', '#DEEBF7', fs=9, bold=True)
arrow(ax, 3.3, 2.25, 3.6, 2.25); arrow(ax, 4.9, 2.25, 5.25, 2.25)
plt.tight_layout(); plt.savefig('img/p1_minh_hoa.png', dpi=200); plt.close()

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT/'experiments'
A = EXP/'logrca-base-dense-20261209'
B = EXP/'logrca-fusion-dense-20261209'
C = EXP/'logrca-product-freeze-20261209'
RED, ORANGE, BLUE, GRAY = '#B42327', '#F6AC60', '#7CB3DB', '#CCD2D7'
def read(p): return json.loads(p.read_bytes())
def save(fig, name):
    fig.tight_layout(pad=1.4)
    fig.savefig(f'img/{name}.png', dpi=300, facecolor='white')
    plt.close(fig)

def chain(name,title,items,aside=None):
    fig,ax=plt.subplots(figsize=(8,2.65 if aside else 2.3))
    ax.set(xlim=(0,8),ylim=(0,3)); ax.axis('off'); ax.set_title(title,fontsize=14,pad=8)
    w=7.8/len(items)
    for i,(label,fill) in enumerate(items):
        x=.1+w*i
        box(ax,x,1.1,w-.21,1.13,label,fill,fs=11)
        if i+1<len(items): arrow(ax,x+w-.21,1.66,x+w,1.66)
    if aside: ax.text(.1,.58,aside,fontsize=10,va='center',wrap=True)
    save(fig,name)

def graph(ax, mass=None, late=False):
    cols={'redis':RED,'cart':ORANGE,'frontend':ORANGE,'payment':GRAY}
    ax.axis('off')
    for a,b in G.edges:
        ax.annotate('', xy=pos[b],xytext=pos[a],arrowprops=dict(arrowstyle='-|>',color='#617788',lw=1.45,shrinkA=18,shrinkB=19))
    if late:
        ax.annotate('',xy=pos['db'],xytext=pos['cart'],arrowprops=dict(arrowstyle='-|>',color='#9CA6AE',ls='--',shrinkA=17,shrinkB=17))
    for i,n in enumerate(G.nodes):
        x,y=pos[n]
        ax.scatter(x,y,s=490,facecolor=cols.get(n,BLUE),edgecolor='white',linewidth=1.0,zorder=5,
                   alpha=1 if mass is None else .30+.70*min(1,np.sqrt(mass[i])))
        tx=n+(f'  {mass[i]:.3f}' if mass is not None else '')
        ax.text(x,y-.17,tx,ha='center',va='top',fontsize=10.5)
    ax.set(xlim=(-.38,3.45),ylim=(.01,1.95))

fig,(a,b)=plt.subplots(1,2,figsize=(8,3.8),gridspec_kw={'width_ratios':[1,2]})
a.set(xlim=(0,3),ylim=(0,4)); a.axis('off')
for i,(k,v) in enumerate([('Metric','Redis tăng độ trễ'),('Log','cart báo timeout'),('Trace','cart gọi Redis')]):
    box(a,.1,2.8-i*.9,2.75,.55,k+'  ·  '+v,[RED,ORANGE,BLUE][i],fs=10)
a.text(.1,.45,'Cutoff cấu trúc: trước inject',fontsize=10)
graph(b,late=True); b.set_title('Cạnh đứt nét: phát sinh sau cutoff',fontsize=11)
save(fig,'dkg_cutoff')

chain('mlp','MLP theo từng nút', [('cart\ntelemetry · RWPE · PPR',ORANGE),('16 neuron\nELU + LayerNorm',BLUE),('16 neuron\nELU + LayerNorm',BLUE),('Logit cart\nchuyển sang bộ kết hợp',GRAY)],
      'Các vector của Redis và frontend đi qua cùng mạng trên các lượt riêng.')

fig,ax=plt.subplots(figsize=(8,3));ax.set(xlim=(0,8),ylim=(0,3.3));ax.axis('off')
box(ax,.1,1.95,2.0,.70,'Redis · e = ln(3)\ngiá trị gửi 2',RED,fs=11)
box(ax,.1,.65,2.0,.70,'frontend · e = 0\ngiá trị gửi 0',ORANGE,fs=11)
box(ax,3.25,1.3,1.8,.8,'cart\nsoftmax theo cạnh đến',ORANGE,fs=11)
for yy,alpha,label in [(2.3,3.4,'0,75'),(1.0,1.1,'0,25')]:
    ax.add_patch(FancyArrowPatch((2.12,yy),(3.22,1.7),arrowstyle='-|>',mutation_scale=15,lw=alpha,color='#355671'))
    ax.text(2.52,yy,label,fontsize=11)
arrow(ax,5.05,1.7,5.65,1.7)
box(ax,5.68,1.25,2.15,.9,'0,75 × 2 + 0,25 × 0\n= 1,5',BLUE,fs=11)
ax.text(.15,.17,'Minh họa một đầu chú ý. Độ dày mũi tên biểu diễn trọng số.',fontsize=10.5)
save(fig,'attention')

fig,axs=plt.subplots(1,2,figsize=(8,2.75),sharey=True)
for i,(ax,title,values) in enumerate(zip(axs,('GAT: thứ tự tĩnh','GATv2: có thể đổi thứ tự'),([.75,.70],[.75,.30]))):
    x=np.arange(2); ax.bar(x-.17,values,.34,color=RED,label='Redis'); ax.bar(x+.17,1-np.array(values),.34,color=ORANGE,label='frontend')
    ax.set_xticks(x,['cart','checkout']);ax.set_ylim(0,1);ax.set_title(title,fontsize=12)
axs[0].set_ylabel('Trọng số minh họa');axs[1].legend(fontsize=9)
save(fig,'gat_dynamic')

chain('full','Một lớp cập nhật cart trong GATv2 FULL', [('Cạnh gọi / bị gọi\n+ hai cạnh nút ảo',BLUE),('GATv2\nELU trên thông điệp',ORANGE),('Cộng trạng thái cart\nrồi LayerNorm',ORANGE),('Ghép trạng thái L lớp\nchiếu JK',BLUE)],
      'Nút ảo tham gia truyền tin như nút thật, sau đó bị loại khỏi đầu ra dịch vụ.')

import sys
sys.path.insert(0,str(ROOT/'scripts'))
from rw_features import ppr, rwpe
ids=list(G.nodes);edges=[(ids.index(a),ids.index(b)) for a,b in G.edges]
fig,ax=plt.subplots(figsize=(8,3.2)); graph(ax,ppr(len(ids),edges,.15)[ids.index('redis')]);ax.set_title('Tô độ đậm theo khối lượng PPR từ Redis',fontsize=13)
save(fig,'ppr')

p=rwpe(len(ids),edges)
fig,axes=plt.subplots(2,1,figsize=(8,3.95),sharex=True,sharey=True)
for j,ax in enumerate(axes):
    ax.set_title(('Chiều gọi','Hai chiều, trọng số bằng nhau')[j],fontsize=12)
    for n,col in [('frontend',BLUE),('cart',ORANGE),('redis',RED)]:
        ax.plot(range(1,17),p[ids.index(n),j*16:(j+1)*16],marker='.',color=col,label=n)
    ax.set_ylabel('Xác suất');ax.grid(alpha=.25)
axes[-1].legend(ncol=3,fontsize=9);axes[-1].set_xlabel('Số bước k')
save(fig,'rwpe')

raw=np.array([[3,8,9,5],[3,4,3,3],[1,8,3,3],[1,4,9,5]],dtype=float)
z=(raw-raw.mean(0))/raw.std(0)
weights=np.array([.5,.25,.4,0.])
fig,ax=plt.subplots(figsize=(8,3.1));ax.axis('off');ax.set_title('Ví dụ số cho xếp hạng T2 bằng P1',fontsize=14)
labels=['Dịch vụ','GATv2','MLP','RF','max_z¹','Tổng']
cells=[[n,*[f'{raw[i,j]:.0f} → {z[i,j]:+g}' for j in range(4)],f'{z[i]@weights:+.2f}'] for i,n in enumerate(('Redis','cart','frontend','checkout'))]
cells.append(['Hệ số','0,50','0,25','0,40','0',''])
t=ax.table(cellText=cells,colLabels=labels,bbox=[0,.21,1,.63],cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(11)
for (i,j),cell in t.get_celld().items():
    cell.set_edgecolor('#ACBBC5');cell.set_facecolor('#DCEAF3' if not i else '#FBE5D6' if i==1 else 'white')
ax.text(.0,.09,'¹ max_z minh họa kênh thứ tư ở TP; hệ số 0 trong ví dụ T2.',fontsize=10)
save(fig,'p1_numbers')

chain('candidate_flow','Redis đi qua chuỗi chẩn đoán', [('Cạnh cart → Redis\nmetric độ trễ tăng',RED),('GATv2 · MLP · RF\nđiểm tại Redis',ORANGE),('P1 cộng có trọng số\nđiểm 1,15 minh họa',BLUE),('Hiệu chỉnh T\nso độ tin cậy với γ',GRAY)],
      'Nhánh ảnh hưởng có thể nhận max_z. Ứng dụng dùng max_z riêng cho TP.')

fig,ax=plt.subplots(figsize=(8,2.9)); ax.axis('off'); ax.set(xlim=(0,8),ylim=(0,3.3))
ax.set_title('Cùng điểm nguồn, hai cách kết hợp',fontsize=14)
box(ax,.13,1.06,1.65,.86,'Redis\nlogit đã ghép',RED,fs=11)
for yy,label,out,fill in [(2.10,'P1 · nhân hệ số rồi cộng','Điểm 1,15',BLUE),(1.02,'Dense · 32 đơn vị ELU','Logit 1,00¹',ORANGE)]:
    arrow(ax,1.8,1.49,2.24,yy+.3)
    box(ax,2.26,yy,3.08,.60,label,fill,fs=11)
    arrow(ax,5.35,yy+.3,5.75,yy+.3)
    box(ax,5.77,yy,2.05,.60,out,GRAY,fs=11)
ax.text(.15,.40,'¹ Ví dụ rút gọn với một đơn vị ẩn. Dropout 0,10 chỉ dùng khi huấn luyện.',fontsize=10)
save(fig,'dense')

fig,ax=plt.subplots(figsize=(8,2.9));ax.axis('off');ax.set_title('Cổng phân bổ trọng số cho cùng các nguồn điểm',fontsize=14)
data=[['G1','0,65','0,35','—','—'],['G2 · Redis','0,80','0,20','—','—'],['G2 · cart','0,25','0,75','—','—'],['G3 · Redis','0,55','0,25','0,10','0,10']]
t=ax.table(cellText=data,colLabels=['Cổng','GATv2','RF','MLP','max_z¹'],bbox=[0,.19,1,.66],cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(11)
ax.text(0,.05,'Trọng số minh họa, không phải số đo. ¹ max_z chỉ xuất hiện với TP.',fontsize=10)
save(fig,'gates')

chain('cv','Development trên hai trục giữ riêng', [('735 ID RCAEval\nđủ cho development',BLUE),('3 lượt hệ thống\nOB · SS · TT',ORANGE),('11 lượt loại lỗi\nfit theo nhóm → val',ORANGE),('735/735 ID trùng\nhủy đánh giá riêng',GRAY)],
       'Hai trục dùng lại ID ca. Báo chỉ số, mẫu số và kiểm định ghép cặp tách riêng.')

# Figure sources: Prompt A fold scores and the matching Prompt B validation-score JSON.
folds=read(A/'PROMPT_A_RESULTS.json')['folds']
group={'fault_type':'Loại lỗi','system':'Hệ thống'}
methods=['P0_cũ','RF_full','P0-FULL','P1/real','P3-dense/real']
labels=['GATv2 cũ','RF đầy đủ','GATv2 FULL','P1','P3-Dense']
fig,ax=plt.subplots(figsize=(8,3.4)); idx=np.arange(len(methods))
for j,(axis,label) in enumerate(group.items()):
    rn=np.random.default_rng(1305);details={}
    for row in folds:
        if (row['dataset'],row['task'],row['axis'])!=('rcaeval','root',axis): continue
        key=(row['outer'],row['seed']); score=read(B/f'FUSION-rcaeval-root-{axis}-{key[0]}-{key[1]}.json')['scores']
        details[key]=[row['values'][m]['primary'] if m in row['values'] else score[m]['primary'] for m in methods]
    outer=sorted({k[0] for k in details}); f=np.stack([np.mean([details[k] for k in details if k[0]==o],axis=0) for o in outer])
    avg=f.mean(0);low,high=np.quantile(f[rn.integers(0,len(f),(10000,len(f)))].mean(1),[.025,.975],axis=0)
    ax.bar(idx+(j-.5)*.34,avg,.31,yerr=np.maximum(0,np.stack([avg-low,high-avg])),color=(BLUE,ORANGE)[j],capsize=3,label=label)
ax.set_xticks(idx,labels);ax.set_ylim(.6,1.02);ax.set_ylabel('Hit@1');ax.legend(ncol=2,fontsize=10);ax.grid(axis='y',alpha=.2)
save(fig,'hit1')

# Figure source: STEP2_SUMMARY.md ablation rows and FULL from PROMPT_A_RESULTS.json.
summary=(A/'STEP2_SUMMARY.md').read_text(encoding='utf8')
fig,ax=plt.subplots(figsize=(8,3.1)); names=['no_all_rw','no_jk','no_virtual','isolated']; ticks=['Toàn bộ walk','JK','Nút ảo','Cạnh']
for j,(axis,label) in enumerate(group.items()):
    scope=f'rcaeval/root/{axis}'
    matches=dict(re.findall(r'\| '+scope+r' \| ([\w:]+) \| ([.\d]+) \|',summary))
    ref=read(A/'PROMPT_A_RESULTS.json')['gates'][scope]['means']['P0-FULL']
    ax.bar(np.arange(4)+(j-.5)*.32,[ref-float(matches[k]) for k in names],.30,color=(BLUE,ORANGE)[j],label=label)
ax.set_xticks(np.arange(4),ticks);ax.set_ylabel('Mức giảm Hit@1');ax.legend(ncol=2,fontsize=10);ax.grid(axis='y',alpha=.2)
save(fig,'ablation')

# Figure sources: saved CAL case decisions and corresponding raw P1 logits from Prompt B.
cal=read(C/'CAL-rcaeval-root-system-SS-1305.json')
logits=read(B/'FUSION-rcaeval-root-system-SS-1305.json')
keys=logits['keys']; pairs=np.asarray([cal['val_cases'][k] for k in keys]); post,hit=pairs.T
pre=np.array([1/np.exp(np.asarray(z)-max(z)).sum() for z in logits['logits']['P1/real']])
fig,(a,b)=plt.subplots(1,2,figsize=(8,3.55))
a.plot([0,1],[0,1],color=GRAY,ls='--')
for vals,col,label in [(pre,BLUE,'Trước T'),(post,ORANGE,'Sau T')]:
    bins=np.minimum((vals*10).astype(int),9); pts=[(vals[bins==i].mean(),hit[bins==i].mean()) for i in sorted(set(bins))]
    a.plot(*np.array(pts).T,marker='o',color=col,label=label)
for cut in sorted(set(post),reverse=True):
    pick=post>=cut; b.scatter(pick.mean(),hit[pick].mean(),color=BLUE,s=9)
pick=post>=cal['threshold'];b.scatter(pick.mean(),hit[pick].mean(),color=RED,s=48,label='Ngưỡng γ từ fit');b.axhline(.7,ls='--',color=GRAY)
a.set(xlabel='Tin cậy trung bình',ylabel='Accuracy quan sát',xlim=(0,1.04),ylim=(0,1.04),title='Reliability theo bin');a.legend(fontsize=9)
b.set(xlabel='Coverage',ylabel='Accuracy phần trả lời',xlim=(0,1.04),ylim=(0,1.04),title='Các điểm trên val');b.legend(fontsize=9)
save(fig,'calibration')

# Figure sources: CALIBRATION_RESULTS and pair-level IMPACT_PAIR_CALIBRATION.
rows=read(C/'CALIBRATION_RESULTS.json')['rows']; pairs=read(C/'IMPACT_PAIR_CALIBRATION.json')['records']
fig,ax=plt.subplots(figsize=(8,3.65)); ax.axhline(.7,ls='--',color=GRAY)
for task,label,col in [('fault','T1',BLUE),('root','T2',RED),('impact','TP',ORANGE),('role','T0','#5C6C7A')]:
    for axis in ('fault_type','system'):
        s=([r for r in pairs if r['axis']==axis] if task=='impact' else [r for r in rows if (r['task'],r['axis'])==(task,axis)])
        if not s: continue
        n,t,k=np.sum([[r['val'][v] for v in ('n','accepted','correct')] for r in s],axis=0)
        ax.scatter(t/n,k/t,color=col,marker='o' if axis=='system' else '^',s=51)
        dx={'fault':-.073,'root':-.073,'impact':-.069,'role':.008}[task]
        dy=.009 if axis=='system' else -.018
        ax.annotate(label,(t/n+dx,k/t+dy),fontsize=9,color=col)
ax.set(xlim=(.52,1.04),ylim=(.66,1.03),xlabel='Coverage',ylabel='Accuracy phần trả lời')
ax.text(.53,.675,'▲ loại lỗi   ● hệ thống',fontsize=10);ax.grid(alpha=.18)
save(fig,'product')
print('ok')

# Prompt E: read measured axes directly from the saved results.
import re
prompt_e = (EXP/'logrca-prompt-e-20261209'/'E_SUMMARY.md').read_text(encoding='utf8')
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
for i, name in enumerate(('max_z v1', 'E1-GATv2/system', 'E2-P1/system', 'no_edge')):
    row = next(line for line in prompt_e.splitlines() if line.startswith(f'| {name} |'))
    for ax, value in zip(axes, row.split('|')[2:4]):
        accuracy, coverage = map(float, re.findall(r'(?:^| / )(\d\.\d+)', value.strip()))
        ax.scatter(coverage, accuracy, marker=['o', 's', '^', 'D'][i], label=name)
for ax, title in zip(axes, ('Giữ riêng loại lỗi', 'Giữ riêng hệ thống')):
    ax.axhline(.70, color='grey', linestyle='--', linewidth=1)
    ax.axvline(.85, color='grey', linestyle=':', linewidth=1)
    ax.set(xlabel='Độ phủ', title=title, ylim=(.68, .94), xlim=(.42, 1.04))
axes[0].set_ylabel('Độ chính xác')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
fig.subplots_adjust(bottom=.3)
save(fig, 'tp_prompt_e')
