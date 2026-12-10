"""Redraw the thesis tool pipeline with current task names."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig,ax=plt.subplots(figsize=(9.2,4.8))
ax.set(xlim=(0,10),ylim=(0,7.1))
ax.axis('off')
def card(x,y,w,h,title,sub,col):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.05,rounding_size=.12',
                              facecolor=col,edgecolor='#223952',linewidth=1.2))
    ax.text(x+w/2,y+h*.68,title,ha='center',va='center',fontsize=12,fontweight='bold',fontfamily='DejaVu Serif')
    ax.text(x+w/2,y+h*.29,sub,ha='center',va='center',fontsize=11,fontfamily='DejaVu Serif')
def arrow(x,y,a,b):
    ax.annotate('',(a,b),(x,y),arrowprops={'arrowstyle':'-|>','color':'#405878','lw':1.2})
card(2.85,5.8,4.3,.9,'Snapshot và DKG','Telemetry theo thời điểm cắt','#dfe9f2')
for i,(label,sub,col) in enumerate([
 ('T0 · Vai trò','Bộ phân giải theo luật','#d9eafa'),('T1 · Phát hiện','P1 với GATv2 FULL','#d9eafa'),
 ('T2 · Xếp hạng gốc','P1 với GATv2 FULL','#f9dcdc'),('TP · Ảnh hưởng','max_z sớm','#fae3cd')]):
    x=.16+2.45*i
    card(x,3.95,2.25,1.0,label,sub,col)
    ax.plot([x+1.125,x+1.125],[4.95,5.45],color='#405878',lw=1.2)
    ax.plot([x+1.125,x+1.125],[3.95,3.4],color='#405878',lw=1.2)
ax.plot([1.285,8.635],[5.45,5.45],color='#405878',lw=1.2)
ax.plot([1.285,8.635],[3.4,3.4],color='#405878',lw=1.2)
arrow(5,5.8,5,5.45)
arrow(5,3.4,5,2.71)
card(2.85,1.65,4.3,1.0,'T4 · Đề xuất xử lý','Playbook theo mức tin cậy','#e4ecde')
arrow(5,1.65,5,1.06)
card(2.85,.05,4.3,1.0,'T3 · Diễn đạt','Mẫu cố định hoặc Qwen thăm dò','#e8e8ed')
fig.savefig(Path(__file__).parent/'img/pipeline_vi.png',dpi=280,bbox_inches='tight',pad_inches=.12)
