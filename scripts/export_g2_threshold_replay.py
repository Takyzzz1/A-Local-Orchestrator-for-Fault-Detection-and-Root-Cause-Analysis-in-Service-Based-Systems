from pathlib import Path
import json
import numpy as np
from scipy.special import softmax
from logrca.prompt_g2 import recommend_snapshot

base=Path('experiments/logrca-product-freeze-20261209')
fusion=Path('experiments/logrca-fusion-dense-20261209')
ui=Path('web/logrca-v3/prompt-d-fixtures')
def read(path):
 return json.loads(path.read_text(encoding='utf-8-sig'))
for p in sorted(base.glob('CAL-rcaeval-root-*.json')):
 c=read(p)
 f=read(fusion/p.name.replace('CAL-','FUSION-'))
 if c['threshold'] is None:
  continue
 for key,logits in zip(f['keys'],f['logits']['P1/real'],strict=True):
  confidence=float(softmax(np.array(logits)/c['T']).max())
  if confidence<c['threshold']:
   result=dict(case=key,names=[],paths=[],method='p1',mode='replay',dataset='development – kiểm định chéo',
               cpu_seconds=None,stages={s:dict(status='degraded',reason='Phát lại riêng quyết định T2 đã lưu.') for s in ('fault','impact','role')})
   result['stages']['root']=dict(method='P1 · phát lại fold',root=None,ranking=[],confidence=confidence,abstain=True)
   result['recommendation']=recommend_snapshot(result,{})
   (ui/'g2-abstain.replay.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf8')
   a=ui/'index.json'
   idx=[r for r in read(a) if r['id']!='g2-abstain']
   idx.append(dict(id='g2-abstain',label='G2 · T2 từ chối theo ngưỡng · phát lại fold',method='p1',replay=True,split='development'))
   a.write_text(json.dumps(idx,ensure_ascii=False),encoding='utf8')
   out=Path('experiments/logrca-prompt-g2-20261210/g2-abstain.json')
   out.write_text(json.dumps(dict(case=key,confidence=confidence,threshold=c['threshold'],outer=c['outer'],axis=c['axis'],seed=c['seed'],calibration=str(p),logits=str(fusion/p.name.replace('CAL-','FUSION-'))),indent=2),encoding='utf8')
   print(key,confidence,c['threshold'])
   raise SystemExit
raise ValueError('No real development abstention below threshold')
