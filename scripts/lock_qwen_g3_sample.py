"""Lock the sampled Qwen IDs before joining any narration outcomes."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from scipy.special import softmax

from audit_prompt_g2 import OUT, inputs
from evaluate_prompt_g_narration import OUT as HISTORY
from logrca.prompt_d import checkpoint, config, engine


def main():
    prereg=OUT/'PREREG_QWEN_SAMPLE.md'
    with HISTORY.open(newline='') as f:
        first=[]
        for row in csv.DictReader(f):
            if row['case'] not in first:
                first.append(row['case'])
            if len(first)==46:
                break
    assert len(first)==46
    data,_,obs,_=inputs()
    c,_=engine()
    torch.set_num_threads(1)
    bundle=checkpoint(config(),'GNN-root.joblib')
    cfg=bundle['config']
    dev=sorted(set(data)-set(first))
    strata=defaultdict(list)
    by_case={}
    ordered=first+dev
    for i in range(0,len(ordered),24):
        keys=ordered[i:i+24]
        rows=[(k,data[k]['root'][:,:-3],data[k]['edges'],data[k]['max_z'],-1) for k in keys]
        sources=c.frozen_sources('root',bundle['checkpoint'],rows,keys,[data[k]['old_root'] for k in keys])
        scores=c.frozen_logits('root',cfg,sources,keys)
        for k,s in zip(keys,scores,strict=True):
            confidence=float(softmax(s/cfg['temperature']).max())
            accepted=confidence>=cfg['threshold'] and (s==s.max()).sum()==1
            case=obs[k]
            collection=case.metrics.parent.parent.parent.name.split('=',1)[1]
            stratum=(case.system,collection,'answer' if accepted else 'abstain')
            by_case[k]=stratum
            if k not in first:
                strata[stratum].append(k)
    half={name:divmod(len(keys)*104,len(dev)) for name,keys in strata.items()}
    extra=104-sum(x[0] for x in half.values())
    remainders=sorted(half,key=lambda k:(-half[k][1],k))[:extra]
    sample=[]
    for s,keys in sorted(strata.items()):
        k=half[s][0]+int(s in remainders)
        ordered=sorted(keys,key=lambda x:hashlib.sha256(f'1305:{x}'.encode()).hexdigest())
        sample.extend(ordered[:k])
    assert len(sample)==104
    target=OUT/'QWEN_SAMPLE_IDS.csv'
    with target.open('x',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerow(('case','system','dataset','T2','selection'))
        writer.writerows((k,*by_case[k],'first_46' if k in first else 'hash_1305') for k in first+sample)
    target.with_suffix('.sha256').write_text(hashlib.sha256(target.read_bytes()).hexdigest()+'\n',encoding='ascii')
    print('Locked 150 cases and SHA-256',flush=True)


if __name__=='__main__':
    main()
