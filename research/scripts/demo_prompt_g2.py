"""Select genuine T2 threshold abstentions from the development cache for UI QA."""
import json
import csv
from pathlib import Path

import numpy as np
import torch

from audit_prompt_g2 import inputs, metric_data, OUT, replay
from demo_prompt_d import snapshot
from logrca.prompt_d import analyze, checkpoint, config, engine
from scipy.special import softmax

UI=Path('web/logrca-v3/prompt-d-fixtures')


def main():
    torch.set_num_threads(1)
    cases, _, observations, key=inputs()
    index_path=UI/'index.json'
    index=json.loads(index_path.read_text(encoding='utf8'))
    additions=[]
    with open('experiments/logrca-prompt-g-20261210/T4_PREDICTIONS.csv',encoding='utf8') as f:
        priority=list(dict.fromkeys(r['case'] for r in csv.DictReader(f)
                                    if r['mode']=='P1' and r['root_ok']=='0'))
    bundle=checkpoint(config(),'GNN-root.joblib')
    cfg=bundle['config']
    threshold=cfg['threshold']
    c,_=engine()
    ordered=list(dict.fromkeys([*priority,*cases]))
    options=['00d5d68b9a48807ee4e8c4bf']
    for offset in range(0,len(ordered),24):
        keys=ordered[offset:offset+24]
        pack=[(k,cases[k]['root'][:,:-3],cases[k]['edges'],cases[k]['max_z'],-1) for k in keys]
        rows=c.frozen_sources('root',bundle['checkpoint'],pack,keys,[cases[k]['old_root'] for k in keys])
        raw=c.frozen_logits('root',cfg,rows,keys)
        match=[k for k,logits in zip(keys,raw,strict=True) if softmax(logits/cfg['temperature']).max()<threshold]
        if match:
            options.append(match[0])
            break
    for case in options:
        row=cases[case]
        doc=snapshot(case,row)
        result=analyze(doc,'p1')
        root=result['stages']['root']
        is_answer=case=='00d5d68b9a48807ee4e8c4bf' and not root.get('abstain',True)
        is_abstain=root.get('abstain') and root.get('status')!='degraded' and root.get('confidence',1)<threshold and not any(x['id']=='g2-abstain' for x in additions)
        if not (is_answer or is_abstain):
            continue
        obs=observations[case]
        metrics, cols=metric_data(obs,case,row['ids'],key)
        aliases={}
        for token,_,service in cols.values():
            if not service.endswith('.compute.internal'):
                aliases.setdefault(token,replay.canonical(obs.system,service))
        names=[aliases.get(n,original) for n,original in zip(row['ids'],doc['names'],strict=True)]
        if len(names)==len(set(names)):
            doc['names']=names
        if is_answer:
            node=int(root['root'])
            doc['diagnostic_evidence']={str(node):[dict(metric=name,z=values[0],onset=values[3])
                for name,(values,_) in sorted(metrics.get(row['ids'][node],{}).items(),key=lambda a:-a[1][0][0])[:3]]}
        verify=analyze(doc,'p1')['stages']['root']
        assert root==verify
        tag='g2-answer' if is_answer else 'g2-abstain'
        (UI/f'{tag}.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
        additions.append(dict(id=tag, label=f'{obs.system} · '+('T2 tra loi (G2)' if is_answer else 'T2 tu choi theo nguong (G2)'),
                              split='development',system=obs.system,method='p1'))
        (OUT/f'{tag}.json').write_text(json.dumps(dict(case=case,root=root,threshold=threshold),ensure_ascii=False,indent=2),encoding='utf8')
        print(tag,case,root.get('confidence'),flush=True)
        if len(additions)==2:
            break
    assert len(additions)==2, additions
    index_path.write_text(json.dumps([r for r in index if not r['id'].startswith('g2-')]+additions,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    main()

