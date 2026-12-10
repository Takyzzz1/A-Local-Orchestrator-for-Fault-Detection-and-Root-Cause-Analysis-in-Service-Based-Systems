"""Prepare an explicitly labeled LR fold replay for matching development fixtures."""
import csv
import json
from pathlib import Path

from audit_prompt_g2 import OUT, inputs
from demo_prompt_d import snapshot
from logrca.prompt_d import analyze
from logrca.prompt_g2 import snapshot_digest
from run_prompt_g2 import configs


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    ui=Path('web/logrca-v3/prompt-d-fixtures')
    data,_,obs,_=inputs()
    by_fold={(c['axis'],c['outer'],str(c['seed'])):roots for c,_,_,roots in configs()}
    with (OUT/'T4A_ML.csv').open(newline='',encoding='utf8') as f:
        scores=[r for r in csv.DictReader(f) if r['mode']=='P1' and r['method']=='LR']
    result={}
    def add(doc, rows, want_accepted=False):
        k=doc['case']
        root=analyze(doc,'p1')['stages']['root']
        if root.get('abstain') or root.get('root') is None:
            return False
        node=int(root['root'])
        matches=[r for r in rows if r['case']==k and data[k]['ids'][node]==
                 by_fold[r['axis'],r['fold'],r['seed']][k][0]
                 and (not want_accepted or r['predicted']!='unknown')]
        if not matches:
            return False
        row=sorted(matches,key=lambda r:(r['predicted']=='unknown',r['axis'],r['fold'],r['seed']))[0]
        result[k]=dict(node=node,family=row['guess'],confidence=float(row['confidence']),
                       accepted=row['predicted']!='unknown',
                       snapshot_sha256=snapshot_digest(doc),
                       provenance=f"{row['axis']}/{row['fold']}, seed {row['seed']}")
        return True
    idx=read(ui/'index.json')
    for row in idx:
        if not row.get('replay') and (ui/f"{row['id']}.json").exists():
            add(read(ui/f"{row['id']}.json"),scores)
    sample=read(ui/'g2-answer.json')
    if not result.get(sample['case'],{}).get('accepted'):
        for k in dict.fromkeys(r['case'] for r in scores if r['predicted']!='unknown'):
            doc=snapshot(k,data[k])
            if not add(doc,scores,want_accepted=True):
                continue
            (ui/'g3-explore.json').write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')),
                                               encoding='utf8')
            idx=[r for r in idx if r['id']!='g3-explore']+[dict(id='g3-explore',label='G3 · LR trên ngưỡng',system=obs[k].system,
                                                  method='p1',split='development')]
            (ui/'index.json').write_text(json.dumps(idx,ensure_ascii=False),encoding='utf8')
            break
    (OUT/'G3_EXPLORATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(len(result),'matching fixtures')


if __name__=='__main__':
    main()
