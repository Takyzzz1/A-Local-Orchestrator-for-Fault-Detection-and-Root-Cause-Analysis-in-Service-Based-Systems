"""Export cutoff-scoped metric series for the D4 development fixture."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from audit_prompt_g2 import inputs, replay

if __name__=='__main__':
    ui=Path('web/logrca-v3/prompt-d-fixtures')
    doc=json.loads((ui/'g2-answer.json').read_bytes())
    cases,_,obs,key=inputs()
    case=doc['case']
    source=obs[case]
    row=cases[case]
    names=doc['names']
    items=[(int(index),item['metric']) for index,records in doc['diagnostic_evidence'].items() for item in records]
    f=pq.ParquetFile(source.metrics)
    wanted={}
    for name in f.schema_arrow.names:
        if name.startswith('time__'):
            break
        service, sep, metric=name.partition('_')
        if not sep:continue
        pseudonym=replay.opaque(key,f'{case}:{replay.canonical(source.system,service)}')
        for index,signal in items:
            if row['ids'][index]==pseudonym and signal==metric:
                wanted[name]=(names[index],signal)
    table=f.read(columns=['time',*wanted])
    t=table['time'].to_numpy()-source.injection
    result=[]
    for col,(service,signal) in wanted.items():
        raw=table[col].to_numpy()
        mask=(t>=-180)&(t<60)&np.isfinite(raw)
        result.append(dict(service=service,metric=signal,points=np.column_stack([t[mask],raw[mask]]).tolist()))
    (ui/'d4-telemetry.json').write_text(json.dumps(dict(case=case,series=result),ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(len(result),'series')
