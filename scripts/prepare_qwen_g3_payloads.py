"""Prepare identical Prompt G JSON before the memory-sensitive Qwen process."""
import json
from logrca.prompt_d import analyze
from logrca.prompt_g import recommend_snapshot
from evaluate_prompt_g_narration import cache, snapshot
from audit_prompt_g2 import OUT
from run_qwen_g3_sample import load, HISTORY

if __name__=='__main__':
    data=cache()
    rows=load(OUT/'QWEN_SAMPLE_IDS.csv')
    completed={r['case'] for r in load(HISTORY)+load(OUT/'QWEN_SAMPLE_RUN.csv')}
    payloads={}
    for row in rows:
        case=row['case']
        if case not in completed:
            doc=snapshot(case,data[case])
            payloads[case]=recommend_snapshot(analyze(doc),doc)
    (OUT/'QWEN_SAMPLE_PAYLOADS.json').write_text(json.dumps(payloads,ensure_ascii=False),encoding='utf8')
