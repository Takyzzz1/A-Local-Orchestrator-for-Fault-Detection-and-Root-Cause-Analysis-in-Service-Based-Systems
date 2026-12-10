"""Measure constrained Qwen narration on development snapshots, without labels."""
import csv
from pathlib import Path
from time import perf_counter

import torch
from demo_prompt_d import snapshot
from gnn_app_telemetry import cache
from logrca.local_llm import _generate, _stop_server, local_model_status
from logrca.prompt_d import analyze
from logrca.prompt_g import narrate, recommend_snapshot

OUT = Path('experiments/logrca-prompt-g-20261210/QWEN_NARRATION.csv')


def main():
    if not local_model_status()['available']:
        raise RuntimeError('Local Qwen is unavailable.')
    torch.set_num_threads(2)
    data = cache()
    assert len(data) == 735
    done = set()
    if OUT.exists():
        with OUT.open(newline='') as stream:
            done = {row['case'] for row in csv.DictReader(stream)}
    try:
        with OUT.open('a', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('case','status','seconds'))
            if not done:
                writer.writeheader()
            for i, (case, row) in enumerate(sorted(data.items()), 1):
                if case in done:
                    continue
                started = perf_counter()
                doc = snapshot(case, row)
                result = narrate(recommend_snapshot(analyze(doc), doc), _generate)
                writer.writerow(dict(case=case,status=result['status'],seconds=round(perf_counter()-started,3)))
                stream.flush()
                if i % 25 == 0:
                    print(f'{i}/735', flush=True)
                if result['status'] == 'runtime_error':
                    raise RuntimeError('Local narration failed. Inspect local runtime before resuming.')
    finally:
        _stop_server()


if __name__ == '__main__':
    main()
