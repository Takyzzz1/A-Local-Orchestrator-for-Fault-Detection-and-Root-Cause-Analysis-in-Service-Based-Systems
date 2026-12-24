"""Continue the unchanged Prompt G evaluation after isolated runtime failures."""
import csv
import time

import evaluate_prompt_g_narration as run

if __name__ == '__main__':
    while True:
        try:
            run.main()
            break
        except RuntimeError:
            with run.OUT.open(newline='') as stream:
                rows=list(csv.DictReader(stream))
            if len(rows)>=3 and all(row['status']=='runtime_error' for row in rows[-3:]):
                raise
            if not run.local_model_status()['available']:
                raise
            time.sleep(10)
