"""Count label-free cross-service span coverage in the registered windows."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc
import numpy as np

import replay_rcaeval_blind_dev as blind
from prepare_rcaeval_phase1 import canonical, opaque


OUT = Path('runs/rcaeval-v2/gnn-app/improve2')
COLS = ('traceID','spanID','parentSpanID','serviceName','startTime','duration','statusCode')


def status(code):
    if code in {'OK','ERROR'}:
        return code == 'ERROR'
    numeric = code.removesuffix('.0')
    if numeric.isdigit():
        n = int(numeric)
        if 0 <= n <= 16:
            return n != 0
        if 100 <= n <= 599:
            return n >= 400
    return None


def read_span(path, injection, system, features=None):
    result = Counter()
    if not path.exists():
        return result
    source = pq.ParquetFile(path)
    result['file'] = 1
    result['rows'] = source.metadata.num_rows
    if not set(COLS[:-1]) <= set(source.schema_arrow.names):
        return result
    bounds = [[('startTime','>=',int((injection+start)*1e6)),('startTime','<',int((injection+end)*1e6))]
              for start,end in ((-180,-60),(0,60))]
    windowed = pq.read_table(path, columns=[c for c in COLS if c in source.schema_arrow.names],filters=bounds,partitioning=None)
    if not len(windowed):
        return result
    rows = windowed.to_pylist()
    parents_needed = pc.unique(windowed['parentSpanID']).drop_null()
    all_parents = source.read(columns=['traceID','spanID','serviceName'])
    selected = all_parents.filter(pc.and_(pc.is_in(all_parents['spanID'],value_set=parents_needed),
                                          pc.is_in(all_parents['traceID'],value_set=pc.unique(windowed['traceID']))))
    unique_names = {n:canonical(system,n) for n in pc.unique(pa.concat_arrays([
        windowed['serviceName'].combine_chunks(),selected['serviceName'].combine_chunks()])).to_pylist() if n}
    parents = {(r['traceID'],r['spanID']):unique_names[r['serviceName']] for r in selected.to_pylist() if r['serviceName']}
    pairs = [Counter(),Counter()]
    complete = [Counter(),Counter()]
    measurements = [defaultdict(list),defaultdict(list)] if features is not None else None
    statuses = Counter()
    for r in rows:
        if r['startTime'] is None:
            continue
        offset = r['startTime']/1e6-injection
        window = 0 if -180<=offset<-60 else 1 if 0<=offset<60 else None
        if window is None:
            continue
        result[f'w{window}_span'] += 1
        duration = r['duration'] is not None and r['duration'] >= 0
        result[f'w{window}_duration'] += duration
        code = str(r.get('statusCode') or '').strip().upper()
        error = status(code)
        known = error is not None
        result[f'w{window}_status'] += known
        if known:
            statuses[code] += 1
        parent = parents.get((r['traceID'],r['parentSpanID']))
        service = unique_names.get(r['serviceName'])
        if not (parent and service and parent != service):
            continue
        pair = parent,service
        pairs[window][pair] += 1
        if known and duration:
            complete[window][pair] += 1
            if measurements is not None:
                measurements[window][pair].append((r['duration'],error))
    result['early_pairs'] = len(pairs[1])
    result['early_pairs_with_status_duration'] = len(complete[1])
    result['both_windows_pairs'] = len(pairs[0].keys() & pairs[1].keys())
    eligible = [p for p in pairs[0].keys() & pairs[1].keys()
                if complete[0][p] == pairs[0][p] and complete[1][p] == pairs[1][p]]
    result['both_windows_pairs_complete'] = len(eligible)
    if measurements is not None:
        for pair in sorted(eligible):
            b,e = (np.asarray(m[pair],dtype=float) for m in measurements)
            z = np.log1p(np.percentile(e[:,0],[50,95])) - np.log1p(np.percentile(b[:,0],[50,95]))
            features[pair] = [*z.tolist(), float(e[:,1].mean()-b[:,1].mean()),
                              float(np.log1p(len(e)/60)-np.log1p(len(b)/120)),1.]
    result['both_windows_pairs_partial'] = len(complete[0].keys() & complete[1].keys())
    result['status_values'] = '|'.join(f'{code}:{n}' for code,n in sorted(statuses.items()))
    return result


def main():
    seal = blind.phase.pilot.common.manifest(blind.SOURCE)
    key = blind.phase.pilot.common.verified(blind.SOURCE,seal,'scorer-key').read_bytes()
    columns = ('file','rows','w0_span','w1_span','w1_duration','w1_status','early_pairs',
               'early_pairs_with_status_duration','both_windows_pairs','both_windows_pairs_complete',
               'both_windows_pairs_partial','status_values')
    with (OUT/'SPAN_INVENTORY.csv').open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('dataset','system','case',*columns))
        for manifest in sorted(blind.BASE.glob('parquet-*/validation.json')):
            for record in blind.read(manifest)['cases']:
                ds,s,c,t = (record[k] for k in ('dataset','system','case_id','inject_time_unix_s'))
                path = manifest.parent/f'dataset={ds}'/f'system={s}'/f'case_id={c}'/'traces.parquet'
                stats = read_span(path,t,s)
                writer.writerow((ds,s,opaque(key,c),*(stats.get(k,'' if k=='status_values' else 0) for k in columns)))


if __name__ == '__main__':
    main()
