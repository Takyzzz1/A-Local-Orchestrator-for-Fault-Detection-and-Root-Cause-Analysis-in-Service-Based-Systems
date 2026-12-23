"""Aggregate the locked trace experiment and evaluate the paired fold gates."""
import csv
from collections import defaultdict
from statistics import mean, stdev

from train_rcaeval_edge_attributes import OUT, SEEDS, save
from improve_rcaeval_application import write


def main():
    with (OUT/'EDGE_METRICS.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['system']=='all']
    slices = defaultdict(list)
    for r in rows:
        slices[r['family'],r['method'],int(r['seed'])].append(r)
    result = []
    for (family,method,seed),group in sorted(slices.items()):
        n = sum(int(r['cases']) for r in group)
        result.append(dict(family=family,method=method,seed=seed,cases=n,
                           **{k:sum(float(r[k])*int(r['cases']) for r in group)/n for k in ('hit1','hit3','mrr')}))
    save('EDGE_AGGREGATE.csv',result)
    lookup = {(r['axis'],r['outer'],r['method'],int(r['seed'])):float(r['hit1'])
              for r in rows if r['family']=='all'}
    scopes = sorted({(a,o) for a,o,m,s in lookup if m=='edge_real'})
    gates = {}
    for method in ('GATv2_historical','edge_shuffled'):
        delta = [[lookup[a,o,'edge_real',seed]-lookup[a,o,method,1305 if method=='GATv2_historical' else seed]
                  for seed in SEEDS] for a,o in scopes]
        wins = sum(mean(fold)>1e-12 for fold in delta)
        means = [mean(v) for v in zip(*delta)]
        gates[method] = dict(wins=wins,registered_folds=14,measurable_folds=len(scopes),
                            mean=mean(means),sd=stdev(means),passed=wins>7 and mean(means)>stdev(means))
    write(OUT/'EDGE_GATE.json',gates)
    for family in ('all','delay','loss'):
        for method in ('GATv2_historical','edge_real','edge_shuffled','RF_edges'):
            g = [r for r in result if r['family']==family and r['method']==method]
            if g:
                print(family,method,g[0]['cases'],*(f'{mean(r[k] for r in g):.4f}' for k in ('hit1','hit3','mrr')))
    print(gates)


if __name__ == '__main__':
    main()
