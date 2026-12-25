"""Audit saved development scores and historical Test summaries without reopening Test."""
import json

import numpy as np
from scipy.special import softmax

from calibrate_independent_v1 import confidence_scores, grid_resolver, oof
from independent_v1_data import OUT, development
from split_v2_sprint_common import RUNS, finish, read, status, write


def block(take, correct):
    return {"n": int(take.sum()), "accuracy": float(correct[take].mean()) if take.any() else None}


def hybrid(z, origin, truth, resolved, names, calibration):
    calibrated = softmax(z / calibration["gnn0"]["temperature"], axis=1)
    fallback = calibration["gnn0"]["fallback"]
    accept = confidence_scores(calibrated)[calibration["chosen_gnn0_fallback"]] >= fallback["threshold"] if fallback else np.zeros(len(z), dtype=bool)
    cover = resolved >= 0
    learned = z.argmax(1) == truth
    effective = np.where(cover, resolved == truth, accept & learned)
    results={}
    for side in ("all", *sorted(set(origin))):
        scope = np.ones(len(z),dtype=bool) if side=="all" else origin==side
        table={}
        for state, resolver_mask in (("resolver_covers",cover),("resolver_abstains",~cover)):
            for decision, fallback_mask in (("fallback_accepts",accept),("fallback_rejects",~accept)):
                m=scope & resolver_mask & fallback_mask
                table[f"{state}/{decision}"]={**block(m,effective),"model_only":block(m,learned)}
        results[side]={"cells":table,"hybrid":block(scope,effective),
                       "model_on_cover":block(scope & cover,learned),
                       "model_on_abstain":block(scope & ~cover,learned),
                       "abstain_by_class":{name:block(scope & ~cover & (truth==i),learned)
                                            for i,name in enumerate(names)}}
    return results


def invalid_intervals():
    invalid=[]
    for path in (OUT/"test-second-look").glob("test-*.json"):
        report=read(path)
        for heading in ("models","fusion"):
            for task,layers in report.get(heading,{}).items():
                for mode,row in layers.items():
                    for role in ("model","rf"):
                        for metric,(lo,hi) in row[f"{role}_ci95"].items():
                            point=row[role][metric]
                            if point is not None and not lo<=point<=hi:
                                invalid.append(dict(split=path.stem,path=[heading,task,mode,role,metric],
                                                    point=point,invalid_ci=[lo,hi]))
    return invalid


def main():
    out=RUNS/"independent-audit-v1"/"saved-evidence"
    out.mkdir(parents=True)
    rows, origin, source=development()
    calibration=read(OUT/"calibration.json")
    names=sorted(source["classes"])
    truth=np.asarray([names.index(row["target_entity_class"]) for row,_ in rows])
    resolved=grid_resolver(rows,names,source)
    with np.load(OUT/"gnn0/leave-family-out-oof.npz",allow_pickle=False) as held:
        i=held["indices"]
        family=hybrid(held["gatv2"].mean(0),origin[i],truth[i],resolved[i],names,calibration)
    write(out/"hybrid.json",{"key_oof":hybrid(oof("gnn0","gatv2").mean(0),origin,truth,resolved,names,calibration),
        "family_fixed_policy_diagnostic":family,
        "scope":"development proxy; LOFO model logits; fixed historical calibration saw other families in Train OOF, so hybrid is retrospective"})
    affected=invalid_intervals()
    write(out/"historical-ci.json",{"invalid":affected,
        "disposition":"Withdraw affected report intervals. Historical Test prediction vectors were not persisted and Test inputs remain closed."})
    finish(out)
    status(f"Independent audit saved-evidence complete. Withdrew {len(affected)} historical interval entries from the report.")


if __name__=="__main__":
    main()
