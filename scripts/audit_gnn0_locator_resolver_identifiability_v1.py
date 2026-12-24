"""GNN0 diagnostics: (1) API-path (source_locator) resolver, (2) identifiability of class from own telemetry.

Usage: python audit_gnn0_locator_resolver_identifiability_v1.py <dataset_dir> <out_dir>
Development-proxy diagnostic. The plural->Kind table is fixed from Kubernetes API conventions and
was NOT fitted to labels. This is a resolver (rule), not a learned model; report it separately.
"""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path
import pandas as pd

ds, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in (ds / "entity-histories.jsonl").open(encoding="utf-8")]

PLURAL_TO_CLASS = {
    "pods": "Pod", "deployments": "Deployment", "statefulsets": "StatefulSet", "daemonsets": "DaemonSet",
    "jobs": "Job", "cronjobs": "CronJob", "services": "KubernetesService", "ingresses": "Ingress",
    "networkpolicies": "NetworkPolicy", "gateways": "Gateway", "httproutes": "Route", "routes": "Route",
    "horizontalpodautoscalers": "HorizontalPodAutoscaler", "serviceaccounts": "ServiceAccount",
    "roles": "Role", "rolebindings": "RoleBinding", "secrets": "Secret", "configmaps": "ConfigMap",
    "persistentvolumes": "PersistentVolume", "persistentvolumeclaims": "PersistentVolumeClaim",
    "storageclasses": "StorageClass", "certificates": "Certificate", "applications": "Application", "tasks": "Task"}


def kind_from_locator(loc):
    m = re.search(r"/namespaces/[^/]+/([a-z]+)/", loc)
    if m:
        return PLURAL_TO_CLASS.get(m.group(1))
    if re.search(r"/namespaces/[^/]+$", loc):
        return "Namespace"
    m = re.search(r"/([a-z]+)/[^/]+$", loc)
    return PLURAL_TO_CLASS.get(m.group(1)) if m else None


def own(r, w):
    return w["telemetry_by_entity"].get(r["target_entity_id"])


recs = []
for r in rows:
    kinds = {kind_from_locator(e["source_locator"]) for w in r["windows"] if (e := own(r, w)) and e.get("source_locator")}
    pred = next(iter(kinds)) if len(kinds) == 1 and None not in kinds else None
    parts = []
    for w in r["windows"]:
        e = own(r, w)
        parts.append(None if e is None else (round(w["cutoff"], 3), round(e["observed_at"], 3),
                     json.dumps(e["feature_values"], sort_keys=True), e.get("measurement_scope"), "source_locator" in e))
    recs.append(dict(split=r["split"], g=r["group_id"], cls=r["target_entity_class"], pred=pred,
                     fp=hashlib.md5(json.dumps(parts, default=str).encode()).hexdigest(),
                     shared_scope=any((e := own(r, w)) and e.get("measurement_scope") for w in r["windows"])))
D = pd.DataFrame(recs)

cov = D.pred.notna()
res = {"status": "development_proxy_diagnostic_not_locked_test", "rows": len(D)}
res["locator_resolver"] = {
    "coverage_all": float(cov.mean()), "coverage_validation": float(cov[D.split == "validation"].mean()),
    "accuracy_on_covered_all": float((D.pred == D.cls)[cov].mean()),
    "accuracy_on_covered_validation": float((D.pred == D.cls)[cov & (D.split == "validation")].mean()),
    "mismatches_by_true_class_pred": {f"{a}->{b}": int(n) for (a, b), n in D[cov & (D.pred != D.cls)].groupby(["cls", "pred"]).size().items()},
    "uncovered_classes": D[~cov].cls.value_counts().to_dict(),
    "note": "Rule from API path, deterministic provenance. Volume entities are read via a Pod path and are mis-resolved as Pod; treat Pod-path resolution as ambiguous or abstain."}
D["setk"] = D.groupby(["g", "fp"]).cls.transform("nunique")
res["identifiability_from_own_telemetry"] = {
    "rows_with_identical_own_telemetry_to_other_class_same_group": float((D.setk > 1).mean()),
    "classes_affected": D[D.setk > 1].cls.value_counts().to_dict(),
    "shared_measurement_scope_rows": int(D.shared_scope.sum()),
    "note": "For these classes the target telemetry is a shared source workload/path measurement; no telemetry-only model can separate them above chance within a group."}
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False)[:2500])
