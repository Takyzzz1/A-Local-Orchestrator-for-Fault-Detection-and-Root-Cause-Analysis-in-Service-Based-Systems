"""Resolve exact Kubernetes topology from one captured resource-list observation."""

from __future__ import annotations

import math

CLASSES = {"Service": "KubernetesService"}


def frame_graph(frame, namespace, targets):
    times = [frame[key] for key in ("observed_at", "available_at", "cutoff")]
    if not all(math.isfinite(t) for t in times) or not times[0] <= times[1] < times[2]:
        raise ValueError("Topology not available strictly before cutoff")
    objects = {obj["uid"]: obj for obj in frame["objects"]}
    names = {(obj["kind"], obj["name"]): obj for obj in objects.values()}
    if len(objects) != len(frame["objects"]) or len(names) != len(objects):
        raise ValueError("Duplicate exact resource identity")
    ns = names["Namespace", namespace]
    cluster_context = {"PersistentVolume", "StorageClass"}
    if any(
        obj["namespace"] != namespace
        and not (obj["kind"] in cluster_context and obj["namespace"] is None)
        for obj in objects.values()
        if obj is not ns
    ):
        raise ValueError("Out-of-namespace resource in incident graph")
    if not set(targets) <= objects.keys():
        raise ValueError("Expected stable workload and Service identities")
    edges = set()

    def link(source, target, relation):
        if source and target and source["uid"] != target["uid"]:
            edges.add((source["uid"], target["uid"], relation))

    for obj in objects.values():
        kind, spec = obj["kind"], obj["spec"]
        if obj is not ns and obj["namespace"] == namespace:
            link(ns, obj, "CONTAINS")
        if kind in ("ReplicaSet", "Pod"):
            expected = (
                {"Deployment"}
                if kind == "ReplicaSet"
                else {"ReplicaSet", "DaemonSet", "StatefulSet"}
            )
            for owner in obj["owners"]:
                target = objects.get(owner["uid"])
                if owner["kind"] in expected and target and target["kind"] == owner["kind"]:
                    link(target, obj, "OWNS_RESOURCE")
            if kind == "Pod":
                for ref in obj.get("fixture_references", []):
                    if ref["kind"] in ("ConfigMap", "Secret"):
                        link(names.get((ref["kind"], ref["name"])), obj, "CONFIG_INPUT")
                for volume in obj.get("volume_claims", []):
                    uid = f"{obj['uid']}#/spec/volumes/{volume['index']}"
                    edges.add((uid, obj["uid"], "MOUNTED_BY"))
                    claim = names.get(("PersistentVolumeClaim", volume["claim"]))
                    if claim:
                        edges.add((claim["uid"], uid, "SUPPORTS_VOLUME"))
        elif kind == "EndpointSlice":
            for owner in obj["owners"]:
                service = objects.get(owner["uid"])
                if owner["kind"] == "Service" and service and service["kind"] == "Service":
                    for uid in obj["ready_endpoints"]:
                        pod = objects.get(uid)
                        if pod and pod["kind"] == "Pod":
                            link(service, pod, "READY_BACKEND")
        elif kind == "Ingress":
            for rule in spec.get("rules", []):
                for path in rule.get("http", {}).get("paths", []):
                    ref = path["backend"].get("service", {})
                    link(obj, names.get(("Service", ref.get("name"))), "CONFIGURES_BACKEND")
        elif kind == "HorizontalPodAutoscaler":
            ref = spec["scaleTargetRef"]
            if ref["kind"] == "Deployment" and ref["apiVersion"] == "apps/v1":
                link(obj, names.get(("Deployment", ref["name"])), "SCALE_TARGET")
        elif kind == "RoleBinding":
            ref = obj["role_ref"]
            if ref.get("kind") == "Role" and ref.get("apiGroup") == "rbac.authorization.k8s.io":
                link(names.get(("Role", ref["name"])), obj, "BINDS_ROLE")
            for subject in obj["subjects"]:
                if (
                    subject["kind"] == "ServiceAccount"
                    and subject.get("namespace", namespace) == namespace
                ):
                    link(obj, names.get(("ServiceAccount", subject["name"])), "GRANTS_SUBJECT")
        elif kind == "PersistentVolumeClaim":
            claim = obj["claim_storage"]
            link(names.get(("StorageClass", claim["storageClassName"])), obj, "PROVISIONS_CLAIM")
            pv = names.get(("PersistentVolume", claim["volumeName"]))
            if pv and pv["claim_ref"].get("uid") == obj["uid"]:
                link(pv, obj, "BOUND_CLAIM")
        elif kind == "NetworkPolicy":
            selector = spec["podSelector"]
            if set(selector) - {"matchLabels"}:
                raise ValueError("Unsupported selector shape in captured policy")
            required = selector.get("matchLabels", {})
            if not required:
                raise ValueError("Expected scoped workload selector")
            for candidate in objects.values():
                if candidate["kind"] == "Pod" and all(
                    candidate["labels"].get(k) == v for k, v in required.items()
                ):
                    link(obj, candidate, "SELECTS_POD")
        elif kind == "HTTPRoute":
            for parent in obj["parents"]:
                ref = parent["parentRef"]
                if (
                    ref.get("namespace", namespace) != namespace
                    or ref.get("kind", "Gateway") != "Gateway"
                ):
                    continue
                gateway = names.get(("Gateway", ref["name"]))
                if not gateway or not any(
                    cond["type"] == "Accepted" and cond["status"] == "True"
                    for cond in parent.get("conditions", [])
                ):
                    continue
                hosts = set(spec.get("hostnames", []))
                if not any(
                    listener.get("hostname") in hosts for listener in gateway["spec"]["listeners"]
                ):
                    continue
                link(gateway, obj, "ACCEPTS_ROUTE")
            for rule in spec.get("rules", []):
                for ref in rule.get("backendRefs", []):
                    if (
                        ref.get("namespace", namespace) == namespace
                        and ref.get("kind", "Service") == "Service"
                    ):
                        link(obj, names.get(("Service", ref["name"])), "CONFIGURES_BACKEND")
    classes = {uid: CLASSES.get(obj["kind"], obj["kind"]) for uid, obj in objects.items()}
    for obj in objects.values():
        for volume in obj.get("volume_claims", []):
            classes[f"{obj['uid']}#/spec/volumes/{volume['index']}"] = "Volume"
    return {
        "cutoff": frame["cutoff"],
        "available_at": frame["available_at"],
        "nodes": classes,
        "edges": [
            {"source": left, "target": right, "relation": relation}
            for left, right, relation in sorted(edges)
        ],
    }
