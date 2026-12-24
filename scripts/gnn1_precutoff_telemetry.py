"""Extract earlier probe observations without reusing the label witness."""
from dataclasses import replace
import math

import torch


HORIZONS = (60, 300, 900)
ACCESS_FEATURES = ("authorization_missing", "authorization_allowed", "authorization_denied")
CONSUMER_STATES = ("missing", "ready", "config_startup_error")
CONSUMER_FEATURES = tuple(f"consumer_{state}" for state in CONSUMER_STATES)
HEALTH_FEATURES = ("route_controller_health_missing", "route_controller_health_ok", "route_controller_health_failed")
RBAC_FEATURES = ("rbac_structure_missing", "rbac_structure_nonempty", "rbac_structure_empty")
DEPENDENCY_FEATURES = ("dependency_check_missing", "dependency_check_ok", "dependency_check_failed")
JOINT_PROBE_FEATURES = ("joint_probe_missing", "joint_probe_ok", "joint_probe_failed")
CHANNELS = ("service_probe", "pod_readiness", "deployment_availability")
FEATURES = tuple(
    f"{channel}_{seconds}s_{stat}"
    for channel in CHANNELS for seconds in HORIZONS
    for stat in ("observed", "failure_count", "last_failure_age")
)


def observations(trace, item):
    """Use earlier periodic samples for the exact target UID; skip every terminal witness."""
    uid, cls = item["target_entity_id"], item["target_entity_class"]
    result = []
    for samples in trace.get("samples", {}).values():
        for sample in samples[:-1]:
            observed, available = sample["observed_at"], sample["available_at"]
            if not math.isfinite(observed) or not math.isfinite(available) or observed > available:
                raise ValueError("Invalid probe observation timing")
            if cls == "KubernetesService" and sample["service_uid"] == uid:
                probe = sample["probe"]
                if probe in ("success", "no_response"):
                    result.append(("service_probe", observed, available, probe == "no_response"))
            elif cls == "Pod":
                for pod in sample["pods"]:
                    if pod["uid"] == uid and type(pod["ready"]) is bool:
                        result.append(("pod_readiness", observed, available, not pod["ready"]))
            elif cls == "Deployment" and sample["deployment_uid"] == uid:
                if type(sample["available_replicas"]) is int:
                    result.append(("deployment_availability", observed, available,
                                   sample["available_replicas"] == 0))
    return result


def window_values(events, cutoff):
    values = []
    for channel in CHANNELS:
        for horizon in HORIZONS:
            seen = [event for event in events
                    if event[0] == channel and cutoff - horizon <= event[1] <= event[2] < cutoff]
            failures = [event[1] for event in seen if event[3]]
            values.extend((float(bool(seen)), math.log1p(len(failures)),
                           (cutoff - max(failures)) / horizon if failures else 0.0))
    return values


def augment(history, item, trace):
    if (trace["split"], trace["group_id"]) != (item["split"], item["group_id"]):
        raise ValueError("Telemetry source split or group differs from history")
    events = observations(trace, item)
    result = []
    for frame, window in zip(history, item["windows"], strict=True):
        cutoff = window["cutoff"]
        if cutoff > item["prediction_time"]:
            raise ValueError("Feature snapshot crosses prediction time")
        extra = frame.node_features.new_zeros((len(frame.node_features), len(FEATURES)))
        extra[frame.target_rows] = extra.new_tensor(window_values(events, cutoff))
        result.append(replace(frame, node_features=torch.cat((frame.node_features, extra), dim=1)))
    return tuple(result)


def authorization_at(trace, uid, cutoff):
    eligible = []
    for probe in trace.get("early_authorization_observations", {}).values():
        if probe["service_account_uid"] != uid:
            continue
        observed, available = probe["observed_at"], probe["available_at"]
        allowed = probe["permission_allowed"]
        if not math.isfinite(observed) or not math.isfinite(available) or observed > available or type(allowed) is not bool:
            raise ValueError("Invalid early authorization observation")
        if cutoff - 60 <= observed <= available < cutoff:
            eligible.append((available, allowed))
    return max(eligible, key=lambda entry: entry[0])[1] if eligible else None


def augment_authorization(history, item, trace, *, observed):
    result = []
    for frame, window in zip(history, item["windows"], strict=True):
        cutoff = window["cutoff"]
        if cutoff > item["prediction_time"]:
            raise ValueError("Authorization feature snapshot crosses prediction time")
        allowed = None
        if observed and item["target_entity_class"] == "ServiceAccount":
            allowed = authorization_at(trace, item["target_entity_id"], cutoff)
        extra = frame.node_features.new_zeros((len(frame.node_features), len(ACCESS_FEATURES)))
        extra[:, 0] = 1
        extra[frame.target_rows] = extra.new_tensor([allowed is None, allowed is True, allowed is False])
        result.append(replace(frame, node_features=torch.cat((frame.node_features, extra), dim=1)))
    return tuple(result)


def augment_consumer(history, item, trace, *, observed):
    from prepare_gnn1_config_context import select_consumer_state

    observations = trace.get("early_consumer_observations", {})
    result = []
    for frame, window in zip(history, item["windows"], strict=True):
        state = "missing"
        if observed and observations and item["target_entity_class"] in ("ConfigMap", "Secret"):
            _, key, phase, block, index = window["source_pointer"].split("/")
            source = trace[key][phase][block][int(index)]
            cutoff = window["cutoff"]
            if source["cutoff"] != cutoff or cutoff > item["prediction_time"]:
                raise ValueError("Configuration context frame crosses the prediction cutoff")
            _, state, _, _ = select_consumer_state(source, observations, item["target_entity_id"], cutoff)
        extra = frame.node_features.new_zeros((len(frame.node_features), len(CONSUMER_STATES)))
        extra[:, 0] = 1
        extra[frame.target_rows] = extra.new_tensor([state == value for value in CONSUMER_STATES])
        result.append(replace(frame, node_features=torch.cat((frame.node_features, extra), dim=1)))
    return tuple(result)


def route_controller_health_at(trace, item, cutoff):
    uid, cls = item["target_entity_id"], item["target_entity_class"]
    if cls == "Route":
        candidates = [
            (probe["observed_at"], probe["available_at"], 200 <= probe["observed_http_status"] < 300)
            for phase in ("normal", "fault", "recovery")
            for probe in trace.get(phase, {}).get("runtime_metrics", [])
            if probe.get("route_id") == uid and type(probe.get("observed_http_status")) is int
            and 100 <= probe["observed_http_status"] <= 599
        ]
    elif cls in ("DaemonSet", "StatefulSet"):
        candidates = [
            (probe["observed_at"], probe["available_at"], probe["observed_ready_count"] > 0)
            for probe in trace.get("early_controller_availability", {}).values()
            if (probe.get("uid"), probe.get("class")) == (uid, cls)
            and type(probe.get("observed_ready_count")) is int and probe["observed_ready_count"] >= 0
        ]
    else:
        return None
    eligible = [(available, healthy) for observed, available, healthy in candidates
                if cutoff - 60 <= observed <= available < cutoff]
    return max(eligible, key=lambda event: event[0])[1] if eligible else None


def augment_route_controller(history, item, trace, *, observed):
    result = []
    for frame, window in zip(history, item["windows"], strict=True):
        cutoff = window["cutoff"]
        if cutoff > item["prediction_time"]:
            raise ValueError("Health feature snapshot crosses prediction time")
        state = route_controller_health_at(trace, item, cutoff) if observed else None
        extra = frame.node_features.new_zeros((len(frame.node_features), len(HEALTH_FEATURES)))
        extra[:, 0] = 1
        extra[frame.target_rows] = extra.new_tensor([state is None, state is True, state is False])
        result.append(replace(frame, node_features=torch.cat((frame.node_features, extra), dim=1)))
    return tuple(result)


def rbac_structure_at(trace, item, window):
    cls, uid, cutoff = item["target_entity_class"], item["target_entity_id"], window["cutoff"]
    if cls == "RoleBinding":
        _, phase_key, phase, frames_key, index = window["source_pointer"].split("/")
        frame = trace[phase_key][phase][frames_key][int(index)]
        if frame["cutoff"] != cutoff or not frame["observed_at"] <= frame["available_at"] < cutoff:
            raise ValueError("RBAC topology is unavailable at the cutoff")
        for obj in frame["objects"]:
            if (obj["kind"], obj["uid"]) == (cls, uid) and isinstance(obj.get("subjects"), list):
                return bool(obj["subjects"])
    if cls == "Role":
        matches = [
            (probe["available_at"], probe["rule_count"] > 0)
            for probe in trace.get("early_role_observations", {}).values()
            if probe["role_uid"] == uid and type(probe["rule_count"]) is int and probe["rule_count"] >= 0
            and cutoff - 60 <= probe["observed_at"] <= probe["available_at"] < cutoff
        ]
        if matches:
            return max(matches, key=lambda probe: probe[0])[1]
    return None


def augment_rbac_structure(history, item, trace, *, observed):
    result = []
    for frame, window in zip(history, item["windows"], strict=True):
        if window["cutoff"] > item["prediction_time"]:
            raise ValueError("RBAC feature snapshot crosses prediction time")
        state = rbac_structure_at(trace, item, window) if observed else None
        extra = frame.node_features.new_zeros((len(frame.node_features), len(RBAC_FEATURES)))
        extra[:, 0] = 1
        extra[frame.target_rows] = extra.new_tensor([state is None, state is True, state is False])
        result.append(replace(frame, node_features=torch.cat((frame.node_features, extra), dim=1)))
    return tuple(result)


def dependency_check_at(trace, item, window):
    cls, uid, cutoff = item["target_entity_class"], item["target_entity_id"], window["cutoff"]
    if cls == "Certificate":
        checks = [
            (probe["available_at"], probe["hostname_verified"])
            for phase in ("normal", "fault", "recovery")
            for probe in trace.get(phase, {}).get("runtime_metrics", [])
            if probe.get("peer_sha256") and uid == f"{item['group_id']}/certificate/{probe['peer_sha256']}"
            and type(probe.get("hostname_verified")) is bool
            and cutoff - 60 <= probe["observed_at"] <= probe["available_at"] < cutoff
        ]
        return max(checks, key=lambda event: event[0])[1] if checks else None
    if cls == "HorizontalPodAutoscaler":
        _, phases, phase, frames, index = window["source_pointer"].split("/")
        frame = trace[phases][phase][frames][int(index)]
        if frame["cutoff"] != cutoff or not frame["observed_at"] <= frame["available_at"] < cutoff:
            raise ValueError("Scale-target snapshot is unavailable at the cutoff")
        hpa = next((obj for obj in frame["objects"] if (obj["kind"], obj["uid"]) == (cls, uid)), None)
        if hpa:
            ref = hpa.get("spec", {}).get("scaleTargetRef", {})
            # Current collector enumerates Deployment in each observed fixture namespace.
            if ref.get("apiVersion") == "apps/v1" and ref.get("kind") == "Deployment" and ref.get("name"):
                return any(obj["kind"] == "Deployment" and (obj["name"], obj["namespace"]) == (
                    ref["name"], hpa["namespace"]
                ) for obj in frame["objects"])
    return None


def augment_dependency_check(history, item, trace, *, observed):
    result = []
    for frame, window in zip(history, item["windows"], strict=True):
        if window["cutoff"] > item["prediction_time"]:
            raise ValueError("Dependency check crosses the prediction cutoff")
        state = dependency_check_at(trace, item, window) if observed else None
        extra = frame.node_features.new_zeros((len(frame.node_features), len(DEPENDENCY_FEATURES)))
        extra[:, 0] = 1
        extra[frame.target_rows] = extra.new_tensor([state is None, state is True, state is False])
        result.append(replace(frame, node_features=torch.cat((frame.node_features, extra), dim=1)))
    return tuple(result)


def joint_probe_at(trace, item, cutoff):
    cls, uid = item["target_entity_class"], item["target_entity_id"]
    if cls not in ("Gateway", "Ingress", "NetworkPolicy", "Namespace"):
        return None
    matches = []
    for phase in trace.get("phases", {}).values():
        probe = phase.get("earlier_probe")
        if not probe or (probe["class"], probe["uid"]) != (cls, uid):
            continue
        if not cutoff - 60 <= probe["observed_at"] <= probe["available_at"] < cutoff:
            continue
        if cls == "Namespace":
            result = probe.get("create_admitted")
        elif cls == "NetworkPolicy" and probe.get("witness_status") == 200 and "routed_status" in probe:
            result = probe["routed_status"] == 200 if probe["routed_status"] in (200, None) else None
        elif probe.get("direct_status") == 200 and probe.get("routed_status") in (200, 404, 502, 503):
            result = probe["routed_status"] == 200
        else:
            result = None
        if type(result) is bool:
            matches.append((probe["available_at"], result))
    return max(matches, key=lambda entry: entry[0])[1] if matches else None


def augment_joint_probe(history, item, trace, *, observed):
    result = []
    for frame, window in zip(history, item["windows"], strict=True):
        cutoff = window["cutoff"]
        if cutoff > item["prediction_time"]:
            raise ValueError("Earlier probe crosses prediction time")
        state = joint_probe_at(trace, item, cutoff) if observed else None
        extra = frame.node_features.new_zeros((len(frame.node_features), len(JOINT_PROBE_FEATURES)))
        extra[:, 0] = 1
        extra[frame.target_rows] = extra.new_tensor([state is None, state is True, state is False])
        result.append(replace(frame, node_features=torch.cat((frame.node_features, extra), dim=1)))
    return tuple(result)
