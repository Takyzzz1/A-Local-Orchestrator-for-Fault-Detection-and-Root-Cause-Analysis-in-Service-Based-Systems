"""Resolve exact measured incident topology for controlled loopback and scheduled workloads."""

from __future__ import annotations

import math

TLS = "tls-certificate-name-mismatch"
ROUTE = "loopback-route-target-path-mismatch"
CRON = "scheduled-container-exit-cronjob-outcome"
RUNTIME_SCENARIOS = {TLS, ROUTE, CRON}


def runtime_frame(trace, scenario, phase, index):
    sample = trace[phase]
    observation = sample["runtime_metrics"][index]
    observed, available, cutoff = (
        observation[k] for k in ("observed_at", "available_at", "cutoff")
    )
    if (
        not all(math.isfinite(t) for t in (observed, available, cutoff))
        or not observed <= available < cutoff
        or cutoff >= sample["observed_at"]
    ):
        raise ValueError("Runtime topology or telemetry crosses the outcome witness")
    if scenario == TLS:
        cert = f"{trace['group_id']}/certificate/{observation['peer_sha256']}"
        app = observation["application_entity_id"]
        task = observation["task_entity_id"]
        if (cert, app, task) != (
            sample["certificate_entity_id"],
            sample["application_entity_id"],
            sample["task_entity_id"],
        ) or observation["peer_sha256"] != sample["observed_peer_fingerprint"]:
            raise ValueError("Measured TLS identities differ from the outcome")
        nodes = {cert: "Certificate", app: "Application", task: "Task"}
        edges = [(app, cert, "PRESENTS_CERTIFICATE"), (task, app, "REQUESTS_APPLICATION")]
        columns = ("tcp_connect_seconds", "tls_handshake_seconds")
        values = observation["feature_values"]
    elif scenario == ROUTE:
        route, app = observation["route_id"], observation["application_id"]
        if (route, app) != (sample["route_id"], sample["application_id"]) or (
            observation["observed_backend_path"] != sample["destination_path"]
        ):
            raise ValueError("Measured route or receiver differs from the exact witness")
        nodes = {route: "Route", app: "Application"}
        edges = [(route, app, "FORWARDS_TO_APPLICATION")]
        columns = ("routed_response_seconds",)
        values = observation["feature_values"]
    elif scenario == CRON:
        container, pod, job, cron = (
            observation[k] for k in ("container_id", "pod_uid", "job_uid", "cronjob_uid")
        )
        if (container, pod, job, cron) != tuple(
            sample[k]
            for k in (
                "container_id",
                "pod_uid",
                "job_uid",
                "cronjob_uid",
            )
        ):
            raise ValueError("Runtime ownership differs from exact scheduled outcome")
        nodes = {container: "Container", pod: "Pod", job: "Job", cron: "CronJob"}
        edges = [
            (cron, job, "SCHEDULED_JOB"),
            (job, pod, "OWNS_JOB_POD"),
            (pod, container, "RUNS_CONTAINER"),
        ]
        columns = ("cpu_ticks", "rss_bytes")
        values = {key: observation[key] for key in columns}
    else:
        raise ValueError("Unsupported runtime topology scenario")
    if (
        any(not isinstance(uid, str) or not uid for uid in nodes)
        or any(left == right for left, right, _ in edges)
        or set(values) != set(columns)
        or any(not math.isfinite(x) or x < 0 for x in values.values())
    ):
        raise ValueError("Invalid runtime measurement or exact topology identifiers")
    return {
        "nodes": nodes,
        "edges": edges,
        "observed_at": observed,
        "available_at": available,
        "cutoff": cutoff,
        "feature_columns": columns,
        "feature_values": values,
    }
