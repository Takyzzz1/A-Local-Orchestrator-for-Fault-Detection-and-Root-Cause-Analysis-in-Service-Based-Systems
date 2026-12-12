"""Render the pinned upstream Hotel Reservation manifest for an isolated kind cluster."""
import argparse
import csv
import json
from pathlib import Path

import yaml


NAMESPACE = "hotel-pilot"
IMAGES = {
    "deathstarbench/hotel-reservation:latest": "deathstarbench/hotel-reservation:latest",
    "hashicorp/consul:latest": "hashicorp/consul:1.20.2",
    "jaegertracing/all-in-one:latest": "jaegertracing/all-in-one:1.41.0",
    "memcached": "memcached:1.6.33-alpine",
    "mongo:4.4.6": "mongo:4.4.6",
}


def prometheus(image, node_name, retention, replicas):
    config = """
global:
  scrape_interval: 10s
scrape_configs:
  - job_name: pilot-cadvisor
    scheme: https
    metrics_path: /api/v1/nodes/{node_name}/proxy/metrics/cadvisor
    bearer_token_file: /var/run/secrets/kubernetes.io/serviceaccount/token
    tls_config:
      ca_file: /var/run/secrets/kubernetes.io/serviceaccount/ca.crt
    static_configs:
      - targets: [kubernetes.default.svc:443]
    metric_relabel_configs:
      - source_labels: [namespace]
        regex: hotel-pilot
        action: keep
"""
    config = config.format(node_name=node_name)
    return list(yaml.safe_load_all(f"""
apiVersion: v1
kind: ConfigMap
metadata: {{name: pilot-prometheus, namespace: {NAMESPACE}}}
data:
  prometheus.yml: |
{chr(10).join('    ' + line for line in config.strip().splitlines())}
---
apiVersion: v1
kind: ServiceAccount
metadata: {{name: pilot-prometheus, namespace: {NAMESPACE}}}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata: {{name: pilot-prometheus-cadvisor}}
rules:
  - apiGroups: ['']
    resources: [nodes/proxy]
    resourceNames: [{node_name}]
    verbs: [get]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata: {{name: pilot-prometheus-cadvisor}}
roleRef: {{apiGroup: rbac.authorization.k8s.io, kind: ClusterRole, name: pilot-prometheus-cadvisor}}
subjects:
  - {{kind: ServiceAccount, name: pilot-prometheus, namespace: {NAMESPACE}}}
---
apiVersion: apps/v1
kind: Deployment
metadata: {{name: pilot-prometheus, namespace: {NAMESPACE}}}
spec:
  replicas: {replicas}
  selector: {{matchLabels: {{app: pilot-prometheus}}}}
  template:
    metadata: {{labels: {{app: pilot-prometheus}}}}
    spec:
      serviceAccountName: pilot-prometheus
      containers:
        - name: prometheus
          image: {image}
          args: [--config.file=/etc/prometheus/prometheus.yml, --storage.tsdb.retention.time={retention}]
          resources:
            requests: {{cpu: 100m, memory: 96Mi}}
            limits: {{cpu: 500m, memory: 384Mi}}
          volumeMounts:
            - {{name: config, mountPath: /etc/prometheus}}
      volumes:
        - name: config
          configMap: {{name: pilot-prometheus}}
"""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("digests", type=Path)
    parser.add_argument("--node-name", default="logrca-hotel-pilot-control-plane")
    parser.add_argument("--sample-ratio", type=float, default=None)
    parser.add_argument("--max-traces", type=int, default=50000)
    parser.add_argument("--prometheus-retention", default="30m")
    parser.add_argument("--initial-replicas", type=int, default=1)
    args = parser.parse_args()
    with args.digests.open(encoding="utf-8-sig") as stream:
        digests = dict(csv.reader(stream))
    resources = [{"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NAMESPACE}}]
    for p in sorted(args.source.rglob("*.yaml")):
        obj = yaml.safe_load(p.read_text(encoding="utf-8"))
        obj.pop("status", None)
        if obj["kind"] != "PersistentVolume":
            obj["metadata"]["namespace"] = NAMESPACE
        if obj["kind"] == "Deployment":
            spec = obj["spec"]
            spec["replicas"] = args.initial_replicas
            spec["strategy"] = {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1}}
            for container in spec["template"]["spec"]["containers"]:
                source_image = container["image"]
                container["image"] = digests[IMAGES[source_image]]
                command = container.get("command", [])
                if source_image.startswith("deathstarbench/") and command and command[0].startswith("./"):
                    command[0] = "/go/bin/" + command[0][2:]
                if obj["metadata"]["name"] == "jaeger":
                    container["args"] = [f"--memory.max-traces={args.max_traces}"]
                if source_image.startswith("deathstarbench/") and args.sample_ratio is not None:
                    env = container.setdefault("env", [])
                    env[:] = [item for item in env if item.get("name") != "JAEGER_SAMPLE_RATIO"]
                    env.append({"name": "JAEGER_SAMPLE_RATIO", "value": str(args.sample_ratio)})
                if source_image.startswith("mongo:"):
                    container["args"] = ["--wiredTigerCacheSizeGB", "0.25"]
                if source_image.startswith("memcached"):
                    container["args"] = ["-m", "64"]
        resources.append(obj)
    resources.extend(prometheus(digests["prom/prometheus:v3.2.1"], args.node_name, args.prometheus_retention, args.initial_replicas))
    print(json.dumps(dict(apiVersion="v1", kind="List", items=resources)))


if __name__ == "__main__":
    main()
