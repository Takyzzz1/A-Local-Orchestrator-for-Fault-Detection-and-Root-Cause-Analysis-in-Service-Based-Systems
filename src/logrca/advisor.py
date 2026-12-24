"""Read-only recommendations keyed by allowlisted Kubernetes evidence codes."""

CATALOG = {
    "ImagePullBackOff": (
        "Đối chiếu image digest và chính sách pull với bản triển khai đã duyệt",
        "debug-pods",
    ),
    "OOMKilled": ("Kiểm tra mức sử dụng bộ nhớ quanh thời điểm container dừng", "debug-pods"),
    "CPUThrottled": ("Đối chiếu throttling với biểu đồ tải và giới hạn CPU", "debug-pods"),
    "Unhealthy": ("Kiểm tra mốc readiness và sự trùng khớp với probe đã khai báo", "debug-pods"),
    "FailedMount": (
        "Đối chiếu tham chiếu volume, PVC, StorageClass và cấu hình nguồn",
        "debug-pods",
    ),
    "FailedScheduling": ("Đối chiếu yêu cầu tài nguyên, taint và lý do scheduling", "debug-pods"),
    "FailedCreate": (
        "Kiểm tra điều kiện admission và quyền được duyệt trong audit log",
        "debug-pods",
    ),
    "FailedGetResourceMetric": (
        "Đối chiếu metric đầu vào và hiện trạng scale target của HPA",
        "debug-pods",
    ),
    "FailedToCreateEndpoint": (
        "Đối chiếu selector của Service với các endpoint được quan sát",
        "debug-service",
    ),
    "DNSUnavailable": (
        "Đối chiếu tình trạng phân giải tên từ probes đã thu và thời điểm thay đổi",
        "debug-service",
    ),
    "NetworkPolicyDenied": (
        "Đối chiếu đường phụ thuộc đã đo với chính sách đã duyệt",
        "debug-service",
    ),
    "CertificateNotReady": (
        "Đối chiếu trạng thái chứng thư, thời hạn và danh tính dịch vụ",
        "debug-service",
    ),
    "BackendUnavailable": (
        "Đối chiếu backend, endpoint sẵn sàng và khả dụng của phụ thuộc",
        "debug-service",
    ),
    "DiskPressure": ("Xem thời điểm cảnh báo dung lượng và tác vụ sở hữu tài nguyên", "debug-pods"),
    "DependencyTimeout": (
        "Đối chiếu thời điểm timeout với probe phụ thuộc và biến động tải",
        "debug-service",
    ),
}
DOCS = {
    "debug-pods": "https://kubernetes.io/docs/tasks/debug/debug-application/debug-pods/",
    "debug-service": "https://kubernetes.io/docs/tasks/debug/debug-application/debug-service/",
}


def recommendations(graph, impact=None):
    seen = set()
    actions = []
    for e in graph["evidence"]["events"]:
        code = e.get("reason")
        if code not in CATALOG or (e["uid"], code) in seen:
            continue
        seen.add((e["uid"], code))
        msg, doc = CATALOG[code]
        actions.append(
            {
                "action": msg,
                "evidence": e,
                "source_url": DOCS[doc],
                "risk": "read_only_review",
                "calibrated_confidence": None,
                "requires_human_confirmation": True,
            }
        )
    if not actions:
        actions.append(
            {
                "action": "Đối chiếu bằng chứng của thực thể và dòng thời gian thay đổi.",
                "evidence": {
                    "resolved_types": sum(n["type"] is not None for n in graph["nodes"]),
                    "cutoff_references": len(graph["edges"]),
                },
                "risk": "read_only_review",
                "requires_human_confirmation": True,
            }
        )
    inspection_order = []
    if impact and impact["candidate_root_uid"] is not None:
        root = impact["candidate_root_uid"]
        ranked = sorted(
            (n for n in impact["nodes"] if n["uid"] != root and n["graph_score"] is not None),
            key=lambda n: (-n["graph_score"], n["uid"]),
        )
        inspection_order = [root, *(n["uid"] for n in ranked)]
        priority = {uid: i for i, uid in enumerate(inspection_order)}
        actions.sort(key=lambda a: priority.get(a["evidence"].get("uid"), len(priority)))
    return {
        "actions": actions,
        "executes_actions": False,
        "inspection_order": inspection_order,
        "inspection_source": "baseline_graph_score" if inspection_order else None,
    }
