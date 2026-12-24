"""Transform a trusted API capture into a sanitized V3 snapshot."""

from hashlib import sha256

from logrca.e2e import instant


def sanitize_snapshot(items, observed_at, salt):
    instant(observed_at, "snapshot available_at")
    if not salt:
        raise ValueError("A bundle-local UID salt is required")

    def alias(uid):
        return "e-" + sha256(salt + uid.encode()).hexdigest()[:20]

    def reference(value):
        uid = (value or {}).get("uid")
        return {"uid": alias(uid)} if isinstance(uid, str) and uid else None

    snapshot = []
    for item in items:
        if item.get("kind") == "Secret":
            continue
        meta = item.get("metadata", {})
        target = reference(meta)
        if not target:
            continue
        obj = {
            "kind": item.get("kind"),
            "apiVersion": item.get("apiVersion"),
            "kind_trusted": True,
            "available_at": observed_at,
            "metadata": target,
        }
        target["ownerReferences"] = [
            ref for v in (meta.get("ownerReferences") or []) if (ref := reference(v))
        ]
        if obj["kind"] == "EndpointSlice":
            obj["endpoints"] = [
                {"targetRef": ref}
                for ep in (item.get("endpoints") or [])
                if (ref := reference(ep.get("targetRef")))
            ]
        snapshot.append(obj)
    return snapshot, alias
