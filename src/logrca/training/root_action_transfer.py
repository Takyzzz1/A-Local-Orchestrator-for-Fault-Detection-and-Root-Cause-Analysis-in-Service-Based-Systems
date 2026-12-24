"""Evidence-scoped root/action pair ranking over actual upstream features."""

import torch
from torch import nn


def ranking_fields(logits, mask):
    if (
        logits.ndim != 2
        or mask.shape != logits.shape[:1]
        or mask.dtype != torch.bool
        or not mask.any()
    ):
        raise ValueError("Expected candidate×seed logits and an eligible candidate mask")
    if not torch.isfinite(logits[mask]).all():
        raise ValueError("Eligible logits must be finite")
    valid = logits[mask]
    probabilities = valid.softmax(0)
    indices = mask.nonzero().flatten()
    ranks = torch.zeros_like(logits, dtype=torch.long)
    columns = torch.arange(logits.shape[1], device=logits.device)
    ranks[indices[valid.argsort(dim=0, descending=True)], columns] = torch.arange(
        1, len(indices) + 1, device=logits.device
    )[:, None].expand(-1, logits.shape[1])
    probs = torch.zeros_like(logits)
    probs[mask] = probabilities
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(0)
    return probs, ranks, entropy


class RootActionRanker(nn.Module):
    """Project evidence-bearing upstream blocks and rank compatible pairs."""

    def __init__(self, root_width, action_width, hidden=32):
        super().__init__()
        self.root = nn.Linear(root_width, hidden)
        self.action = nn.Linear(action_width, hidden)
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, roots, actions, pairs, eligible):
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or pairs.dtype != torch.long
            or eligible.shape != pairs.shape[:1]
            or eligible.dtype != torch.bool
        ):
            raise ValueError("Expected root/action index pairs and a boolean mask")
        if pairs.numel() and (
            pairs.min() < 0 or pairs[:, 0].max() >= len(roots) or pairs[:, 1].max() >= len(actions)
        ):
            raise ValueError("Candidate pair index out of range")
        root = self.root(roots)[pairs[:, 0]]
        action = self.action(actions)[pairs[:, 1]]
        return (
            self.head(torch.cat((root, action), dim=-1))
            .flatten()
            .masked_fill(~eligible, -torch.inf)
        )


def pair_loss(scores, eligible, verified_positive, verified_negative):
    """Marginal listwise loss. Missing action records contribute no supervision."""
    if scores.ndim != 1 or any(
        mask.shape != scores.shape or mask.dtype != torch.bool
        for mask in (eligible, verified_positive, verified_negative)
    ):
        raise ValueError("Invalid action supervision masks")
    supervised = verified_positive | verified_negative
    if (
        (supervised & ~eligible).any()
        or (verified_positive & verified_negative).any()
        or not verified_positive.any()
        or not verified_negative.any()
    ):
        raise ValueError("Need eligible verified positives and explicit contrast evidence")
    if not torch.isfinite(scores[supervised]).all():
        raise ValueError("Nonfinite supervised score")
    return torch.logsumexp(scores[supervised], 0) - torch.logsumexp(scores[verified_positive], 0)


def join_action(snapshot, action):
    """Check provenance and strict causal scope before making an action example."""
    if any(
        not action.get(key)
        for key in ("action_id", "target_entity_id", "evidence_tier", "source_ref")
    ):
        raise ValueError("Incomplete action evidence")
    if action["evidence_tier"] not in {"executed", "published_reference"}:
        raise ValueError("Unknown evidence tier")
    if any(
        not action.get(key) or action[key] != snapshot.get(key)
        for key in ("incident_id", "capture_scope")
    ):
        raise ValueError("Action belongs to another incident or capture")
    if action.get("action_time") is None or snapshot["cutoff"] >= action["action_time"]:
        raise ValueError("Prediction must precede the action")
    if action.get("deployment_id") != snapshot.get("deployment_id"):
        raise ValueError("Deployment mismatch")
    return [
        row["entity_id"]
        for row in snapshot["candidates"]
        if row["mask"] and row["entity_id"] == action["target_entity_id"]
    ]


def root_vectors(snapshot, *, top_k=5):
    """Read the learned GNN2 export with causal side inputs and checkpoint-derived widths."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    selected = sorted(
        (row for row in snapshot["candidates"] if row["mask"]), key=lambda row: row["rank"]
    )[:top_k]
    if not selected:
        raise ValueError("No ranked root candidate")
    features = []
    keys = (
        "ranking_logits",
        "masked_probabilities",
        "gnn0_prefix_context",
        "gnn1_temporal",
        "dkg_features",
        "evidence_features",
    )
    for row in selected:
        hidden = torch.as_tensor(row["gnn2_hidden"], dtype=torch.float32)
        if list(hidden.shape) != snapshot["dimensions"]["gnn2_hidden"]:
            raise ValueError("GNN2 hidden representation differs from tensor contract")
        features.append(
            torch.cat(
                [
                    hidden.flatten(),
                    *[torch.as_tensor(row[key], dtype=torch.float32) for key in keys],
                    torch.tensor([row["gnn1_anomaly"]], dtype=torch.float32),
                ]
            )
        )
    return [row["entity_id"] for row in selected], torch.stack(features)


def assemble_pairs(snapshot, actions, *, top_k=5, for_training=False):
    """Assemble an evidence-only batch. Outcomes and action timestamps never enter vectors."""
    if for_training:
        provenance = snapshot.get("training_provenance", {})
        policy = provenance.get("policy")
        groups = [
            snapshot.get(key) for key in ("incident_id", "capture_scope", "application_family")
        ]
        if (
            not snapshot.get("eligible_for_training")
            or policy not in {"grouped_oof", "independent_frozen"}
            or not all(groups)
        ):
            raise ValueError("Missing certified grouped OOF or independent upstream provenance")
        checked = list(zip(("incident", "capture", "application_family"), groups))
        if snapshot.get("deployment_id"):
            checked.append(("deployment", snapshot["deployment_id"]))
        for key, group in checked:
            fitted = provenance.get("fitted_groups", {}).get(key)
            if not isinstance(fitted, list) or group in fitted:
                raise ValueError("Upstream fit scope overlaps the action example or is unverified")
        refs = provenance.get("checkpoint_sha256", [])
        if not refs or not all(
            isinstance(ref, str)
            and len(ref) == 64
            and all(char in "0123456789abcdef" for char in ref)
            for ref in refs
        ):
            raise ValueError("Missing valid upstream checkpoint checksums")
    ids, roots = root_vectors(snapshot, top_k=top_k)
    action_vectors, pairs, action_ids = [], [], []
    for action in actions:
        targets = join_action(snapshot, action)
        if not targets or targets[0] not in ids:
            continue
        if not action.get("encoder_provenance") or "embedding" not in action:
            raise ValueError("Action embedding must have encoder provenance")
        embedding = torch.as_tensor(action["embedding"], dtype=roots.dtype)
        if embedding.ndim != 1 or not embedding.numel() or not torch.isfinite(embedding).all():
            raise ValueError("Invalid action representation")
        pairs.append((ids.index(targets[0]), len(action_vectors)))
        action_vectors.append(embedding)
        action_ids.append(action["action_id"])
    return dict(
        root_ids=ids,
        roots=roots,
        action_ids=action_ids,
        actions=torch.stack(action_vectors) if action_vectors else None,
        pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 2),
        eligible=torch.ones(len(pairs), dtype=torch.bool),
    )
