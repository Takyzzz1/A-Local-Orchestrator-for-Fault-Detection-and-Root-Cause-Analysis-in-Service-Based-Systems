"""Score observed action candidates when verified training artifacts are available."""

from dataclasses import dataclass

import torch
from torch import nn


class ActionRanker(nn.Module):
    def __init__(self, context_width, action_width, hidden=32):
        super().__init__()
        self.context = nn.Linear(context_width, hidden)
        self.action = nn.Linear(action_width, hidden)
        self.score = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, context, actions, eligible):
        if actions.ndim != 2 or eligible.shape != actions.shape[:1] or eligible.dtype != torch.bool:
            raise ValueError("expected action vectors and a boolean candidate mask")
        expanded = self.context(context).expand(len(actions), -1)
        scores = self.score(torch.cat((expanded, self.action(actions)), -1)).flatten()
        return scores.masked_fill(~eligible, -torch.inf)


@dataclass(frozen=True)
class ActionResult:
    status: str
    ranked: tuple[tuple[str, float], ...] = ()


@torch.no_grad()
def recommend(model, context, actions, candidate_ids, eligible):
    if model is None:
        return ActionResult("unavailable")
    if len(candidate_ids) != len(actions):
        raise ValueError("candidate IDs and action vectors differ in length")
    if not bool(eligible.any()):
        return ActionResult("no_evidenced_candidate")
    model.eval()
    score = model(context, actions, eligible)
    return ActionResult(
        "available",
        tuple(
            (candidate_ids[i], float(score[i]))
            for i in score.argsort(descending=True).tolist()
            if bool(eligible[i])
        ),
    )


def masked_action_loss(scores, eligible, verified_target):
    """Listwise cross entropy over evidence-bearing candidates and a verified target."""
    if scores.ndim != 1 or eligible.shape != scores.shape or eligible.dtype != torch.bool:
        raise ValueError("invalid action score or eligibility shape")
    if not 0 <= verified_target < len(scores) or not bool(eligible[verified_target]):
        raise ValueError("verified target must identify an eligible action")
    valid = scores[eligible]
    if not bool(torch.isfinite(valid).all()):
        raise ValueError("action scores for eligible candidates must be finite")
    return torch.logsumexp(valid, dim=0) - scores[verified_target]


def action_training_step(
    model, optimizer, context, actions, eligible, target, *, verified_evidence_ids
):
    """Update from an explicitly verified, evidenced action example."""
    if not verified_evidence_ids or not all(
        isinstance(x, str) and x.strip() for x in verified_evidence_ids
    ):
        raise ValueError("verified action evidence is required")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = masked_action_loss(model(context, actions, eligible), eligible, target)
    loss.backward()
    optimizer.step()
    return float(loss.detach())
