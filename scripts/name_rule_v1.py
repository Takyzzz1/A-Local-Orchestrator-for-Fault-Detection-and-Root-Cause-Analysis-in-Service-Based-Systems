"""Frozen name-only L1 classification rule."""

import re


RULES = (
    (r"(^|[-_])(auth|security|verification-code)($|[-_])", "security"),
    (r"frontend|front-end|gateway|dashboard|^ts-admin", "edge-api"),
    (r"mongo|mysql|redis|(^|-)db($|-)", "data"),
    (r"rabbitmq|queue", "messaging"),
    (r"exporter|notification|loadgenerator|config|news", "support"),
    (r"catalog|cart|order|checkout|payment|shipping|travel|route|station|train|food|seat|preserve|ticket|currency|recommendation|consign", "business"),
)


def classify(name: str) -> tuple[str, bool]:
    """Return the first matching L1 and whether multiple rules matched."""
    matches = [label for pattern, label in RULES if re.search(pattern, name)]
    return (matches[0], len(matches) > 1) if matches else ("unknown", False)
