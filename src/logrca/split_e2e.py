"""Shared split roster checks; the application ID is canonical across sources."""


def check_roster(rows, held_sources=(), held_families=()):
    by_family, by_key = {}, {}
    for row in rows:
        family, key, split = (row[k] for k in ("canonical_application", "incident_key", "split"))
        if not all(isinstance(x, str) and x.strip() for x in (family, key, split)):
            raise ValueError("Empty application, key or split")
        if split not in {"train", "validation", "test"}:
            raise ValueError("Unknown roster split")
        if family in held_families or row["source"] in held_sources:
            if split != "test":
                raise ValueError("Held application or source entered development")
        if by_family.setdefault(family, split) != split or by_key.setdefault(key, split) != split:
            raise ValueError("Application family or incident key crosses splits")
    return True
