# Frozen L1 service-name rule v1

File: `scripts/name_rule_v1.py`
SHA-256: `907634b50abaadca34eeb36e4f0885adc6d4ae38254d98b9f6acb9e290a8752e`

First regex match determines L1. Multiple matches set the review flag. No match yields `unknown`. Matching is case-sensitive and uses the canonical service name.

| Order | L1 | Regex |
|---:|---|---|
| 1 | security | `(^\|[-_])(auth\|security\|verification-code)($\|[-_])` |
| 2 | edge-api | `frontend\|front-end\|gateway\|dashboard\|^ts-admin` |
| 3 | data | `mongo\|mysql\|redis\|(^\|-)db($\|-)` |
| 4 | messaging | `rabbitmq\|queue` |
| 5 | support | `exporter\|notification\|loadgenerator\|config\|news` |
| 6 | business | `catalog\|cart\|order\|checkout\|payment\|shipping\|travel\|route\|station\|train\|food\|seat\|preserve\|ticket\|currency\|recommendation\|consign` |
