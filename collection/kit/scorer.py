from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from collection.kit.label_seal import scorer_decrypt


def score_case(prediction_path: Path, label_path: Path, expected_label_sha256: str,
               secret_key_path: Path, audit_path: Path, output_path: Path,
               age_exe: str = "age") -> dict[str, Any]:
    """Hash and freeze the prediction before the sole supported label decrypt."""
    prediction_bytes = prediction_path.read_bytes()
    prediction_sha = hashlib.sha256(prediction_bytes).hexdigest()
    order_record = {"prediction_sha256": prediction_sha,
                    "prediction_path": prediction_path.name,
                    "ordering": "prediction hash recorded before label decryption"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    order_path = output_path.with_suffix(output_path.suffix + ".prediction-hash.json")
    order_path.write_text(json.dumps(order_record, indent=2) + "\n", encoding="utf-8")
    prediction = json.loads(prediction_bytes.decode("utf-8"))
    label = scorer_decrypt(label_path, expected_label_sha256, secret_key_path, audit_path, age_exe)
    ranking = prediction.get("ranking", prediction.get("P1_ranking", []))
    ids = [str(item.get("service", item.get("serviceName", item.get("entity_id", ""))))
           for item in ranking]
    target = str(label["service"])
    result = {"case_id": label["case_id"], "prediction_sha256": prediction_sha,
              "target_service_rank": ids.index(target) + 1 if target in ids else None,
              "sham_alert": bool(prediction.get("alert", False)) if label.get("fault") == "SHAM" else None,
              "label_hash_verified": True}
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
