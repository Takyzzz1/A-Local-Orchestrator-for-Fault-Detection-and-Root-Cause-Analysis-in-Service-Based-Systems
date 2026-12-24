from logrca.prompt_g import allowed_sentences, recommend, validate_narration


def sample(abstain=False):
    return {
        "names": ["cart"],
        "paths": [],
        "stages": {
            "root": {"root": 0, "abstain": abstain, "confidence": 0.92},
            "role": {"rows": []},
            "impact": {"rows": []},
        },
    }


def test_t4_catalog_only():
    result = recommend(sample(), {"family": "cpu", "confidence": 0.91, "accepted": True})
    assert {a["id"] for a in result["actions"]} == {"cpu-capacity", "cpu-profile"}
    assert (
        recommend(sample(), {"family": "invented", "confidence": 0.99, "accepted": True})["actions"]
        == []
    )


def test_t4_respects_abstention():
    result = recommend(sample(True), {"family": "cpu", "confidence": 0.91, "accepted": True})
    assert not result["actions"] and "cart" not in result["conclusion"]


def test_t4_validator_rejects_fabrications():
    result = recommend(sample())
    assert validate_narration({"sentences": allowed_sentences(result)}, result)
    for fake in ("Lỗi tại redis.", "Tin cậy 99%.", "Khởi động lại pod."):
        assert not validate_narration({"sentences": [fake]}, result)
