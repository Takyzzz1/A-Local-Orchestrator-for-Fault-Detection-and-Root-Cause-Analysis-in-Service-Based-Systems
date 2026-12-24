"""Local in-memory service. Uploads are never written to disk."""

import hashlib
import json
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from logrca.e2e import VERSION, analyze
from logrca.preprocess import VERSION as PREPROCESS
from logrca.app_wiring import checkpoint_manifest
from logrca.app_v3_routes import router as v3_router
from logrca import workbench_evidence

BODY_LIMIT = 4 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "web/e2e-v3/index.html"
V3_UI = ROOT / "web/logrca-v3"
VENDOR_UI = ROOT / "web/vendor"
LLM_UI = ROOT / "web/llm"
app = FastAPI(title="LogRCA V3", docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(v3_router)


@app.get("/v3/", include_in_schema=False)
def rcaeval_workbench():
    return FileResponse(V3_UI / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/v3/workbench/sample")
def workbench_sample(model: str = "P1", edge: str = "normal"):
    from logrca.workbench_d4 import sample

    try:
        result = sample(model, edge)
        workbench_evidence.publish(result, result.get("telemetry"))
        return result
    except (ValueError, KeyError, OSError) as error:
        return JSONResponse({"detail": str(error)}, status_code=422)


@app.get("/api/v3/workbench/selfcheck")
def workbench_selfcheck():
    from logrca.workbench_d4 import selfcheck

    return selfcheck()


@app.get("/api/v3/workbench/evidence/{key}/{section}")
def workbench_evidence_view(key: str, section: str):
    return JSONResponse(
        workbench_evidence.read(key, section), headers={"Cache-Control": "no-store"}
    )


@app.get("/api/v3/workbench/sources")
def workbench_sources():
    from logrca.workbench_d4 import RUN

    return FileResponse(RUN / "FINAL_RESULTS.md", media_type="text/plain; charset=utf-8")


@app.get("/api/v3/workbench/models")
def workbench_models():
    from logrca.prompt_d import config

    frozen = config()
    selected = ("method", "temperature", "threshold", "weights")
    return {
        task: {k: model[k] for k in selected if k in model}
        for task, model in frozen["pipeline"].items()
        if task in ("role", "fault", "root", "impact")
    }


@app.get("/api/v3/workbench/research/{artifact}")
def workbench_research(artifact: str):
    allowed = {
        "ablation": ROOT / "experiments/logrca-base-dense-20261209/STEP2_SUMMARY.md",
        "fusion": ROOT / "experiments/logrca-gated-20261209/STEP_GATED_SUMMARY.md",
        "e": ROOT / "experiments/logrca-prompt-e-20261209/E_SUMMARY.md",
        "g2": ROOT / "experiments/logrca-prompt-g2-20261210/G2_SUMMARY.md",
        "g2-plot": ROOT / "docs/thesis_src/img/g2_histogram.png",
        "coverage": ROOT / "experiments/logrca-prompt-g2-20261210/G3_ACCURACY_COVERAGE.png",
    }
    path = allowed.get(artifact)
    if path is None or not path.is_file():
        return JSONResponse({"detail": "Unknown research artifact"}, status_code=404)
    return FileResponse(
        path, media_type="text/plain; charset=utf-8" if path.suffix == ".md" else "image/png"
    )


@app.post("/api/v3/frozen-analysis")
async def frozen_analysis(request: Request):
    from logrca.prompt_d import analyze as analyze_frozen

    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > BODY_LIMIT:
            return JSONResponse({"detail": "Snapshot exceeds the size limit"}, status_code=413)
        raw.extend(chunk)
    try:
        wrapper = json.loads(raw)
        if wrapper.get("scope") == "new" and "telemetry" in wrapper:
            from logrca.workbench_telemetry import snapshot_from_telemetry

            wrapper["snapshot"] = await run_in_threadpool(
                snapshot_from_telemetry, wrapper["telemetry"]
            )

        if wrapper.get("scope") == "new":
            from logrca.workbench_d4 import folds

            case = wrapper["snapshot"].get("case")
            if any(case in fold["fit"] or case in fold["val"] for fold in folds()):
                raise ValueError("Development ID must use its outer-fold cross-validation replay")

        from logrca.prompt_g2 import classify_family, recommend_snapshot

        result = await run_in_threadpool(
            analyze_frozen, wrapper["snapshot"], wrapper.get("method", "p1")
        )
        result["recommendation"] = recommend_snapshot(result, wrapper["snapshot"])
        comparison = classify_family(result, wrapper["snapshot"])
        if comparison is not None:
            result["recommendation"]["fault_family"] = comparison
            result["recommendation"]["certainty"] = comparison["certainty"]
        if wrapper.get("narration") == "live":
            from logrca.local_llm import _generate
            from logrca.prompt_g import allowed_sentences, narrate

            grounded = {k: v for k, v in result["recommendation"].items() if k != "fault_family"}
            if result["stages"]["root"].get("abstain", True):
                result["recommendation_narration"] = dict(
                    text=" ".join(dict.fromkeys(allowed_sentences(grounded))),
                    mode="fixed",
                    status="t2_abstain",
                )
            else:
                result["recommendation_narration"] = await run_in_threadpool(
                    narrate, grounded, _generate
                )
        workbench_evidence.publish(
            result,
            wrapper.get("telemetry") if wrapper.get("scope") == "new" else None,
            wrapper["snapshot"],
        )
        return result
    except (ValueError, TypeError, KeyError) as error:
        return JSONResponse({"detail": str(error)}, status_code=422)


@app.middleware("http")
async def ensure_utf8_text_content_type(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path.lower()
    content_type = response.headers.get("content-type", "")
    # Windows MIME registries may classify ES modules as text/plain. Browsers
    # reject that type for module scripts, including our locally vendored Three.js.
    if path.startswith(("/vendor/", "/v3/")) and path.endswith(".js"):
        response.headers["content-type"] = "application/javascript; charset=utf-8"
        return response
    text_asset = path.endswith((".html", ".js", ".css", ".json", ".ndjson"))
    text_stream = content_type.startswith(("text/", "application/json", "application/x-ndjson"))
    if (text_asset or text_stream) and content_type and "charset=" not in content_type.lower():
        response.headers["content-type"] = f"{content_type}; charset=utf-8"
    return response


@app.get("/health")
def health():
    checkpoints = checkpoint_manifest()
    return {
        "status": "ok",
        "learned_v3_checkpoints": True,
        "checkpoints": checkpoints,
        "g3_action_status": "BLOCKED",
    }


@app.get("/version")
def version():
    checkpoints = checkpoint_manifest()
    return {
        "schema_version": VERSION,
        "preprocess_version": PREPROCESS,
        "body_limit_bytes": BODY_LIMIT,
        "checkpoints": checkpoints,
        "gnn0_improved_checkpoint": "NOT CONCLUDED",
    }


@app.get("/")
def index():
    return FileResponse(
        UI if UI.is_file() else V3_UI / "index.html", headers={"Cache-Control": "no-store"}
    )


@app.get("/llm")
def local_llm_index():
    if not (LLM_UI / "index.html").is_file():
        return JSONResponse({"error": "Local LLM interface is unavailable."}, status_code=404)
    return FileResponse(LLM_UI / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/llm/status")
def local_llm_status():
    from logrca.local_llm import local_model_status

    return local_model_status()


@app.post("/api/llm/analyze")
async def local_llm_analyze(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return JSONResponse({"error": "Send a JSON request body."}, status_code=415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > BODY_LIMIT:
            return JSONResponse({"error": "JSON exceeds the upload limit."}, status_code=413)
        data.extend(chunk)
    try:
        body = json.loads(data, parse_constant=nonfinite)
        if not isinstance(body, dict) or not isinstance(body.get("snapshot"), dict):
            return JSONResponse(
                {"error": "Request must contain a snapshot JSON object."}, status_code=422
            )
        enabled = body.get("enabled", False)
        if type(enabled) is not bool:
            return JSONResponse({"error": "enabled must be a boolean."}, status_code=422)
        from logrca.local_llm import analyze_request

        result = await run_in_threadpool(analyze_request, body["snapshot"], enabled)
    except json.JSONDecodeError as exc:
        return JSONResponse(
            {"error": f"Malformed JSON at line {exc.lineno}, column {exc.colno}."}, status_code=400
        )
    except (ValueError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        msg = str(exc) if type(exc) is ValueError else "Invalid JSON or input structure."
        return JSONResponse({"error": msg}, status_code=422)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


SAMPLES = {
    "fixture-complete": {"path": ROOT / "docs/e2e/examples/complete.json", "label": "REPLAY/DEMO"},
    "fixture-missing": {
        "path": ROOT / "docs/e2e/examples/missing.json",
        "label": "DEMO · degraded/abstain",
    },
    "sandbox-full": {
        "path": ROOT / "docs/e2e/examples/sandbox-compatible-full.json",
        "label": "REPLAY/DEMO · COHORT-26 sandbox",
    },
    "sandbox-missing-channels": {
        "path": ROOT / "docs/e2e/examples/sandbox-missing-probe-context.json",
        "label": "DEMO · degraded",
    },
    "sandbox-missing-telemetry": {
        "path": ROOT / "docs/e2e/examples/sandbox-missing-telemetry.json",
        "label": "DEMO · missing_telemetry",
    },
    "rcaeval-real-admission": {
        "path": ROOT / "docs/e2e/examples/rcaeval-real-admission.json",
        "label": "REAL · RCAEval manifest",
    },
}


@app.get("/api/samples")
def samples():
    available = {
        name: {
            "path": str(meta["path"].relative_to(ROOT)).replace("\\", "/"),
            "label": meta["label"],
        }
        for name, meta in SAMPLES.items()
        if meta["path"].is_file()
    }
    return {"samples": available}


ARTIFACTS = {
    "paper": ROOT / "docs/paper/LogRCA_paper.md",
    "final-results": ROOT / "docs/FINAL_RESULTS_2026-12-04.md",
    "verification": ROOT / "docs/paper/VERIFICATION.json",
}


@app.get("/api/artifacts/{name}")
def artifact(name: str):
    path = ARTIFACTS.get(name)
    if path is None or not path.is_file():
        return JSONResponse({"error": "Artifact not found."}, status_code=404)
    raw = path.read_bytes()
    return JSONResponse(
        {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "content": raw.decode("utf-8"),
        }
    )


@app.get("/api/samples/{name}")
def sample(name: str):
    meta = SAMPLES.get(name)
    if meta is None or not meta["path"].is_file():
        return JSONResponse(
            {"error": "REPLAY/DEMO sample unavailable in local catalog.", "sample": name},
            status_code=404,
        )
    return FileResponse(
        meta["path"], media_type="application/json", headers={"Cache-Control": "no-store"}
    )


def nonfinite(_):
    raise ValueError("input: non-finite JSON constant")


@app.post("/analyze")
async def post(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return JSONResponse({"error": "Send a JSON request body."}, status_code=415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > BODY_LIMIT:
            return JSONResponse({"error": "JSON exceeds the upload limit."}, status_code=413)
        data.extend(chunk)
    try:
        doc = json.loads(data, parse_constant=nonfinite)
        result = await run_in_threadpool(analyze, doc)
    except json.JSONDecodeError as exc:
        return JSONResponse(
            {"error": f"Malformed JSON at line {exc.lineno}, column {exc.colno}."}, status_code=400
        )
    except (ValueError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        msg = str(exc) if type(exc) is ValueError else "Invalid JSON or input structure."
        return JSONResponse({"error": msg}, status_code=422)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


if V3_UI.is_dir():
    app.mount("/v3", StaticFiles(directory=V3_UI, html=True), name="logrca-v3")
if VENDOR_UI.is_dir():
    app.mount("/vendor", StaticFiles(directory=VENDOR_UI), name="logrca-vendor")
if LLM_UI.is_dir():
    app.mount("/llm/assets", StaticFiles(directory=LLM_UI), name="logrca-local-llm-assets")
