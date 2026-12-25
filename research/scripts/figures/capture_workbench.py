"""Capture current Workbench screenshots and prepare the two approved inputs.

Install once with: python -m pip install playwright pillow
Use an installed Chrome/Chromium executable through --browser.
Screenshots are live captures from the local application; no synthetic UI is drawn.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
RE2_CASE = "re2ob_checkoutservice_cpu_1"
DEMO = ROOT / "demo/checkout-incident-full/checkout-incident-full.json"


def ensure_inputs() -> tuple[Path, Path]:
    out = ROOT / "demo/screenshots_input"
    out.mkdir(parents=True, exist_ok=True)
    demo_copy = out / "checkout-incident-full.json"
    shutil.copy2(DEMO, demo_copy)
    case_dir = ROOT / "runs/rcaeval-v2/parquet-RE2-OB/dataset=RE2/system=OB" / f"case_id={RE2_CASE}"
    metrics_path, spans_path = case_dir / "metrics.parquet", case_dir / "traces.parquet"
    if not metrics_path.exists() or not spans_path.exists():
        raise FileNotFoundError(f"RE2-OB source Parquet missing under {case_dir}")
    import pandas as pd

    # Read only telemetry and remove dataset labels from all serialized events.
    # No root/fault columns are selected or copied.
    metrics = pd.read_parquet(metrics_path)
    inject = 1705354566.0  # metadata inject_time_unix_s for this case
    metric_events = []
    service_aliases = {
        "adservice": "adservice", "cartservice": "cartservice", "checkoutservice": "checkoutservice",
        "currencyservice": "currencyservice", "emailservice": "emailservice", "frontend": "frontend",
        "paymentservice": "paymentservice", "productcatalogservice": "productcatalogservice",
        "recommendationservice": "recommendationservice", "redis": "redis", "shippingservice": "shippingservice",
    }
    # Keep one representative series for each service/channel and 15-second samples
    # in the allowed [-180s, +60s] relative interval.
    for col in metrics.columns:
        if col == "time":
            continue
        service = next((alias for prefix, alias in service_aliases.items() if col.startswith(prefix + "_")), None)
        if not service:
            continue
        low = col.lower()
        channel = next((c for c, terms in {
            "cpu": ("cpu-usage", "cpu-system"), "memory": ("memory-working-set", "memory-usage", "memory-rss"),
            "disk": ("disk-read", "disk-write", "disk-io"), "network": ("network-receive", "network-transmit"),
            "duration": ("latency", "duration"), "rate": ("request", "throughput", "rate"),
            "error": ("error", "failure"),
        }.items() if any(term in low for term in terms)), None)
        if not channel:
            continue
        rows = metrics.loc[(metrics["time"] >= inject - 180) & (metrics["time"] < inject + 60), ["time", col]]
        # One series per service/channel is enough for a compact input-validation view.
        if any(x["service"] == service and x["metric"].startswith(channel + ".") for x in metric_events):
            continue
        for _, row in rows.iloc[::3].iterrows():
            value = row[col]
            if pd.isna(value):
                continue
            metric_events.append({
                "timestamp": datetime.fromtimestamp(float(row["time"]), timezone.utc).isoformat(),
                "service": service, "metric": f"{channel}.{col}", "value": float(value),
                "level": "INFO", "message": f"{channel} telemetry sample",
            })
    spans = pd.read_parquet(spans_path, columns=["traceID", "spanID", "parentSpanID", "serviceName", "operationName", "startTime", "duration", "statusCode"])
    # Keep spans entirely before injection, with no annotation or label columns.
    cutoff_us = int(inject * 1_000_000)
    spans = spans.loc[(spans["startTime"] > 0) & (spans["startTime"] + spans["duration"] <= cutoff_us)].head(500)
    span_events = []
    for row in spans.itertuples(index=False):
        span_events.append({
            "timestamp": datetime.fromtimestamp(row.startTime / 1_000_000, timezone.utc).isoformat(),
            "serviceName": str(row.serviceName or "unknown"), "traceId": str(row.traceID or ""),
            "spanId": str(row.spanID or ""), "parentSpanId": str(row.parentSpanID or ""),
            "startTime": row.startTime, "durationNano": int(row.duration) * 1000,
            "operationName": str(row.operationName or ""), "status": {"code": str(row.statusCode or "")},
            "message": "RCAEval RE2 span (pre-injection cutoff)",
        })
    doc = {
        "case": RE2_CASE,
        "source": "RCAEval RE2 · Online Boutique",
        "observation_start": inject,
        "cutoff_policy": "Graph spans end before inject_time; metrics limited to [-180s,+60s).",
        "raw_logs_available": False,
        "note": "No raw logs.csv exists in the checked local Parquet case directory; logts is derived time-series data, not raw log lines.",
        "events": metric_events + span_events,
    }
    re2_copy = out / f"rcaeval-RE2-OB__{RE2_CASE}.json"
    re2_copy.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return re2_copy, demo_copy


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8816/v3/")
    parser.add_argument("--browser", default=r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/app/screenshots")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--input-only", action="store_true", help="Capture the RE2 upload and parse states only")
    parser.add_argument("--demo-only", action="store_true", help="Capture ingest and synthetic demo UI, skip frozen replay inference")
    args = parser.parse_args()
    re2_input, demo_input = ensure_inputs()
    print(f"Prepared: {re2_input}\nPrepared: {demo_input}")
    if args.prepare_only:
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "capture_errors.log"
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path=args.browser)
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=2)
        recent_requests: list[str] = []
        page.on("request", lambda req: recent_requests.append(req.url))
        page.on("console", lambda msg: errors.append(
            f"console {msg.type}: {msg.text}; source={msg.location}; recent_requests={recent_requests[-12:]}"
        ) if msg.type == "error" else None)
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        page.on("requestfailed", lambda req: errors.append(f"requestfailed {req.url}: {req.failure}"))
        page.on("response", lambda resp: errors.append(f"response {resp.status} {resp.url}") if resp.status >= 400 else None)
        page.goto(args.url, wait_until="networkidle", timeout=60000)
        page.locator("#runtimeState").wait_for(state="visible")
        page.screenshot(path=str(args.output / "overview__demo.png"), animations="disabled")

        # Upload and validate the real RE2 input using the existing ingest route.
        page.locator("#fileInput").set_input_files(str(re2_input))
        page.locator("#formatStatus").wait_for(state="visible")
        page.screenshot(path=str(args.output / f"input-validation__{RE2_CASE}.png"), animations="disabled")
        page.locator(".input-panel").screenshot(path=str(args.output / f"input-panel__{RE2_CASE}.png"), animations="disabled")
        page.locator("#ingestButton").click()
        page.locator("#incidentSummary").wait_for(state="visible")
        page.wait_for_timeout(800)
        page.locator("#incidentSummary").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / f"input-parsed__{RE2_CASE}.png"), animations="disabled")
        page.locator(".input-panel").screenshot(path=str(args.output / f"input-parsed-panel__{RE2_CASE}.png"), animations="disabled")
        if args.input_only:
            browser.close()
            log_path.write_text("\n".join(errors) + ("\n" if errors else "No browser console/page/request errors recorded.\n"), encoding="utf-8")
            print(f"Browser errors: {len(errors)}; log: {log_path}")
            return 1 if errors else 0

        # Run the approved synthetic full demo through the same visible Workbench.
        page.locator("#resetButton").click()
        page.locator("#fileInput").set_input_files(str(demo_input))
        page.locator("#ingestButton").click()
        page.locator("#analysisStatus").wait_for(state="visible")
        page.wait_for_timeout(1200)
        page.locator("#analyzeButton").click()
        page.wait_for_function("!document.querySelector('#analyzeButton').disabled", timeout=60000)
        page.wait_for_load_state("networkidle", timeout=30000)
        page.locator("#d4Details").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "t1-t2__demo.png"), animations="disabled")
        page.locator("#graphPanel").scroll_into_view_if_needed() if page.locator("#graphPanel").count() else page.locator(".graph-panel").scroll_into_view_if_needed()
        page.locator('[data-graph-view="2d"]').click()
        page.wait_for_timeout(500)
        page.screenshot(path=str(args.output / "dkg-2d__demo.png"), animations="disabled")
        page.locator('[data-graph-view="3d"]').click()
        page.wait_for_timeout(800)
        page.screenshot(path=str(args.output / "dkg-3d__demo.png"), animations="disabled")
        page.locator("#pathToggle").click()
        page.wait_for_timeout(300)
        page.screenshot(path=str(args.output / "tp-paths__demo.png"), animations="disabled")
        page.locator("#toolMessages").scroll_into_view_if_needed()
        page.locator("#chatInput").fill("Why this root?")
        page.locator("#sendChat").click()
        page.locator("#chatAnswer").wait_for(state="visible", timeout=15000)
        page.wait_for_timeout(300)
        page.screenshot(path=str(args.output / "t4-t3-explanation__demo.png"), animations="disabled")
        page.locator("#systemTracePanel").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "trace-span-log__demo.png"), animations="disabled")
        for label, filename in (("Spans", "spans__demo.png"), ("Logs", "logs__demo.png")):
            tab = page.locator("#systemTracePanel button").filter(has_text=label).first
            if tab.count():
                tab.click()
                page.wait_for_timeout(250)
                page.screenshot(path=str(args.output / filename), animations="disabled")

        if args.demo_only:
            browser.close()
            log_path.write_text("\n".join(errors) + ("\n" if errors else "No browser console/page/request errors recorded.\n"), encoding="utf-8")
            print(f"Browser errors: {len(errors)}; log: {log_path}")
            return 1 if errors else 0

        # A genuine degraded state: the real RE2 input is parsed by the
        # existing intake path and its own missing/insufficient-evidence state is captured.
        page.locator("#resetButton").click()
        page.locator("#fileInput").set_input_files(str(re2_input))
        page.locator("#ingestButton").click()
        page.wait_for_timeout(800)
        if page.locator("#analyzeButton").is_enabled():
            page.locator("#analyzeButton").click()
            page.wait_for_function("!document.querySelector('#analyzeButton').disabled", timeout=30000)
        page.locator("#warningList").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / f"abstain-degraded__{RE2_CASE}.png"), animations="disabled")

        # The frozen-analysis page exposes per-candidate confidence and P1 source
        # contributions. Use its published OB development replay fixture; it contains
        # no ground-truth fields in the prediction payload. One local exploratory T3
        # narration is requested for the requested UI capture (not scored).
        page.goto(args.url.rsplit("/v3/", 1)[0] + "/v3/frozen.html", wait_until="networkidle", timeout=60000)
        page.locator("#fixture").wait_for(state="visible")
        page.locator("#fixture").select_option("223aedca59a40f525a41e85f")
        page.locator("#narration").select_option("live")
        page.locator("#analyze").click()
        page.wait_for_function("!document.querySelector('#analyze').disabled", timeout=180000)
        page.wait_for_load_state("networkidle", timeout=30000)
        page.locator("#root").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "t1-t2-confidence__223aedca59a40f525a41e85f.png"), animations="disabled")
        page.locator("#sources").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "p1-source-points__223aedca59a40f525a41e85f.png"), animations="disabled")
        page.locator("#impact").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "tp-paths__223aedca59a40f525a41e85f.png"), animations="disabled")
        page.locator("#recommendation").scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "t4-t3__223aedca59a40f525a41e85f.png"), animations="disabled")

        # Capture a real frozen abstention replay from the recorded development fixture.
        page.locator("#fixture").select_option("g2-abstain")
        page.locator("#narration").select_option("off")
        page.locator("#analyze").click()
        page.wait_for_function("!document.querySelector('#analyze').disabled", timeout=30000)
        page.screenshot(path=str(args.output / "abstain__development-replay.png"), full_page=True, animations="disabled")
        browser.close()
    log_path.write_text("\n".join(errors) + ("\n" if errors else "No browser console/page/request errors recorded.\n"), encoding="utf-8")
    print(f"Browser errors: {len(errors)}; log: {log_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
