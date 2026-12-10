"""Build EN/VI report exports and render every PDF page for inspection."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time
import urllib.request

import fitz

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "docs" / "paper" / "final-submission"
LOCAL_PANDOC = ROOT / "runs" / "rcaeval-v2" / ".tools" / "pypandoc" / "files" / "pandoc.exe"
PANDOC = os.environ.get("LOGRCA_PANDOC", str(LOCAL_PANDOC) if LOCAL_PANDOC.is_file() else "pandoc")

spec = importlib.util.spec_from_file_location("dkg3d_capture", ROOT / "scripts" / "dkg3d_acceptance_capture.py")
if spec is None or spec.loader is None:
    raise RuntimeError("Could not load the local Chrome DevTools Protocol helper")
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def print_pdf(html: Path, pdf: Path, lang: str) -> None:
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    profile = Path(tempfile.mkdtemp(prefix=f"logrca-{lang.lower()}-chrome-"))
    command = [
        str(capture.CHROME), "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
        "--enable-webgl", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        "--remote-allow-origins=*", f"--remote-debugging-port={port}",
        f"--user-data-dir={profile}", "--window-size=1920,1080", "--hide-scrollbars", "about:blank",
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    cdp = None
    try:
        endpoint = f"http://127.0.0.1:{port}"
        deadline = time.time() + 20
        while time.time() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Chrome exited with status {process.returncode}")
            try:
                urllib.request.urlopen(endpoint + "/json/version", timeout=.5).close()
                break
            except Exception:
                time.sleep(.1)
        else:
            raise TimeoutError("Chrome DevTools Protocol endpoint did not start")
        tabs = json.loads(urllib.request.urlopen(endpoint + "/json/list", timeout=5).read())
        page = next(tab for tab in tabs if tab.get("type") == "page")
        cdp = capture.CDP(page["webSocketDebuggerUrl"])
        cdp.command("Page.enable")
        cdp.command("Page.navigate", {"url": html.as_uri()})
        deadline = time.time() + 120
        while time.time() < deadline:
            time.sleep(.25)
            if cdp.evaluate("document.readyState") == "complete":
                cdp.evaluate("Promise.all([...document.images].map(img => img.decode().catch(() => null)))", await_promise=True)
                break
        else:
            raise TimeoutError(f"Report HTML did not finish loading: {html.name}")
        result = cdp.command("Page.printToPDF", {
            "printBackground": True, "preferCSSPageSize": True, "displayHeaderFooter": False,
        })
        pdf.write_bytes(base64.b64decode(result["data"]))
    finally:
        if cdp is not None:
            cdp.close()
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


for lang in ("EN", "VI"):
    name = f"LogRCA_Report_{lang}_Final"
    markdown = BASE / f"{name}.md"
    docx = BASE / f"{name}.docx"
    html = BASE / f"{name}.html"
    pdf = BASE / f"{name}.pdf"
    # LibreOffice's OMML importer drops the nested set delimiters in this vector.
    # The verified MathML rendition is used only in DOCX.
    word_source, count = re.subn(
        r"(?ms)^\$\$\nb_\{v,t\}=.*?^\$\$$",
        "![](fig/b2-structural-columns-formula.png){width=4.14in}",
        markdown.read_text(encoding="utf-8"),
    )
    if count != 1:
        raise RuntimeError(f"Expected one B2 vector expression in {markdown.name}")
    with tempfile.TemporaryDirectory(prefix="logrca-final-word-") as temp:
        word_markdown = Path(temp) / markdown.name
        word_markdown.write_text(word_source, encoding="utf-8")
        subprocess.run([
            PANDOC, str(word_markdown), "-f", "markdown+raw_attribute+implicit_figures",
            "--fail-if-warnings", "--toc", "--toc-depth=2", "--resource-path", str(BASE), "-o", str(docx),
        ], check=True, cwd=BASE)
    subprocess.run([
        PANDOC, str(markdown), "-f", "markdown+raw_attribute+implicit_figures", "-s",
        "--fail-if-warnings", "--mathml", "--toc", "--toc-depth=2", "-c", "research-print.css", "-o", str(html),
    ], check=True, cwd=BASE)
    print_pdf(html, pdf, lang)
    with fitz.open(pdf) as document:
        for index, page in enumerate(document, start=1):
            page_text = page.get_text()
            if not page_text.strip():
                raise RuntimeError(f"Empty page in {pdf.name}: {index}")
            if any(marker in page_text for marker in ("$$", r"\frac", r"\begin{")):
                raise RuntimeError(f"Unrendered TeX in {pdf.name}: {index}")
            page.get_pixmap(matrix=fitz.Matrix(.55, .55), alpha=False).save(
                BASE / f".render-{lang}-{index:02}.png"
            )
        print(name, "pages", len(document), "docx_bytes", docx.stat().st_size,
              "pdf_bytes", pdf.stat().st_size)
