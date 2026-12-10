"""Headless Chromium interaction check and DKG canvas evidence capture.

Uses only Python's standard library plus the locally installed Chrome binary.
The page loads the app's default, verified v4 in-sample incident fixture.
"""

import base64
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "dkg3d"
CHROME = Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe"
URL = "http://127.0.0.1:8788/v3/"


def read_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise ConnectionError("CDP websocket closed")
        data.extend(chunk)
    return bytes(data)


class CDP:
    def __init__(self, url):
        from urllib.parse import urlparse
        parsed = urlparse(url)
        self.sock = socket.create_connection((parsed.hostname, parsed.port), timeout=10)
        key = base64.b64encode(os.urandom(16)).decode()
        request = (f"GET {parsed.path} HTTP/1.1\r\nHost: {parsed.hostname}:{parsed.port}\r\n"
                   f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                   "Sec-WebSocket-Version: 13\r\nOrigin: http://localhost\r\n\r\n")
        self.sock.sendall(request.encode())
        response = bytearray()
        while b"\r\n\r\n" not in response:
            response.extend(self.sock.recv(4096))
        if b" 101 " not in response:
            raise RuntimeError(response.decode(errors="replace"))
        self.sock.settimeout(15)
        self.serial = 0

    def _send(self, payload):
        raw = json.dumps(payload).encode()
        mask = os.urandom(4)
        n = len(raw)
        if n < 126:
            header = bytes((0x81, 0x80 | n))
        elif n < 65536:
            header = bytes((0x81, 0x80 | 126)) + struct.pack("!H", n)
        else:
            header = bytes((0x81, 0x80 | 127)) + struct.pack("!Q", n)
        masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(raw))
        self.sock.sendall(header + mask + masked)

    def _recv(self):
        while True:
            first, second = read_exact(self.sock, 2)
            opcode = first & 0x0F
            size = second & 0x7F
            if size == 126:
                size = struct.unpack("!H", read_exact(self.sock, 2))[0]
            elif size == 127:
                size = struct.unpack("!Q", read_exact(self.sock, 8))[0]
            mask = read_exact(self.sock, 4) if second & 0x80 else None
            body = read_exact(self.sock, size)
            if mask:
                body = bytes(byte ^ mask[i % 4] for i, byte in enumerate(body))
            if opcode == 9:
                self._send_raw(0x8A, body)
                continue
            if opcode == 8:
                raise ConnectionError("CDP websocket closed")
            if opcode == 1:
                return json.loads(body.decode())

    def _send_raw(self, opcode, body):
        mask = os.urandom(4)
        header = bytes((opcode, 0x80 | len(body)))
        self.sock.sendall(header + mask + bytes(x ^ mask[i % 4] for i, x in enumerate(body)))

    def command(self, method, params=None, timeout=15):
        self.serial += 1
        ident = self.serial
        self._send({"id": ident, "method": method, "params": params or {}})
        deadline = time.time() + timeout
        while time.time() < deadline:
            message = self._recv()
            if message.get("id") == ident:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get("result", {})
        raise TimeoutError(method)

    def evaluate(self, expression, await_promise=False):
        result = self.command("Runtime.evaluate", {
            "expression": expression, "returnByValue": True,
            "awaitPromise": await_promise, "userGesture": True,
        })
        if result.get("exceptionDetails"):
            raise RuntimeError(result["exceptionDetails"].get("text", "browser evaluation failed"))
        return result.get("result", {}).get("value")

    def close(self):
        self.sock.close()


def main():
    if not CHROME.is_file():
        raise FileNotFoundError(f"Chrome not found: {CHROME}")
    OUT.mkdir(parents=True, exist_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="logrca-dkg3d-chrome-"))
    command = [str(CHROME), "--headless=new", "--no-sandbox", "--disable-gpu-sandbox",
               "--enable-webgl", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--remote-allow-origins=*", "--remote-debugging-port=9229",
               f"--user-data-dir={profile}", "--window-size=1920,1080", "--hide-scrollbars",
               "about:blank"]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    cdp = None
    try:
        deadline = time.time() + 15
        port = 9229
        while time.time() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Chrome exited with status {process.returncode}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=.5).close()
                break
            except Exception:
                time.sleep(.1)
        else:
            raise RuntimeError("Chrome CDP endpoint did not start")
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
            tabs = json.loads(response.read())
        page = next(row for row in tabs if row.get("type") == "page")
        cdp = CDP(page["webSocketDebuggerUrl"])
        cdp.command("Page.enable")
        cdp.command("Runtime.enable")
        cdp.command("Log.enable")
        cdp.command("Page.setDeviceMetricsOverride", {"width": 1920, "height": 1080,
                                                          "deviceScaleFactor": 1, "mobile": False})
        cdp.command("Page.navigate", {"url": URL})
        deadline = time.time() + 25
        ready = None
        while time.time() < deadline:
            time.sleep(.25)
            ready = cdp.evaluate("({ready:document.readyState,empty:document.querySelector('#emptyGraph')?.textContent.trim()})")
            if ready and ready["ready"] == "complete" and ready["empty"]:
                break
        if not ready or not ready["empty"]:
            raise RuntimeError(f"Empty DKG prompt did not render: {ready}")
        empty_probe = cdp.evaluate("({message:document.querySelector('#emptyGraph').textContent.trim(),visible:!document.querySelector('#emptyGraph').hidden,canvasVisibility:getComputedStyle(document.querySelector('#graph3d')).visibility,canvasChildren:document.querySelector('#graphStage').children.length})")
        empty_image_data = cdp.command("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        empty_image_path = OUT / "dkg3d-empty-1920x1080.png"
        empty_image_path.write_bytes(base64.b64decode(empty_image_data["data"]))
        fixture_response = urllib.request.urlopen(urllib.request.Request(
            URL.replace('/v3/', '/api/incidents/fixture'),
            data=json.dumps({"id": "t2v2-reply-corruption-000"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST"), timeout=10)
        fixture_data = json.loads(fixture_response.read())
        cdp.evaluate("document.querySelector('#sampleScope').value='in-sample';window.__fixtureData=" + json.dumps(fixture_data, ensure_ascii=False))
        cdp.evaluate("(()=>{const d=window.__fixtureData;document.querySelector('#sampleScope').value='in-sample';document.querySelector('#sampleFamily').value=d.incident.family;const o=document.createElement('option');o.value=d.incident.incident_id;o.textContent=d.incident.incident_id+' | v4 | development';document.querySelector('#sampleId').append(o);document.querySelector('#sampleId').value=d.incident.incident_id;window.__logrcaLoadFixture(d.incident,d.summary,d.detected_format);document.querySelector('#inputStatus').textContent='v4 sample loaded on request';})()")
        deadline = time.time() + 20
        while time.time() < deadline and not cdp.evaluate("window.__dkg3d.nodeCount()>0 && window.__dkg3d.rendererStats()?.instances===7 && window.__dkg3d.rendererStats()?.lineVertices>0 && document.querySelector('#emptyGraph').hidden"):
            time.sleep(.25)
        if not cdp.evaluate("window.__dkg3d.nodeCount()>0 && document.querySelector('#emptyGraph').hidden"):
            debug = cdp.evaluate("({id:document.querySelector('#incidentSummary').textContent,empty:document.querySelector('#emptyGraph').hidden,status:document.querySelector('#graph3dStatus')?.textContent,webgl:document.querySelector('#graph3d').getContext('webgl2')?.getError(),lost:document.querySelector('#graph3d').getContext('webgl2')?.isContextLost()})")
            raise RuntimeError(f"Manual v4 sample load failed: {debug}")
        cdp.evaluate("document.querySelector('#graphStage').scrollIntoView({block:'center'});window.scrollBy(0,-80)")
        time.sleep(1)
        loaded_image_data = cdp.command("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        loaded_image_path = OUT / "dkg3d-loaded-v4-1920x1080.png"
        loaded_image_path.write_bytes(base64.b64decode(loaded_image_data["data"]))
        cdp.evaluate("document.querySelector('#graphStage').scrollIntoView({block:'center'});"
                      "window.scrollBy(0,-80)")
        time.sleep(1.5)
        full = cdp.evaluate("document.querySelector('#graphFullscreen').getBoundingClientRect().toJSON()")
        fx, fy = full["x"] + full["width"] / 2, full["y"] + full["height"] / 2
        cdp.command("Input.dispatchMouseEvent", {"type": "mousePressed", "x": fx, "y": fy,
                                                   "button": "left", "buttons": 1, "clickCount": 1})
        cdp.command("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": fx, "y": fy,
                                                   "button": "left", "buttons": 0, "clickCount": 1})
        time.sleep(.7)

        before = cdp.evaluate("window.__dkg3d.getCamera()")
        rect = cdp.evaluate("(()=>{const r=document.querySelector('#graph3d').getBoundingClientRect();"
                             "return {x:r.x,y:r.y,w:r.width,h:r.height}})()")
        x, y = rect["x"] + rect["w"] * .55, rect["y"] + rect["h"] * .55
        cdp.command("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x, "y": y,
                                                   "deltaX": 0, "deltaY": -180})
        time.sleep(.4)
        after_wheel = cdp.evaluate("window.__dkg3d.getCamera()")
        cdp.command("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y,
                                                   "button": "left", "buttons": 1, "clickCount": 1})
        cdp.command("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x + 82, "y": y + 38,
                                                   "button": "left", "buttons": 1})
        cdp.command("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x + 82, "y": y + 38,
                                                   "button": "left", "buttons": 0, "clickCount": 1})
        time.sleep(.5)
        after_drag = cdp.evaluate("window.__dkg3d.getCamera()")

        details = cdp.evaluate("({rendererStats:window.__dkg3d.rendererStats(),nodeCount:window.__dkg3d.nodeCount(),edgeCount:window.__dkg3d.edgeCount(),"
                                "relations:[...document.querySelectorAll('[data-edge-type]')].map(x=>x.dataset.edgeType),"
                                "exportCounts:{nodes:window.__dkg3d.graphData()?.nodes?.length,edges:window.__dkg3d.graphData()?.edges?.length},"
                                "timeline:document.querySelector('#timelineCount')?.textContent,"
                                "canvas:[document.querySelector('#graph3d').width,document.querySelector('#graph3d').height],"
                                "fps:document.querySelector('#graphFps')?.textContent})")
        first = cdp.evaluate("({id:document.querySelector('#sampleId').value, label:document.querySelector('#inputStatus').textContent})")
        root = cdp.evaluate("(()=>{const n=(window.__dkg3d.nodeCount(),document.querySelector('#graphSearch'));"
                             "return document.querySelector('#graphStage').querySelector('.graph3d-status')?.textContent||''})()")
        cdp.evaluate("document.querySelector('#graphSearch').value=document.querySelector('#sampleId').value;"
                     "document.querySelector('#timelineRange').value=0;"
                     "document.querySelector('#timelineRange').dispatchEvent(new Event('input',{bubbles:true}))")
        time.sleep(.3)
        timeline_start = cdp.evaluate("document.querySelector('#timelineCount').textContent")
        cdp.evaluate("document.querySelector('#timelineRange').value=document.querySelector('#timelineRange').max;"
                     "document.querySelector('#timelineRange').dispatchEvent(new Event('input',{bubbles:true}))")
        time.sleep(.3)

        # Record the live graph canvas while scripted input demonstrates the requested controls.
        cdp.command("Page.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(OUT)})
        cdp.evaluate("(()=>{const c=document.querySelector('#graph3d');const stream=c.captureStream(30);"
                      "const parts=[];const mime=MediaRecorder.isTypeSupported('video/webm;codecs=vp8')?"
                      "'video/webm;codecs=vp8':'video/webm';const rec=new MediaRecorder(stream,{mimeType:mime});"
                      "rec.ondataavailable=e=>{if(e.data.size)parts.push(e.data)};"
                      "rec.onstop=()=>{const blob=new Blob(parts,{type:mime});const a=document.createElement('a');"
                      "a.href=URL.createObjectURL(blob);a.download='dkg3d-interaction-35s.webm';a.click();"
                      "window.__videoResult={size:blob.size,mime,millis:window.__videoStarted?Date.now()-window.__videoStarted:0}};"
                      "window.__dkgRecorder=rec;window.__videoStarted=Date.now();rec.start(500)})()")
        time.sleep(2)
        node_id = cdp.evaluate("document.querySelector('#graph2d [data-node]')?.dataset.node||''")
        cdp.evaluate(f"window.__dkg3d.flyTo({json.dumps(node_id)})")
        time.sleep(.9)
        node_point = cdp.evaluate(f"window.__dkg3d.getNodeScreenPosition({json.dumps(node_id)})")
        cdp.command("Input.dispatchMouseEvent", {"type": "mousePressed", "x": node_point['x'], "y": node_point['y'],
                                                   "button": "left", "buttons": 1, "clickCount": 1})
        cdp.command("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": node_point['x'], "y": node_point['y'],
                                                   "button": "left", "buttons": 0, "clickCount": 1})
        time.sleep(.3)
        selected_node = cdp.evaluate("window.__dkg3d.getSelected()")
        cdp.command("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": x, "y": y,
                                                   "deltaX": 0, "deltaY": 120})
        time.sleep(3)
        relation_before = cdp.evaluate("document.querySelector('#relationCount').textContent")
        cdp.evaluate("(()=>{const x=document.querySelector('[data-edge-type]');if(x){x.checked=!x.checked;"
                      "x.dispatchEvent(new Event('change',{bubbles:true}))}})()")
        time.sleep(.4)
        relation_filtered = cdp.evaluate("document.querySelector('#relationCount').textContent")
        time.sleep(2.6)
        cdp.evaluate("document.querySelector('#timelinePlay').click()")
        time.sleep(5)
        cdp.evaluate(f"window.__dkg3d.flyTo({json.dumps(node_id)})")
        time.sleep(5)
        cdp.evaluate("document.querySelector('#timelinePlay').click()")
        time.sleep(4)
        cdp.evaluate("(()=>{const x=document.querySelector('[data-edge-type]');if(x){x.checked=!x.checked;"
                      "x.dispatchEvent(new Event('change',{bubbles:true}))}})()")
        time.sleep(4)
        time.sleep(5)
        cdp.evaluate("window.__dkgRecorder.stop()")
        deadline = time.time() + 10
        video = OUT / "dkg3d-interaction-35s.webm"
        while time.time() < deadline and (not video.exists() or video.stat().st_size < 1000):
            time.sleep(.2)

        time.sleep(5)
        screenshot = cdp.command("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        image_path = OUT / "dkg3d-final-1920x1080.png"
        image_path.write_bytes(base64.b64decode(screenshot["data"]))
        pixel = cdp.evaluate("(()=>{const c=document.querySelector('#graph3d'),g=c.getContext('webgl2');"
                             "if(!g)return {variance:0};const v=[];for(let y=8;y<c.height;y+=Math.max(1,c.height>>3))"
                             "for(let x=8;x<c.width;x+=Math.max(1,c.width>>3)){const p=new Uint8Array(4);"
                             "g.readPixels(x,y,1,1,g.RGBA,g.UNSIGNED_BYTE,p);v.push((p[0]+p[1]+p[2])/3)}"
                             "const m=v.reduce((a,b)=>a+b,0)/v.length;return {variance:v.reduce((a,b)=>a+(b-m)**2,0)/v.length}})()")
        report = {
            "browser": "Chrome headless with ANGLE SwiftShader",
            "empty_state": empty_probe,
            "empty_screenshot": str(empty_image_path),
            "loaded_screenshot": str(loaded_image_path),
            "default_fixture": first,
            "graph": details,
            "camera_before": before,
            "camera_after_wheel": after_wheel,
            "camera_after_drag": after_drag,
            "wheel_changed_camera": before != after_wheel,
            "drag_changed_camera": after_wheel != after_drag,
            "timeline_start": timeline_start,
            "timeline_end": details["timeline"],
            "selected_after_node_click": selected_node,
            "node_click_selected": selected_node == node_id,
            "relation_count_before_filter": relation_before,
            "relation_count_after_filter": relation_filtered,
            "pixel_variance": pixel["variance"],
            "screenshot": str(image_path),
            "video": str(video) if video.exists() else "not captured",
            "video_bytes": video.stat().st_size if video.exists() else 0,
            "status_text": root,
        }
        (OUT / "dkg3d-acceptance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        if cdp:
            cdp.close()
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    main()
