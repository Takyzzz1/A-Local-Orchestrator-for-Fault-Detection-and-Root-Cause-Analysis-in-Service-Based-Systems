"""Record bounded sandbox and disk checks before starting new collectors."""
import csv
import json
import re
import shutil
import subprocess
from datetime import datetime

from build_split_v2 import ROOT, RUNS, DATA_FREEZE, TZ, sha


def probe(*args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=8)
        return {"command":list(args),"code":r.returncode,"output":(r.stdout+r.stderr).strip()}
    except (OSError,subprocess.TimeoutExpired) as error:
        return {"command":list(args),"code":None,"output":str(error)}


def historical_collection():
    lines=(ROOT/"results/gnn12-overnight-v8walk01/run.log").read_text(encoding="utf-8",errors="replace").splitlines()
    starts=[(i,datetime.fromisoformat(line[:19]),line) for i,line in enumerate(lines)
            if re.match(r"20\d\d-\d\d-\d\d \d\d:\d\d:\d\d ",line)]
    timings=[]
    for (_,start,line),(_,end,_) in zip(starts,starts[1:]):
        m=re.search(r"(collect_gnn12_\w+\.py).*?gnn12-overnight-v8walk01-(\d\d-[\w_]+)\s*$",line)
        if not m:
            continue
        manifest=ROOT/"results"/f"gnn12-overnight-v8walk01-{m[2]}"/"manifest.json"
        if not manifest.is_file():
            continue
        files=json.loads(manifest.read_bytes()).get("files",{})
        n=len(files)
        if n:
            timings.append({"collector":m[1],"bundle":manifest.parent.name,"files":n,
                            "minutes_until_next_logged_command":(end-start).total_seconds()/60,
                            "minutes_per_capture_file_upper_bound":(end-start).total_seconds()/60/n})
    return timings


def main():
    out=RUNS/"data-expansion-v2"
    if out.exists():
        raise FileExistsError(out)
    now=datetime.now(TZ)
    if now>=DATA_FREEZE:
        raise RuntimeError("Collection gate is scheduled in Stage A")
    disk=shutil.disk_usage(ROOT).free
    context=probe("kubectl","config","current-context")
    name=context["output"]
    ready=probe("kubectl","--context",name,"--request-timeout=5s","get","--raw=/readyz") if name.startswith(("kind-","minikube")) else {"code":None,"output":"No approved local sandbox context"}
    docker=probe("docker","version","--format","{{.Server.Version}}")
    if disk>=10_000_000_000 and ready["code"]==0:
        raise RuntimeError("Sandbox is ready. Run the approved collectors and write expansion evidence; the blocked-gate path does not apply.")
    out.mkdir()
    timings=historical_collection()
    reasons=[]
    if disk<10_000_000_000:
        reasons.append("Đĩa dưới 10 GB")
    if ready["code"]!=0:
        reasons.append("Kubernetes sandbox không truy cập được")
    with (out/"splits.csv").open("x",encoding="utf-8",newline="") as f:
        csv.writer(f).writerow(("key","source_bundle","family","split","source_sha256"))
    txt="# Cổng mở rộng dữ liệu v2\n\n[D] Development proxy. **DỪNG A2** theo cổng cứng.\n\n"
    txt+=f"- Đĩa trống: {disk/1e9:.2f} GB.\n- Lý do: {', '.join(reasons)}.\n- Kubernetes: `{ready['output']}`.\n- Docker: `{docker['output']}`.\n"
    txt+="- Sản lượng khả thi khi cổng đóng: 0 group, 0 dòng mới. Không có Test-fresh và không có dữ liệu mới để kiểm toán cấu trúc.\n\n"
    txt+="Log cũ chỉ cho ước lượng thời gian theo tệp capture đến lệnh tiếp theo. Không dùng tốc độ cũ để ngoại suy qua cổng sandbox đang đóng.\n\n"
    for r in timings:
        txt+=f"- {r['bundle']}: {r['files']} tệp, {r['minutes_per_capture_file_upper_bound']:.3f} phút/tệp tối đa theo timestamp log.\n"
    (out/"REPORT.md").write_text(txt,encoding="utf-8")
    manifest={"status":"BLOCKED_BY_HARD_GATE","created_at":now.isoformat(),"scope":"development proxy",
              "parent_split_sha256":sha(RUNS/"split-v2/split-manifest.json"),
              "free_bytes":disk,"kubectl":ready,"docker":docker,"reasons":reasons,
              "historical_collector_timings":timings,"new_rows":0,"new_groups":0,"new_bundles":0,
              "new_families":0,"test_fresh_present":False,"crossed_keys":[],"crossed_bundles":[],
              "files":{p.name:sha(p) for p in out.iterdir()}}
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(manifest["status"], disk,ready["output"])


if __name__=="__main__":
    main()
