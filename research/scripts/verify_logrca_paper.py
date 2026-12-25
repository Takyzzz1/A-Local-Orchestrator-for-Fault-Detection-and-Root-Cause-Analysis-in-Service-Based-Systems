"""Verify the manuscript's explicit JSON ledger, cited prose and frozen inputs."""
import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

import fitz

from build_logrca_paper import P, R, ROOT, get

NUM=re.compile(r"(?<![\w./])[−-]?\d+(?:[.,]\d+)?%?")
DEC=re.compile(r"(?<![\w./])[−-]?\d+(?:[.,]\d+)%?")


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(token):
    percent=token.endswith("%")
    token=token.rstrip("%").replace("−","-").replace(",",".")
    n=Decimal(token)
    return n/100 if percent else n


def main():
    index=rows(P/"tables/sources_sha256.csv")
    counts={"ledger_cells":0,"published_ci":0,"prose_decimals":0}
    sources={}
    errors=[]
    for row in index:
        p=(ROOT/row["Đường dẫn"]).resolve()
        if sha(p)!=row["SHA-256"]:
            errors.append(f"Source hash changed {p}")
        sources[row["Mã"]]=p
    for row in rows(P/"tables/number_ledger.csv"):
        p=ROOT/row["Artifact"]
        data=json.loads(p.read_bytes())
        x=get(data,json.loads(row["Khóa JSON"]))
        display=str(x) if isinstance(x,int) else f"{x:.3f}"
        ci=json.loads(row["Khóa CI"])
        if ci:
            lo,hi=get(data,ci)
            display+=f" [{lo:.3f}, {hi:.3f}]"
            if not lo<=x<=hi:
                errors.append(f"CI excludes point in {p} {ci}")
        if display!=row["Hiển thị"]:
            errors.append(f"Ledger mismatch {p} {row['Khóa JSON']}")
        counts["ledger_cells"]+=1
    paper=(P/"LogRCA_paper.md").read_text(encoding="utf-8")
    for m in re.finditer(r"([−-]?\d+[.,]\d+)%?\s*\[([−-]?\d+[.,]\d+)(?:\s*,\s*|[–—])([−-]?\d+[.,]\d+)\]",paper):
        x,lo,hi=map(normalized,m.groups())
        if not lo<=x<=hi:
            errors.append(f"Printed point outside CI {m.group()}")
        counts["published_ci"]+=1
    # Compare prose decimals against the sealed source corpus, allowing only
    # rounding at the displayed precision. Structure labels are excluded.
    tokens={}
    for ident,p in sources.items():
        if p.suffix==".npz":
            continue
        numbers=[]
        for m in NUM.finditer(p.read_text(encoding="utf-8-sig")):
            try: numbers.append(normalized(m.group()))
            except ArithmeticError: pass
        tokens[ident]=set(numbers)
    narrative=[]
    content=paper.split("## Phụ lục D.",1)[0]
    for block in re.split(r"\n\s*\n",content):
        if block.startswith(("|","#","- ")) or "https://" in block or block.startswith("!["):
            continue
        refs=re.findall(r"\[(S\d+)\]",block)
        if not refs:
            continue
        pool=set().union(*(tokens.get(ref,set()) for ref in refs))
        if "S01" in refs:
            pool.update(tokens.get("S01",set()))
        for match in DEC.finditer(block):
            token=match.group()
            if token in ("1.508","1.018","2.065","1.860","1.023"):
                target=Decimal(token.replace(".",""))
                step=Decimal(0)
            elif token in ("1.508,","1.018,"):
                continue
            else:
                target=normalized(token)
                precision=len(re.split(r"[.,]",token.rstrip("%"))[-1])
                step=Decimal("0.5")*(Decimal(10)**(-precision-(2 if token.endswith("%") else 0)))
            if not any(abs(x-target)<=step for x in pool):
                # Percent bounds may be written without repeating a percent sign.
                if not any(abs(x-target/100)<=step/100 for x in pool):
                    errors.append(f"Unmatched prose number {token} in {refs}")
                    continue
            narrative.append([token," ".join(refs)])
    counts["prose_decimals"]=len(narrative)
    for forbidden in (r"GNN2 vượt baseline",r"end-to-end 88%",r"GNN1 phát hiện lỗi bằng telemetry thuần",r"0[,\.]90\s*[–-]\s*0[,\.]97"):
        if re.search(forbidden,paper,re.I):
            errors.append("Forbidden claim: "+forbidden)
    abstracts={}
    for label in ("Tóm tắt","Abstract"):
        text=paper.split("## "+label+"\n",1)[1].strip().split("\n\n",1)[0]
        n=len(re.sub(r"\[S\d+\]|\[D\]","",text).split())
        abstracts[label]=n
        if not 150<=n<=200:
            errors.append(f"{label} has {n} words")
    with fitz.open(P/"LogRCA_paper.pdf") as doc:
        main_pages=next(i-1 for i,p in enumerate(doc,1) if "Phụ lục A. Tái lập" in p.get_text())
        pages=len(doc)
    if not 12<=main_pages<=18:
        errors.append(f"Main page count {main_pages}")
    before=json.loads((R/"dec04-freeze-lineage-v1/before.json").read_bytes())
    for p,h in before.items():
        if sha(ROOT/p)!=h:
            errors.append(f"Protected lineage mismatch: {p}")
    with (P/"tables"/"prose_number_ledger.csv").open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.writer(file);w.writerow(["token","cited_artifacts"]);w.writerows(narrative)
    result={**counts,"mismatches":errors,"abstract_words":abstracts,"main_pdf_pages":main_pages,
            "total_pdf_pages":pages,"protected_sha256":len(before),"cited_artifacts":len(index)}
    (P/"VERIFICATION.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(bool(errors))


if __name__=="__main__":
    main()
