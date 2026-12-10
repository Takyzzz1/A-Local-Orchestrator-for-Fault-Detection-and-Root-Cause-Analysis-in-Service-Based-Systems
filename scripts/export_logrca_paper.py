"""Export editable Word and print PDF from the manuscript source."""
import os
import re
import subprocess
import tempfile
from pathlib import Path

import fitz
import markdown
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

P=Path(__file__).resolve().parents[1]/"docs/paper"
STAGE=Path(tempfile.gettempdir())/"logrca-paper-render"
PAGE="<!-- PAGE -->"


def settings(doc):
    normal=doc.styles["Normal"]
    normal.font.name="Times New Roman"
    normal.font.size=Pt(11)
    normal.paragraph_format.line_spacing=1.10
    for style in doc.styles:
        if style.name.casefold() in {"body text","heading 1","heading 2","title","caption"}:
            style.font.name="Times New Roman"
            style.font.color.rgb=RGBColor.from_string("202A36")
    for sec in doc.sections:
        sec.top_margin=sec.bottom_margin=Inches(.75)
        sec.left_margin=sec.right_margin=Inches(.85)
        footer=sec.footer.paragraphs[0]
        footer.alignment=1
        field=OxmlElement("w:fldSimple")
        field.set(qn("w:instr"),"PAGE")
        footer._p.append(field)
    for table in doc.tables:
        table.autofit=False
        header=[cell.text for cell in table.rows[0].cells]
        weights=[min(23,max(9,max(len(row.cells[j].text) for row in table.rows))) for j in range(len(header))]
        widths=[Inches(6.78*w/sum(weights)) for w in weights]
        for j,col in enumerate(table.columns):
            col.width=widths[j]
        for i,row in enumerate(table.rows):
            trpr=row._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            if i==0:
                trpr.append(OxmlElement("w:tblHeader"))
            for j,cell in enumerate(row.cells):
                cell.width=widths[j]
                if i==0:
                    shade=OxmlElement("w:shd")
                    shade.set(qn("w:fill"),"E9F0F5")
                    cell._tc.get_or_add_tcPr().append(shade)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after=Pt(3)
                    for run in paragraph.runs:
                        run.font.name="Times New Roman"
                        run.font.size=Pt(9.5)
                        run.bold=i==0


def html(source):
    body="\n".join('<section class="sheet">'+markdown.markdown(x,extensions=["tables","sane_lists","toc"])+"</section>"
                   for x in source.split(PAGE))
    return """<!doctype html><html lang="vi"><meta charset="utf-8"><title>LogRCA</title>
<style>
@page { size:A4; margin:16mm 18mm 17mm; }
body { color:#202a36; font-family:"Times New Roman",serif; font-size:11.5pt; line-height:1.29; }
.sheet { break-before:page; } .sheet:first-of-type { break-before:auto; }
h1 { font-size:24pt; line-height:1.12; margin:0 0 18pt; color:#12304b; }
h2 { font-size:17pt; color:#12304b; margin:0 0 12pt; }
h3 { font-size:13.5pt; color:#12304b; margin:13pt 0 7pt; }
h1,h2,h3 { break-after:avoid; }
p { margin:0 0 9pt; orphans:2; widows:2; }
li { margin:0 0 6pt; overflow-wrap:anywhere; }
ul { padding-left:19pt; }
table { width:100%; border-collapse:collapse; margin:8pt 0 11pt; font-size:9.4pt; line-height:1.17; }
th { background:#e9f0f5; text-align:left; color:#12304b; }
td,th { border:1px solid #c7d2dc; padding:4px 6px; vertical-align:top; }
tr { break-inside:avoid; } thead { display:table-header-group; }
img { display:block; max-width:100%; max-height:113mm; margin:8pt auto 5pt; }
p:has(img) { break-after:avoid; }
a { color:#00568a; text-decoration:underline; }
</style><body>"""+body+"</body></html>"


def main():
    STAGE.mkdir(exist_ok=True)
    source=(P/"LogRCA_paper.md").read_text(encoding="utf-8")
    fence=chr(96)*3
    word=source.replace(PAGE,f'{fence}{{=openxml}}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n{fence}')
    word=re.sub(r"(\]\(figures/[^)]+\))",r"\1{width=6.55in}",word)
    target=P/"LogRCA_paper.docx"
    subprocess.run(["pandoc","-f","markdown+raw_attribute-implicit_figures","-t","docx","--resource-path=.","-o",str(target)],
                   input=word.encode(),cwd=P,check=True)
    doc=Document(target);settings(doc);doc.save(target)
    html_path=STAGE/"LogRCA_paper.html"
    data=html(source).replace('src="figures/',f'src="{(P/"figures").as_uri()}/')
    html_path.write_text(data,encoding="utf-8")
    chrome=Path(os.environ["ProgramFiles"])/"Google/Chrome/Application/chrome.exe"
    raw=STAGE/"raw.pdf"
    subprocess.run([str(chrome),"--headless","--disable-gpu","--no-pdf-header-footer",
                    "--allow-file-access-from-files",f"--user-data-dir={STAGE/'browser-profile'}",
                    f"--print-to-pdf={raw}",html_path.as_uri()],check=True,capture_output=True,timeout=80)
    with fitz.open(raw) as out:
        appendix=next(i for i,p in enumerate(out,1) if "Phụ lục A. Tái lập" in p.get_text())
        print(f"PDF total={len(out)} main={appendix-1}")
        for i,page in enumerate(out,1):
            page.insert_text((page.rect.width/2-7,page.rect.height-19),str(i),fontsize=9,color=(.25,.31,.37))
            page.get_pixmap(matrix=fitz.Matrix(.85,.85),alpha=False).save(STAGE/f"page-{i:02}.png")
        out.save(P/"LogRCA_paper.pdf",garbage=4,deflate=True)
    print(STAGE)


if __name__=="__main__":
    main()
