import zipfile, re, json, sys
TEXT_W = 11906 - 3*567 - 2*567
with open('eqs.json', encoding='utf-8') as f:
    eqs = json.load(f)
with open('equation_numbers.json', encoding='utf-8') as f:
    numbers = json.load(f)
assert eqs.keys() == numbers.keys()
def fix(x):
    # m:rPr children order: lit, nor, scr, sty
    def rp(mo):
        body = mo.group(1)
        parts = re.findall(r'<m:(?:lit|nor|scr|sty)\b[^>]*/>', body)
        order = {'lit':0,'nor':1,'scr':2,'sty':3}
        parts.sort(key=lambda p: order[re.match(r'<m:(\w+)', p).group(1)])
        if any(p.startswith('<m:nor') for p in parts):
            parts = [p for p in parts if not p.startswith('<m:sty')]
        return '<m:rPr>' + ''.join(parts) + '</m:rPr>'
    x = re.sub(r'<m:rPr>(.*?)</m:rPr>', rp, x, flags=re.S)
    def dp(mo):
        body = mo.group(1)
        parts = re.findall(r'<m:\w+\b[^>]*/>|<m:ctrlPr>.*?</m:ctrlPr>', body, re.S)
        order = {'begChr':0,'sepChr':1,'endChr':2,'grow':3,'shp':4,'ctrlPr':5}
        parts.sort(key=lambda p: order.get(re.match(r'<m:(\w+)', p).group(1), 9))
        return '<m:dPr>' + ''.join(parts) + '</m:dPr>'
    x = re.sub(r'<m:dPr>(.*?)</m:dPr>', dp, x, flags=re.S)
    x = re.sub(r'<m:mcPr>(<m:mcJc[^>]*/>)(<m:count[^>]*/>)</m:mcPr>', r'<m:mcPr>\2\1</m:mcPr>', x)
    return x
eqs = {k: fix(v) for k, v in eqs.items()}
zin = zipfile.ZipFile('raw.docx')
doc = zin.read('word/document.xml').decode()
if 'xmlns:m=' not in doc[:3000]:
    doc = doc.replace('<w:document ', '<w:document xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" ', 1)
n = 0
def rep(mo):
    global n
    key = mo.group(1); n += 1
    num = f'<w:r><w:tab/></w:r><w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="26"/></w:rPr><w:t>({numbers[key]})</w:t></w:r>'
    tabs = f'<w:tabs><w:tab w:val="center" w:pos="{TEXT_W//2}"/><w:tab w:val="right" w:pos="{TEXT_W}"/></w:tabs>'
    return (f'<w:p><w:pPr><w:keepLines/>{tabs}<w:spacing w:before="120" w:after="160" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:tab/></w:r>{eqs[key]}{num}</w:p>')
doc2 = re.sub(r'<w:p>(?:(?!<w:p>).)*?§§EQ:([^§]+)§§.*?</w:p>', rep, doc, flags=re.S)
assert '§§' not in doc2, 'placeholder left'
assert n == len(eqs), (n, len(eqs))
zout = zipfile.ZipFile('out.docx', 'w', zipfile.ZIP_DEFLATED)
for it in zin.infolist():
    if it.filename.endswith('/'): continue
    data = doc2.encode() if it.filename == 'word/document.xml' else zin.read(it.filename)
    zout.writestr(it, data)
zout.close(); print('equations', n)
