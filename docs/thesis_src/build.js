// Build Vietnamese applied-master thesis (đề án) .docx from simple markup files.
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, ImageRun, PageBreak, Footer, PageNumber, NumberFormat,
  TableOfContents, StyleLevel, LevelFormat, SectionType, HighlightColor,
} = require('docx');
const { imageSize } = (() => { try { return require('image-size'); } catch (e) { return {}; } })();

const DIR = __dirname;
const FONT = 'Times New Roman';
const SZ = 26; // 13pt
const CM = 567;
const PAGE_W = 11906, ML = 3 * CM, MR = 2 * CM;
const TEXT_W = PAGE_W - ML - MR; // DXA

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// inline: **bold**, *italic*, [[highlight]]
function plain(t, base) {
  const out = [];
  const re = /(^|[^A-Za-z0-9_À-ỹ])([A-Za-zα-ωΔσλπ])_(\{[^}]+\}|[A-Za-z0-9∗]{1,4})(?![A-Za-z0-9_])/g;
  let last = 0, m;
  while ((m = re.exec(t))) {
    const st = m.index + m[1].length;
    if (st > last) out.push(new TextRun({ text: t.slice(last, st), font: FONT, size: SZ, ...base }));
    out.push(new TextRun({ text: m[2], italics: true, font: FONT, size: SZ, ...base }));
    out.push(new TextRun({ text: m[3].replace(/[{}]/g, ''), subScript: true, italics: true, font: FONT, size: SZ, ...base }));
    last = m.index + m[0].length;
  }
  if (last < t.length) out.push(new TextRun({ text: t.slice(last), font: FONT, size: SZ, ...base }));
  return out;
}

function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\[\[[^\]]+\]\]|\*[^*\s][^*]*\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(...plain(text.slice(last, m.index), base));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: FONT, size: SZ, ...base }));
    else if (t.startsWith('[[')) out.push(new TextRun({ text: '[' + t.slice(2, -2) + ']', highlight: 'yellow', bold: true, font: FONT, size: SZ, ...base }));
    else if (t.startsWith('`')) out.push(new TextRun({ text: t.slice(1, -1), font: 'Consolas', size: SZ - 4, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: FONT, size: SZ, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(...plain(text.slice(last), base));
  return out;
}

const body = (text) => new Paragraph({
  children: runs(text), alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: CM }, spacing: { line: 360, before: 0, after: 120 },
});

const border = { style: BorderStyle.SINGLE, size: 4, color: '000000' };
const borders = { top: border, bottom: border, left: border, right: border };

function table(rows, caption) {
  const ncol = rows[0].length;
  // width heuristic: proportional to max text length, clamp
  const lens = Array.from({ length: ncol }, (_, j) => Math.max(...rows.map(r => Math.min((r[j] || '').length, 60)), 4));
  const tot = lens.reduce((a, b) => a + b, 0);
  let widths = lens.map(l => Math.floor(TEXT_W * l / tot));
  widths = widths.map(w => Math.max(w, 900));
  const s = widths.reduce((a, b) => a + b, 0);
  widths = widths.map(w => Math.floor(w * TEXT_W / s));
  widths[ncol - 1] += TEXT_W - widths.reduce((a, b) => a + b, 0);
  const tsz = ncol >= 6 ? 20 : 22;
  const trs = rows.map((r, i) => new TableRow({
    tableHeader: i === 0, cantSplit: true,
    children: r.map((c, j) => new TableCell({
      borders, width: { size: widths[j], type: WidthType.DXA },
      shading: i === 0 ? { fill: 'D9E2F3', type: ShadingType.CLEAR, color: 'auto' } : undefined,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      children: [new Paragraph({ children: runs(c, { size: tsz, bold: i === 0 ? true : undefined }), spacing: { line: 276, before: 0, after: 0 } })],
    })),
  }));
  const out = [];
  if (caption) out.push(new Paragraph({ style: 'BangCaption', children: runs(caption, { size: 24, bold: true }), alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 80 } }));
  out.push(new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: widths, rows: trs }));
  out.push(new Paragraph({ children: [], spacing: { after: 120 } }));
  return out;
}

function image(file, widthCm, caption) {
  const p = path.join(DIR, 'img', file);
  const { w, h } = pngSize(p);
  const wpx = Math.round(widthCm / 2.54 * 96);
  const hpx = Math.round(wpx * h / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: 'png', data: fs.readFileSync(p), transformation: { width: wpx, height: hpx } })] }),
    new Paragraph({ style: 'HinhCaption', alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: runs(caption, { size: 24, italics: true }) }),
  ];
}

function parse(file) {
  const lines = fs.readFileSync(path.join(DIR, file), 'utf8').split('\n');
  const out = [];
  let i = 0, pendingCaption = null;
  while (i < lines.length) {
    const L = lines[i];
    if (!L.trim()) { i++; continue; }
    if (L.startsWith('|')) {
      const rows = [];
      while (i < lines.length && lines[i].startsWith('|')) {
        const cells = lines[i].trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
        if (!cells.every(c => /^:?-+:?$/.test(c))) rows.push(cells);
        i++;
      }
      out.push(...table(rows, pendingCaption)); pendingCaption = null; continue;
    }
    if (L.startsWith('@T ')) { pendingCaption = L.slice(3).trim(); i++; continue; }
    if (L.startsWith('@IMG ')) { const [f, w, c] = L.slice(5).split('|').map(s => s.trim()); out.push(...image(f, parseFloat(w), c)); i++; continue; }
    if (L.startsWith('@EQ ')) {
      out.push(new Paragraph({ children: [new TextRun({ text: '§§EQ:' + L.slice(4).trim() + '§§' })] }));
      i++; continue;
    }
    if (L.startsWith('@PENDING ')) {
      out.push(new Paragraph({ children: runs(L.slice(9), { size: 24 }), alignment: AlignmentType.JUSTIFIED,
        shading: { fill: 'FFF2CC', type: ShadingType.CLEAR, color: 'auto' },
        border: { left: { style: BorderStyle.SINGLE, size: 18, color: 'BF9000', space: 6 } },
        spacing: { before: 80, after: 160, line: 300 }, indent: { left: 200 } }));
      i++; continue;
    }
    if (L.startsWith('@NOTE ')) {
      out.push(new Paragraph({ children: [new TextRun({ text: 'Hiểu đơn giản: ', bold: true, font: FONT, size: 24, color: '1F4E79' }), ...runs(L.slice(6), { size: 24 })],
        alignment: AlignmentType.JUSTIFIED,
        shading: { fill: 'E8F1FA', type: ShadingType.CLEAR, color: 'auto' },
        border: { left: { style: BorderStyle.SINGLE, size: 18, color: '2E75B6', space: 6 } },
        spacing: { before: 80, after: 160, line: 300 }, indent: { left: 200 } }));
      i++; continue;
    }
    if (L.startsWith('@PB')) { out.push(new Paragraph({ children: [new PageBreak()] })); i++; continue; }
    if (L.startsWith('#### ')) { out.push(new Paragraph({ children: runs(L.slice(5), { bold: true, italics: true }), keepNext: true, spacing: { before: 160, after: 80, line: 360 } })); i++; continue; }
    if (L.startsWith('### ')) { out.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(L.slice(4))] })); i++; continue; }
    if (L.startsWith('## ')) { out.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(L.slice(3))] })); i++; continue; }
    if (L.startsWith('# ')) { out.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun(L.slice(2))] })); i++; continue; }
    if (L.startsWith('- ')) {
      out.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, children: runs(L.slice(2)), alignment: AlignmentType.JUSTIFIED, spacing: { line: 360, after: 60 } }));
      i++; continue;
    }
    if (/^\d+\) /.test(L)) {
      out.push(new Paragraph({ children: runs(L), alignment: AlignmentType.JUSTIFIED, indent: { left: CM, hanging: 400 }, spacing: { line: 360, after: 60 } }));
      i++; continue;
    }
    if (L.startsWith('@REF ')) {
      out.push(new Paragraph({ children: runs(L.slice(5)), alignment: AlignmentType.JUSTIFIED, indent: { left: 600, hanging: 600 }, spacing: { line: 300, after: 80 } }));
      i++; continue;
    }
    out.push(body(L)); i++;
  }
  return out;
}

const c = (text, opt = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: opt.before || 0, after: opt.after || 0, line: 312 },
  children: [new TextRun({ text, font: FONT, size: opt.size || SZ, bold: opt.bold, italics: opt.italics })] });

function cover(sub) {
  const title = 'A LOCAL ORCHESTRATOR FOR FAULT DETECTION AND ROOT CAUSE ANALYSIS IN SERVICE-BASED SYSTEMS';
  const titleVi = '(Bộ điều phối cục bộ cho phát hiện lỗi và phân tích nguyên nhân gốc trong hệ thống dựa trên dịch vụ)';
  const k = [
    c('BỘ GIÁO DỤC VÀ ĐÀO TẠO', { bold: true, size: 28 }),
    c('TRƯỜNG ĐẠI HỌC ........................................', { bold: true, size: 28, after: 1400 }),
    c('TRƯƠNG ANH KỲ', { bold: true, size: 28, after: 1400 }),
    c(title, { bold: true, size: 30, after: 200 }),
    c(titleVi, { italics: true, size: 26, after: 1100 }),
    c('ĐỀ ÁN TỐT NGHIỆP THẠC SĨ', { bold: true, size: 28 }),
    c('ĐỊNH HƯỚNG ỨNG DỤNG', { bold: true, size: 26, after: sub ? 300 : 2600 }),
  ];
  if (sub) k.push(
    c('Ngành: ........................................', { size: 26 }), c('Mã số: ........................................', { size: 26, after: 600 }),
    c('NGƯỜI HƯỚNG DẪN KHOA HỌC', { bold: true, size: 26 }), c('TS. TRẦN THANH TRÚC', { bold: true, size: 26, after: 1500 }));
  k.push(c('ĐÀ NẴNG – 2026', { bold: true, size: 26 }));
  return k;
}

function frontHeading(t) { return new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun(t)] }); }

const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 24 })] })] });
const pageProps = (fmt, start) => ({
  page: { size: { width: PAGE_W, height: 16838 }, margin: { top: 2 * CM, bottom: 2 * CM, left: ML, right: MR, footer: 600 },
    pageNumbers: fmt ? { start, formatType: fmt } : undefined },
});

const front = [
  ...parse('00_front.txt').slice(0, 0),
];

const doc = new Document({
  creator: 'Trương Anh Kỳ', title: 'Đề án tốt nghiệp thạc sĩ – LogRCA',
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: SZ } } },
    paragraphStyles: [
      { id: 'TOC1', name: 'toc 1', basedOn: 'Normal',
        paragraph: { spacing: { before: 0, after: 60, line: 240 } } },
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 30, bold: true }, paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 240, after: 360, line: 360 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 27, bold: true }, paragraph: { spacing: { before: 240, after: 120, line: 360 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: FONT, size: 26, bold: true, italics: true }, paragraph: { spacing: { before: 180, after: 80, line: 360 }, keepNext: true, outlineLevel: 2 } },
      { id: 'BangCaption', name: 'Bang Caption', basedOn: 'Normal', run: { font: FONT, size: 24, bold: true } },
      { id: 'HinhCaption', name: 'Hinh Caption', basedOn: 'Normal', run: { font: FONT, size: 24, italics: true } },
    ],
  },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '–', alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 1000, hanging: 360 } } } }] }] },
  sections: [
    { properties: pageProps(), children: cover(true) },
    { properties: { ...pageProps(NumberFormat.LOWER_ROMAN, 1), type: SectionType.NEXT_PAGE }, footers: { default: footer }, children: [
      ...parse('00_front.txt'),
      frontHeading('MỤC LỤC'),
      new TableOfContents('Mục lục', { hyperlink: true, headingStyleRange: '1-2' }),
      ...parse('00_abbr.txt'),
      frontHeading('DANH MỤC CÁC BẢNG'),
      new TableOfContents('Danh mục bảng', { hyperlink: true, stylesWithLevels: [new StyleLevel('Bang Caption', 1)] }),
      frontHeading('DANH MỤC CÁC HÌNH'),
      new TableOfContents('Danh mục hình', { hyperlink: true, stylesWithLevels: [new StyleLevel('Hinh Caption', 1)] }),
    ] },
    { properties: { ...pageProps(NumberFormat.DECIMAL, 1), type: SectionType.NEXT_PAGE }, footers: { default: footer }, children: [
      ...['01_modau.txt', '02_ch1.txt', '03_ch2.txt', '04_ch3.txt', '05_ch4.txt', '06_ketluan.txt', '07_refs.txt', '08_phuluc.txt']
        .filter(f => fs.existsSync(path.join(DIR, f))).flatMap(parse),
    ] },
  ],
});

Packer.toBuffer(doc).then(b => { fs.writeFileSync(path.join(DIR, 'raw.docx'), b); console.log('written', b.length); });
