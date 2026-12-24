const byId = (id) => document.getElementById(id);
const percent = (v) => v == null ? '—' : `${(v * 100).toFixed(1)}%`;
const numeric = (v) => v == null ? '—' : Array.isArray(v) ? v.map(numeric).join(' / ') : Number(v).toFixed(3);
const put = (target, tag, text) => {
  const node = document.createElement(tag);
  node.textContent = text;
  target.append(node);
  return node;
};
function table(target, headers, rows) {
  const node = document.createElement('table');
  const head = node.createTHead().insertRow();
  headers.forEach((label) => put(head, 'th', label));
  const body = node.createTBody();
  for (const row of rows) row.forEach((cell, i) => { if (!i) body.insertRow(); put(body.lastChild, 'td', cell); });
  target.append(node);
}
function renderRecommendation(data) {
  const r = data.recommendation;
  const target = byId('recommendation');
  target.replaceChildren();
  if (!r) {
    put(target, 'p', 'Chưa có dữ liệu đề xuất từ máy chủ.');
    return;
  }
  const marks = new Map();
  const statusLabels = {checked: 'Đã kiểm tra', skipped: 'Bỏ qua'};
  const riskLabels = {low: 'Thấp', medium: 'Trung bình', high: 'Cao'};
  const sections = [
    ['Kết luận', [r.conclusion]],
    ['Bằng chứng', [...r.evidence.map((x) => `${x.text} [${x.source}]`), ...(r.log_note ? [r.log_note] : [])]],
    ['Kiểm tra trước khi xử lý', r.checks.map((x) => `${x.text} [${x.source}]`)],
    ['Hành động đề xuất', r.actions.map((x) => `${x.text} [${x.source}]`)],
    ['Ưu tiên theo dõi', r.watch.map((x) => `${x.service} · horizon ${x.horizon}${x.confidence == null ? "" : " · " + percent(x.confidence)} [${x.source}]`)],
    ['Mức chắc chắn', [r.certainty]]
  ];
  sections.forEach(([name, items], section) => {
    const card = put(target, 'section', '');
    card.className = 'recommend-card';
    put(card, 'h3', name);
    if (!items.length) put(card, 'p', section === 3 ? 'Chuyển sang các bước kiểm tra ở trên.' : 'Chưa có bằng chứng phù hợp.');
    items.forEach((item, i) => {
      const line = put(card, 'p', item + ' ');
      if (section === 1 && r.evidence[i]?.tooltip) line.title = r.evidence[i].tooltip;
      if (section === 3 && r.actions[i]) {
        const chip = put(line, 'span', riskLabels[r.actions[i].risk]);
        chip.className = 'risk-chip risk-' + r.actions[i].risk;
      }
      if (section !== 2 && section !== 3) return;
      for (const [status, label] of Object.entries(statusLabels)) {
        const button = put(line, 'button', label);
        button.type = 'button';
        button.setAttribute('aria-pressed', 'false');
        button.onclick = () => {
          const key = `${section}:${i}`;
          if (marks.get(key) === label) marks.delete(key);
          else marks.set(key, label);
          for (const choice of line.querySelectorAll('button')) {
            choice.setAttribute('aria-pressed', String(marks.get(key) === choice.textContent));
          }
        };
      }
    });
  });
  if (r.watch_more?.length) {
    const details = put(target, 'details', '');
    put(details, 'summary', `Xem thêm ${r.watch_more.length} dịch vụ`);
    for (const row of r.watch_more) put(details, 'p', `${row.service} · horizon ${row.horizon} · ${percent(row.confidence)}`);
  }
  if (r.fault_family) {
    const card = put(target, 'section', '');
    card.className = 'recommend-card';
    const x = r.fault_family;
    put(card, 'h3', x.above_threshold ? 'Chắc chắn cao' : 'Khả năng cao nhất');
    put(card, 'p', x.label);
    put(card, 'p', `${x.family} · ${percent(x.confidence)} · Phát lại LR từ ${x.provenance}`);
    if (x.above_threshold) put(card, 'p', 'LR đúng 98,56% / 97,26% trên các lượt trả lời theo ngưỡng G2 (loại lỗi / hệ thống).');
    for (const check of x.checks) {
      const line = put(card, 'p', check.text + ' ');
      put(line, 'span', riskLabels[check.risk]).className = 'risk-chip risk-' + check.risk;
    }
    for (const action of x.actions) {
      const line = put(card, 'p', action.text + ' ');
      put(line, 'span', riskLabels[action.risk]).className = 'risk-chip risk-' + action.risk;
    }
  }
  if (!r.fault_family && data.stages.root.root != null) {
    put(target, 'p', 'Snapshot này chưa có kết quả LR đã đối chiếu với gốc T2.');
  }
  if (r.identity_note) put(target, 'p', r.identity_note);
  put(target, 'p', r.note);
  if (data.recommendation_narration) {
    const narration = data.recommendation_narration;
    put(target, 'h3', narration.mode === 'qwen' ? 'Qwen · thăm dò' : 'Mẫu cố định');
    put(target, 'p', narration.text);
  }
  function report() {
    const content = sections.flatMap(([label, items], section) => [
      `## ${label}`, '', ...(items.length ? items.map((item, i) => {
        const mark = marks.get(`${section}:${i}`);
        const risk = section === 3 && r.actions[i] ? ` · Rủi ro: ${riskLabels[r.actions[i].risk]}` : '';
        return `- ${item}${risk}${mark ? ` — ${mark}` : ''}`;
      }) : ['Chưa có dữ liệu.']), ''
    ]);
    const family = r.fault_family ? [
      '## Họ lỗi LR', '', r.fault_family.label,
      `${r.fault_family.above_threshold ? 'Chắc chắn cao' : 'Khả năng cao nhất'}: ${r.fault_family.family} · ${percent(r.fault_family.confidence)}`,
      ...r.fault_family.checks.map((x) => `- ${x.text}`),
      ...r.fault_family.actions.map((x) => `- ${x.text} · Rủi ro: ${riskLabels[x.risk]}`), ''
    ] : [];
    return ['# Báo cáo sự cố LogRCA', '', `Ca: ${data.case} · ${data.dataset}`, '', ...content, ...family, r.note].join('\n');
  }
  const exportButton = byId('exportReport');
  const printButton = byId('printReport');
  exportButton.disabled = printButton.disabled = false;
  exportButton.onclick = () => {
    const url = URL.createObjectURL(new Blob([report()], {type: 'text/markdown;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'logrca-incident.md';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  printButton.onclick = () => {
    byId('reportText').textContent = report();
    window.print();
  };
}
function render(data) {
  const {stages, names} = data;
  renderRecommendation(data);
  const target = Object.fromEntries(['fault', 'root', 'impact', 'role', 'sources', 'paths'].map((id) => [id, byId(id)]));
  Object.values(target).forEach((node) => node.replaceChildren());
  const stageHeading = (id) => {
    const s = stages[id];
    if (s.status === 'degraded') put(target[id], 'p', `Từ chối — ${s.reason}`);
    else put(target[id], 'p', `${s.method}${s.confidence == null ? '' : ` · ${percent(s.confidence)}`}${s.abstain ? ' · Từ chối theo ngưỡng' : ''}`);
    return s;
  };
  const f = stageHeading('fault');
  if (f.windows?.length) put(target.fault, 'p', f.windows.map((x, i) => `Khung ${i + 1}: ${x ? 'bất thường' : 'bình thường'}`).join(' · '));
  const r = stageHeading('root');
  if (r.ranking?.length) table(target.root, ['Dịch vụ', 'Tin cậy đã hiệu chỉnh'], r.ranking.map((x) => [names[x.node], percent(x.confidence)]));
  const a = data.impact_primary || stages.impact;
  if (data.impact_primary) {
    put(target.impact, 'p', `${a.method} · kết quả chính`);
    put(target.impact, 'p', 'Late Fusion Dense là lớp so sánh của snapshot.');
  } else stageHeading('impact');
  if (a.rows) {
    const positive = a.rows.filter((x) => x.affected).sort((x, y) => y.confidence - x.confidence);
    put(target.impact, 'p', `${positive.length} cặp dự báo ảnh hưởng · ${a.rows.filter((x) => x.abstain).length} cặp từ chối`);
    if (positive.length) table(target.impact, ['Dịch vụ', 'Horizon', 'Tin cậy'], positive.slice(0, 8).map((x) => [names[x.node], x.horizon, percent(x.confidence)]));
  }
  if (a.rows) {
    table(target.impact, ['Phương pháp TP', 'Loại lỗi · chính xác / độ phủ', 'Hệ thống · chính xác / độ phủ'], [
      ['max_z sớm · chính', '77,90% / 100%', '79,93% / 86,73%'],
      ['E1-GATv2 · so sánh development', '86,60% / 51,82%', '87,27% / 47,10%']
    ]);
  }
  const role = stageHeading('role');
  if (role.rows) table(target.role, ['Dịch vụ', 'Vai trò', 'Tier', 'Tin cậy'], role.rows.map((x) => [names[x.node], x.label ?? `Gợi ý: ${x.suggestion}`, x.tier, percent(x.confidence)]));
  if (data.paths.length) data.paths.forEach((path) => put(target.paths, 'p', path.map((i) => names[i]).join(' → ')));
  else put(target.paths, 'p', 'Chưa có đường gọi phù hợp.');
  if (r.sources && r.root != null) table(target.sources, ['Nguồn', 'Trọng số P1', 'Điểm nguồn tại gốc'], Object.entries(r.sources).map(([key, value]) => [key, numeric(r.weights[key]), numeric(value[r.root])]));
  else put(target.sources, 'p', 'Chưa có gốc được trả lời để đối chiếu điểm theo nút.');
}
async function load(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}
async function run() {
  const id = byId('fixture').value;
  const method = byId('method').value;
  const button = byId('analyze');
  button.disabled = true;
  byId('status').textContent = 'Đang chạy trên CPU…';
  try {
    if (id === 'g2-abstain') {
      const replay = await load('/v3/prompt-d-fixtures/g2-abstain.replay.json');
      render(replay);
      byId('status').textContent = 'Phát lại quyết định từ chối của T2 trên fold development.';
      return;
    }
    const snapshot = await load(`/v3/prompt-d-fixtures/${encodeURIComponent(id)}.json`);
    const response = await fetch('/api/v3/frozen-analysis', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({method, snapshot, narration: byId('narration').value})});
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail);
    render(result);
    byId('status').textContent = `${result.mode === 'replay' ? 'Phát lại development' : 'Suy luận trực tiếp từ snapshot development'} · ${numeric(result.cpu_seconds)} s`;
  } catch (error) {
    byId('status').textContent = `Không thể phân tích: ${error.message}`;
  } finally {
    button.disabled = false;
  }
}
try {
  const list = await load('/v3/prompt-d-fixtures/index.json');
  for (const item of list) put(byId('fixture'), 'option', item.label).value = item.id;
  const initial = list.find((item) => item.id === 'g2-answer') ?? list[0];
  if (initial) byId('fixture').value = initial.id;
  byId('method').value = 'p1';
  byId('fixture').addEventListener('change', () => {
    byId('method').value = list.find((item) => item.id === byId('fixture').value)?.method ?? 'p1';
  });
  byId('analyze').addEventListener('click', run);
  await run();
} catch (error) {
  byId('status').textContent = `Không thể tải ca development: ${error.message}`;
}
