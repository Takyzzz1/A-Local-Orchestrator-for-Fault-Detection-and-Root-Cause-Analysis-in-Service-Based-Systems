"use strict";
(() => {
  const byId = id => document.getElementById(id);
  const headings = {
    what_happened: "Chuyện gì xảy ra",
    suspected_root: "Nghi gốc ở đâu và vì sao",
    impact_scope: "Lan đến đâu",
    certainty_and_unknowns: "Độ chắc chắn và phần chưa biết",
    first_checks: "Nên kiểm tra gì trước",
  };
  const status = byId("status");
  const error = byId("error");
  const button = byId("analyze");

  async function checkStatus() {
    try {
      const response = await fetch("/api/llm/status");
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.status);
      status.textContent = `Model ${data.model} ${data.quantization} · RAM còn ${data.resources.available_ram_gb} GB · C: còn ${data.resources.free_c_gb} GB · ${
        data.available ? "sẵn sàng" : data.reason || "không khả dụng"
      }.`;
    } catch (reason) {
      status.textContent = "Không kiểm tra được trạng thái LLM; phân tích tất định vẫn khả dụng.";
      error.textContent = reason.message;
    }
  }

  function renderExplanation(explanation) {
    const root = byId("explanation");
    root.replaceChildren();
    if (!explanation) return;
    for (const [key, title] of Object.entries(headings)) {
      const section = document.createElement("section");
      section.className = "explanation-section";
      const heading = document.createElement("h3");
      heading.textContent = title;
      section.append(heading);
      for (const claim of explanation.sections[key] || []) {
        const paragraph = document.createElement("p");
        paragraph.className = "claim";
        paragraph.textContent = claim.text;
        section.append(paragraph);
      }
      root.append(section);
    }
  }

  button.addEventListener("click", async () => {
    error.textContent = "";
    const file = byId("snapshot").files[0];
    if (!file) {
      error.textContent = "Chọn một snapshot JSON trước.";
      return;
    }
    if (file.size > 4 * 1024 * 1024) {
      error.textContent = "Snapshot vượt giới hạn 4 MB.";
      return;
    }
    button.disabled = true;
    try {
      const snapshot = JSON.parse(await file.text());
      const response = await fetch("/api/llm/analyze", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({snapshot, enabled: byId("llm-enabled").checked}),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || response.status);
      byId("result").hidden = false;
      byId("mode").textContent = `Chế độ: ${result.mode} · Nguồn giải thích: ${result.explanation_source || "không có"}${result.fallback_reason ? ` · Lý do fallback: ${result.fallback_reason}` : ""}. GNN0: NOT RUN · GNN3: NOT RUN.`;
      renderExplanation(result.explanation);
      byId("tools").textContent = JSON.stringify(result.tools, null, 2);
      await checkStatus();
    } catch (reason) {
      error.textContent = reason.message;
    } finally {
      button.disabled = false;
    }
  });

  checkStatus();
})();
