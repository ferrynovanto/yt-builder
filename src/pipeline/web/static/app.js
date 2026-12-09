const state = {
  selectedVideoIds: new Set(),
  selectedShotIds: new Set(),
  bankItems: [],
  bankPage: 1,
  bankTotalPages: 1,
  bankTotal: 0,
  projects: [],
  currentSlug: null,
  currentProject: null,
  visualFilter: "all",
  activeJobId: null,
  pollTimer: null,
  geminiWebUrl: "https://gemini.google.com/u/2/app",
  geminiExpandContext: null,
  studioGeminiExpandVideoIds: null,
};

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function showBanner(msg, type = "info", progressPct = null, canStop = false) {
  const banner = document.getElementById("job-banner");
  const textEl = document.getElementById("job-banner-text");
  const pctEl = document.getElementById("job-banner-pct");
  const stopBtn = document.getElementById("btn-stop-job");
  const track = document.getElementById("job-progress-track");
  const fill = document.getElementById("job-progress-fill");

  banner.className = "job-banner";
  if (type === "error") banner.classList.add("error");
  if (type === "success") banner.classList.add("success");
  textEl.textContent = msg;

  if (progressPct !== null && progressPct !== undefined) {
    const pct = Math.max(0, Math.min(100, Math.round(Number(progressPct))));
    pctEl.textContent = `${pct}%`;
    pctEl.classList.remove("hidden");
    track.classList.remove("hidden");
    fill.style.width = `${pct}%`;
  } else {
    pctEl.classList.add("hidden");
    track.classList.add("hidden");
  }

  stopBtn.classList.toggle("hidden", !canStop);
  stopBtn.disabled = false;
  banner.classList.remove("hidden");
}

function hideBanner() {
  document.getElementById("job-banner").classList.add("hidden");
}

function renderJobState(job) {
  const active = ["queued", "running", "cancelling"].includes(job.status);
  const label = job.message || `Running ${job.kind}${job.slug ? ` (${job.slug})` : ""}...`;
  const type = job.status === "done" ? "success" : job.status === "failed" || job.status === "cancelled" ? "error" : "info";
  showBanner(label, type, job.progress ?? 0, active);
  if (job.status === "cancelling") {
    document.getElementById("btn-stop-job").disabled = true;
  }
}

function trackJob(job, onComplete) {
  state.activeJobId = job.id;
  renderJobState(job);
  if (state.pollTimer) clearInterval(state.pollTimer);

  state.pollTimer = setInterval(async () => {
    try {
      const { job: latest } = await api(`/api/jobs/${job.id}`);
      renderJobState(latest);
      if (latest.status === "done") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.activeJobId = null;
        showBanner(
          latest.message || `Completed ${latest.kind}${latest.slug ? ` (${latest.slug})` : ""}.`,
          "success",
          100,
          false,
        );
        if (onComplete) await onComplete(latest);
      } else if (latest.status === "cancelled") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.activeJobId = null;
        showBanner(`Stopped ${latest.kind}${latest.slug ? ` (${latest.slug})` : ""}.`, "error", latest.progress ?? 0, false);
      } else if (latest.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        state.activeJobId = null;
        showBanner(`Failed ${latest.kind}: ${latest.error}`, "error", latest.progress ?? 0, false);
      }
    } catch (err) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      state.activeJobId = null;
      showBanner(`Job polling error: ${err.message}`, "error");
    }
  }, 800);
}

document.getElementById("btn-stop-job").addEventListener("click", async () => {
  if (!state.activeJobId) return;
  try {
    document.getElementById("btn-stop-job").disabled = true;
    const { job } = await api(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
    renderJobState(job);
  } catch (err) {
    showBanner(`Stop failed: ${err.message}`, "error");
  }
});

async function resumeActiveJob() {
  const { jobs } = await api("/api/jobs");
  const running = (jobs || []).find((j) => ["queued", "running", "cancelling"].includes(j.status));
  if (running) {
    trackJob(running, async (finished) => {
      await loadBankFacets();
      await loadBank(state.bankPage);
      if (finished.slug) await loadProjects(finished.slug);
    });
  }
}

// ---------------- Tabs ----------------

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "studio") loadProjects();
    if (btn.dataset.tab === "brand") loadBrand();
  });
});

document.querySelectorAll(".subtab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".step-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`step-${btn.dataset.step}`).classList.add("active");
  });
});

document.getElementById("btn-close-banner").addEventListener("click", hideBanner);
document.getElementById("btn-close-modal").addEventListener("click", () => {
  document.getElementById("modal-overlay").classList.add("hidden");
});

// ---------------- Health ----------------

function syncGeminiWebUrl(url) {
  const clean = (url || "").trim() || "https://gemini.google.com/u/2/app";
  state.geminiWebUrl = clean;
  const inp = document.getElementById("gemini-web-url");
  if (inp) inp.value = clean;
  document.querySelectorAll(".gemini-web-open-link").forEach((el) => {
    el.setAttribute("href", clean);
  });
}

async function loadHealth() {
  const data = await api("/api/health");
  const wrap = document.getElementById("health-pills");
  wrap.innerHTML = "";
  const pills = [
    ["ffmpeg", data.ffmpeg],
    ["ffprobe", data.ffprobe],
    ["paper_grain", data.paper_grain],
    ["keys", data.keys.default],
  ];
  for (const [label, ok] of pills) {
    const span = document.createElement("span");
    span.className = `pill ${ok ? "ok" : "bad"}`;
    span.textContent = `${label}: ${ok ? "OK" : "MISSING"}`;
    wrap.appendChild(span);
  }
  const enc = data.video_encoder || "libx264";
  const encSpan = document.createElement("span");
  encSpan.className = `pill ${enc !== "libx264" ? "ok" : ""}`;
  encSpan.textContent = `enc: ${enc}`;
  encSpan.title = enc !== "libx264"
    ? `Hardware H.264 encoder active (${enc})`
    : "Software libx264 encoder (no hardware NVENC/QSV/AMF detected)";
  wrap.appendChild(encSpan);
  document.getElementById("sync-handle").value = data.tiktok_handle || "@philosophyminis";
  syncGeminiWebUrl(data.gemini_web_url);
}

document.getElementById("btn-save-gemini-url")?.addEventListener("click", async () => {
  const url = document.getElementById("gemini-web-url")?.value?.trim() || "";
  try {
    const res = await api("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gemini_web_url: url }),
    });
    syncGeminiWebUrl(res.gemini_web_url);
    showBanner(`Saved Gemini Web URL: ${res.gemini_web_url}`, "success");
  } catch (err) {
    showBanner(`Save Gemini Web URL failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-ping").addEventListener("click", async () => {
  try {
    showBanner("Pinging Gemini API...");
    const res = await api("/api/health/ping", { method: "POST" });
    if (res.ok) showBanner(`Gemini API OK: ${res.reply}`, "success");
    else showBanner(`Gemini API ping failed: ${res.error}`, "error");
  } catch (err) {
    showBanner(`Ping failed: ${err.message}`, "error");
  }
});

function formatCompactNum(n) {
  const num = Number(n || 0);
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(1)}M`;
  if (num >= 1_000) return `${(num / 1_000).toFixed(1)}K`;
  return String(num);
}

async function loadBankFacets() {
  const data = await api("/api/bank/facets");
  const c = data.counts || {};
  document.getElementById("bank-stats").innerHTML = `
    <span class="pill">Total: ${c.total ?? 0}</span>
    <span class="pill ok">Transcribed: ${c.transcribed ?? 0}</span>
    <span class="pill ${c.pending_transcript ? "warn" : ""}">Pending: ${c.pending_transcript ?? 0}</span>
    <span class="pill ok">Enriched: ${c.enriched ?? 0}</span>
    <span class="pill warn">Clusters: ${c.clusters ?? 0}</span>
    <span class="pill project-active">In Project: ${c.with_active_project ?? 0}</span>
  `;

  fillSelectOptions("bank-filter-category", data.categories || [], "All");
  fillSelectOptions("bank-filter-type", data.content_types || [], "All");
  fillSelectOptions("bank-filter-emotion", data.emotions || [], "All");
}

function fillSelectOptions(id, values, allLabel) {
  const sel = document.getElementById(id);
  const current = sel.value;
  sel.innerHTML = `<option value="">${allLabel}</option>`;
  for (const v of values) {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    sel.appendChild(opt);
  }
  if (values.includes(current)) sel.value = current;
}

async function loadClusters() {
  const { clusters } = await api("/api/bank/clusters?min_size=2&limit=25");
  const grid = document.getElementById("clusters-grid");
  grid.innerHTML = "";
  if (!clusters.length) {
    grid.innerHTML = `<div class="muted-box">No combo clusters yet. Click <strong>Enrich &amp; Rank Unscored</strong> to group related videos.</div>`;
    return;
  }
  for (const cl of clusters) {
    const card = document.createElement("div");
    card.className = "cluster-card";
    card.innerHTML = `
      <div><strong>${escapeHtml(cl.cluster)}</strong></div>
      <div class="muted">${cl.count} videos &bull; ${formatCompactNum(cl.total_views)} total views</div>
      <div class="bank-badges">
        <span class="pill ok">Avg Anim: ${cl.avg_animation_score}/10</span>
        <span class="pill warn">${escapeHtml(cl.dominant_emotion)}</span>
        ${cl.active_project_count > 0 ? `<span class="pill project-active">${cl.active_project_count}/${cl.count} in project</span>` : ""}
      </div>
      <div class="muted" style="font-size:0.78rem;">${cl.videos.slice(0, 3).map((v) => escapeHtml(v.title.length > 90 ? v.title.slice(0, 90).replace(/\s+\S*$/, "") : v.title)).join(" • ")}</div>
    `;
    const btn = document.createElement("button");
    btn.className = "btn btn-primary btn-sm";
    btn.textContent = `Select All ${cl.count} Videos`;
    btn.addEventListener("click", () => {
      for (const v of cl.videos) state.selectedVideoIds.add(v.video_id);
      const slugSuggestion = cl.cluster.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
      if (!document.getElementById("expand-slug").value.trim()) {
        document.getElementById("expand-slug").value = slugSuggestion;
      }
      renderBank();
      showBanner(`Selected ${cl.count} videos in cluster "${cl.cluster}".`, "success");
    });
    card.appendChild(btn);
    grid.appendChild(card);
  }
}

async function loadBank(page = state.bankPage) {
  state.bankPage = Math.max(1, page);
  const params = new URLSearchParams();
  const q = document.getElementById("bank-search").value.trim();
  const cat = document.getElementById("bank-filter-category").value;
  const typ = document.getElementById("bank-filter-type").value;
  const emo = document.getElementById("bank-filter-emotion").value;
  const status = document.getElementById("bank-filter-status").value;
  const hasProject = document.getElementById("bank-filter-project")?.value || "";
  const sort = document.getElementById("bank-sort").value;
  const pageSize = document.getElementById("bank-page-size").value;

  if (q) params.set("q", q);
  if (cat) params.set("category", cat);
  if (typ) params.set("content_type", typ);
  if (emo) params.set("emotion", emo);
  if (status) params.set("status", status);
  if (hasProject) params.set("has_project", hasProject);
  params.set("sort", sort);
  params.set("page", String(state.bankPage));
  params.set("page_size", String(pageSize));

  const res = await api(`/api/bank?${params.toString()}`);
  state.bankItems = res.items || [];
  state.bankPage = res.page || 1;
  state.bankTotalPages = res.total_pages || 1;
  state.bankTotal = res.total || 0;
  renderBank();
  renderPagination();
}

function renderPagination() {
  const label = `Page ${state.bankPage} of ${state.bankTotalPages} • ${state.bankTotal} videos`;
  document.querySelectorAll(".pagination-bar").forEach((bar) => {
    bar.querySelector(".page-info").textContent = label;
    bar.querySelector(".btn-page-prev").disabled = state.bankPage <= 1;
    bar.querySelector(".btn-page-next").disabled = state.bankPage >= state.bankTotalPages;
  });
}

function renderBank() {
  const list = document.getElementById("bank-list");
  list.innerHTML = "";
  if (!state.bankItems.length) {
    list.innerHTML = `<div class="muted-box">No transcripts match current filters. Click <strong>Sync Account</strong> or clear filters.</div>`;
    updateSelectionBar();
    return;
  }

  for (const item of state.bankItems) {
    const row = document.createElement("div");
    const activeProjects = item.active_projects || [];
    const hasActiveProj = Boolean(item.has_active_project && activeProjects.length);
    row.className = `bank-item${hasActiveProj ? " has-active-project" : ""}`;

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedVideoIds.has(item.video_id);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedVideoIds.add(item.video_id);
      else state.selectedVideoIds.delete(item.video_id);
      updateSelectionBar();
    });

    const body = document.createElement("div");
    const preview = (item.transcript || item.caption || "").slice(0, 175);
    const metaParts = [
      `${formatCompactNum(item.view_count)} views`,
      `Perf ${Number(item.performance_score || 0).toFixed(0)}`,
    ];
    if (item.category) metaParts.push(item.category);
    if (item.content_type) metaParts.push(item.content_type);
    if (item.emotion) metaParts.push(item.emotion);
    if (item.status && item.status !== "transcribed") metaParts.push(item.status);

    const animPill = item.animation_score
      ? `<span class="pill ${item.animation_score >= 7 ? "ok" : "warn"}" title="${escapeAttr(item.animation_reason || "")}">Anim ${item.animation_score}/10</span>`
      : "";
    const clusterPill = item.combo_cluster
      ? `<span class="pill ok">${escapeHtml(item.combo_cluster)}</span>`
      : "";
    const projectPill = hasActiveProj
      ? `<span class="pill project-active" title="${escapeAttr(
          activeProjects.map((p) => `${p.slug} (${p.latest_stage}): ${p.working_title}`).join(" | "),
        )}">Active Project: ${escapeHtml(
          activeProjects.length === 1 ? activeProjects[0].slug : `${activeProjects.length} projects`,
        )}</span>`
      : "";

    const titleBtn = document.createElement("button");
    titleBtn.type = "button";
    titleBtn.className = "card-title-link";
    titleBtn.textContent = item.title || item.video_id;
    const openReadModal = () => {
      document.getElementById("modal-title").textContent = item.title || item.video_id;
      const modalBody = document.getElementById("modal-body");
      const activeProjectsHtml = hasActiveProj
        ? `<div class="subcard" style="margin:0.65rem 0;">
            <strong>Active Project${activeProjects.length > 1 ? "s" : ""}:</strong>
            <div style="display:grid; gap:0.4rem; margin-top:0.4rem;">
              ${activeProjects
                .map(
                  (p, idx) => `
                <div class="inline-controls" style="justify-content:space-between;">
                  <span><code>${escapeHtml(p.slug)}</code> &mdash; ${escapeHtml(p.working_title)} <span class="pill">${escapeHtml(p.latest_stage)}</span></span>
                  <button type="button" class="btn btn-primary btn-sm btn-modal-open-proj" data-proj-idx="${idx}">Open in Studio</button>
                </div>`,
                )
                .join("")}
            </div>
          </div>`
        : "";
      modalBody.innerHTML = `
        <div class="bank-badges">
          <span class="pill">${formatCompactNum(item.view_count)} views</span>
          <span class="pill">Perf: ${Number(item.performance_score || 0).toFixed(1)}/100</span>
          ${item.animation_score ? `<span class="pill ok">Anim: ${item.animation_score}/10</span>` : ""}
          ${item.category ? `<span class="pill warn">${escapeHtml(item.category)}</span>` : ""}
          ${item.content_type ? `<span class="pill">${escapeHtml(item.content_type)}</span>` : ""}
          ${item.emotion ? `<span class="pill">${escapeHtml(item.emotion)}</span>` : ""}
          ${projectPill}
        </div>
        ${activeProjectsHtml}
        ${item.animation_reason ? `<p><strong>Animation Note:</strong> ${escapeHtml(item.animation_reason)}</p>` : ""}
        ${(item.thinkers || []).length ? `<p><strong>Thinkers:</strong> ${escapeHtml(item.thinkers.join(", "))}</p>` : ""}
        ${(item.themes || []).length ? `<p><strong>Themes:</strong> ${escapeHtml(item.themes.join(", "))}</p>` : ""}
        <p><a href="${escapeAttr(item.url)}" target="_blank" rel="noopener">Open on TikTok</a></p>
        <pre class="readme-pre">${escapeHtml(item.transcript || "(No transcript yet)")}</pre>
      `;
      modalBody.querySelectorAll(".btn-modal-open-proj").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const targetProj = activeProjects[Number(btn.dataset.projIdx)];
          if (!targetProj) return;
          document.getElementById("modal-overlay").classList.add("hidden");
          await loadProjects(targetProj.slug);
          document.querySelector('.tab-btn[data-tab="studio"]').click();
        });
      });
      document.getElementById("modal-overlay").classList.remove("hidden");
    };
    titleBtn.addEventListener("click", openReadModal);

    const metaDiv = document.createElement("div");
    metaDiv.className = "bank-meta-line";
    metaDiv.innerHTML = `<span>${escapeHtml(metaParts.join(" • "))}</span> ${projectPill} ${animPill} ${clusterPill}`;

    const snippetDiv = document.createElement("div");
    snippetDiv.className = "muted";
    snippetDiv.textContent = `${preview}${preview.length >= 175 ? "..." : ""}`;

    body.append(titleBtn, metaDiv, snippetDiv);

    const actions = document.createElement("div");
    actions.className = "bank-actions";

    if (hasActiveProj) {
      const openProjBtn = document.createElement("button");
      openProjBtn.className = "btn btn-primary btn-sm";
      openProjBtn.textContent = "Open Project";
      openProjBtn.title = `Open ${activeProjects[0].slug} in Project Studio`;
      openProjBtn.addEventListener("click", async () => {
        await loadProjects(activeProjects[0].slug);
        document.querySelector('.tab-btn[data-tab="studio"]').click();
      });
      actions.append(openProjBtn);
    }

    const relBtn = document.createElement("button");
    relBtn.className = "btn btn-secondary btn-sm";
    relBtn.textContent = "Related";
    relBtn.addEventListener("click", () => openRelatedModal(item));

    actions.append(relBtn);
    row.append(cb, body, actions);
    list.appendChild(row);
  }
  updateSelectionBar();
}

async function openRelatedModal(item) {
  document.getElementById("modal-title").textContent = `Combinable with: ${item.title || item.video_id}`;
  const body = document.getElementById("modal-body");
  body.innerHTML = `<div class="muted">Finding related transcripts...</div>`;
  document.getElementById("modal-overlay").classList.remove("hidden");

  const { items } = await api(`/api/bank/${encodeURIComponent(item.video_id)}/related?top_k=6`);
  if (!items.length) {
    body.innerHTML = `<div class="muted-box">No related matches yet. Run <strong>Enrich &amp; Rank Unscored</strong> first.</div>`;
    return;
  }
  body.innerHTML = "";
  for (const rel of items) {
    const rDiv = document.createElement("div");
    rDiv.className = "related-row";
    const relProjBadge =
      rel.has_active_project && (rel.active_projects || []).length
        ? `<span class="pill project-active">Active Project: ${escapeHtml(rel.active_projects[0].slug)}</span>`
        : "";
    rDiv.innerHTML = `
      <div>
        <div><strong>${escapeHtml(rel.title || rel.video_id)}</strong> ${relProjBadge}</div>
        <div class="muted">Match: ${(rel.similarity_score * 100).toFixed(0)}% &bull; ${escapeHtml((rel.match_reasons || []).join(" | "))}</div>
        <div class="muted">${formatCompactNum(rel.view_count)} views &bull; Anim: ${rel.animation_score || "-"}/10</div>
      </div>
    `;
    const addBtn = document.createElement("button");
    addBtn.className = "btn btn-primary btn-sm";
    const already = state.selectedVideoIds.has(rel.video_id);
    addBtn.textContent = already ? "Selected" : "+ Select";
    addBtn.disabled = already;
    addBtn.addEventListener("click", () => {
      state.selectedVideoIds.add(item.video_id);
      state.selectedVideoIds.add(rel.video_id);
      addBtn.textContent = "Selected";
      addBtn.disabled = true;
      renderBank();
    });
    rDiv.appendChild(addBtn);
    body.appendChild(rDiv);
  }
}

function updateSelectionBar() {
  const n = state.selectedVideoIds.size;
  document.getElementById("selected-count").textContent = `${n} selected`;
  document.getElementById("btn-expand-selected").disabled = n === 0;
  const webBtn = document.getElementById("btn-expand-gemini-web");
  if (webBtn) webBtn.disabled = n === 0;
  document.getElementById("expand-bar").classList.toggle("hidden", n === 0);
}

function updateFilterButtonLabel() {
  const ids = [
    "bank-filter-category",
    "bank-filter-type",
    "bank-filter-emotion",
    "bank-filter-status",
    "bank-filter-project",
  ];
  const activeCount = ids.filter((id) => (document.getElementById(id)?.value || "") !== "").length;
  document.getElementById("btn-toggle-filters").textContent =
    activeCount > 0 ? `Filters (${activeCount})` : "Filters";
}

document.getElementById("btn-clear-selected").addEventListener("click", () => {
  state.selectedVideoIds.clear();
  renderBank();
});

document.querySelectorAll(".btn-page-prev").forEach((btn) => {
  btn.addEventListener("click", () => loadBank(state.bankPage - 1));
});
document.querySelectorAll(".btn-page-next").forEach((btn) => {
  btn.addEventListener("click", () => loadBank(state.bankPage + 1));
});

document.getElementById("btn-toggle-clusters").addEventListener("click", async () => {
  const panel = document.getElementById("clusters-panel");
  panel.classList.toggle("hidden");
  if (!panel.classList.contains("hidden")) await loadClusters();
});

document.getElementById("btn-enrich-bank").addEventListener("click", async () => {
  try {
    const { job } = await api("/api/bank/enrich", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ limit: 60, force: false }),
    });
    trackJob(job, async () => {
      await loadBankFacets();
      await loadBank(state.bankPage);
      if (!document.getElementById("clusters-panel").classList.contains("hidden")) {
        await loadClusters();
      }
    });
  } catch (err) {
    showBanner(`Enrich failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-toggle-manual").addEventListener("click", () => {
  document.getElementById("manual-form").classList.toggle("hidden");
});

document.getElementById("btn-save-manual").addEventListener("click", async () => {
  try {
    await api("/api/bank/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: document.getElementById("man-id").value,
        title: document.getElementById("man-title").value,
        handle: document.getElementById("man-handle").value,
        transcript: document.getElementById("man-text").value,
      }),
    });
    document.getElementById("manual-form").classList.add("hidden");
    document.getElementById("man-id").value = "";
    document.getElementById("man-title").value = "";
    document.getElementById("man-text").value = "";
    showBanner("Saved manual transcript to bank.", "success");
    await loadBankFacets();
    await loadBank(1);
  } catch (err) {
    showBanner(`Save failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-sync-bank").addEventListener("click", async () => {
  try {
    const { job } = await api("/api/bank/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        handle: document.getElementById("sync-handle").value,
        limit: Number(document.getElementById("sync-limit").value ?? 50),
        max_api_transcribe: Number(document.getElementById("sync-max-api").value ?? 20),
        transcriber: document.getElementById("sync-transcriber").value,
        cookies_path: document.getElementById("sync-cookies").value.trim() || null,
      }),
    });
    trackJob(job, async () => {
      await loadBankFacets();
      await loadBank(1);
    });
  } catch (err) {
    showBanner(`Sync failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-toggle-sync").addEventListener("click", () => {
  document.getElementById("sync-drawer").classList.toggle("hidden");
});

document.getElementById("btn-toggle-filters").addEventListener("click", () => {
  document.getElementById("filters-drawer").classList.toggle("hidden");
});

document.getElementById("btn-open-glossary").addEventListener("click", () => {
  document.querySelector('.tab-btn[data-tab="glossary"]').click();
});

document.getElementById("btn-reset-filters").addEventListener("click", () => {
  ["bank-filter-category", "bank-filter-type", "bank-filter-emotion", "bank-filter-status", "bank-filter-project"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.value = "";
  });
  document.getElementById("bank-search").value = "";
  updateFilterButtonLabel();
  loadBank(1);
});

[
  "bank-search",
  "bank-filter-category",
  "bank-filter-type",
  "bank-filter-emotion",
  "bank-filter-status",
  "bank-filter-project",
  "bank-sort",
  "bank-page-size",
].forEach((id) => {
  const el = document.getElementById(id);
  if (!el) return;
  const evt = id === "bank-search" ? "input" : "change";
  el.addEventListener(evt, () => {
    updateFilterButtonLabel();
    loadBank(1);
  });
});

document.getElementById("btn-expand-selected").addEventListener("click", async () => {
  const ids = Array.from(state.selectedVideoIds);
  const slug = document.getElementById("expand-slug").value.trim() || null;
  const model = document.getElementById("expand-model").value || "auto";
  const auto_factcheck = Boolean(document.getElementById("expand-auto-factcheck")?.checked ?? true);
  try {
    const { job } = await api("/api/projects/expand", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_ids: ids, slug, model, auto_factcheck }),
    });
    trackJob(job, async (finished) => {
      const targetSlug = finished.result?.slug;
      await loadBankFacets();
      await loadBank(state.bankPage);
      await loadProjects(targetSlug);
      document.querySelector('.tab-btn[data-tab="studio"]').click();
    });
  } catch (err) {
    showBanner(`Expand failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-expand-gemini-web")?.addEventListener("click", async () => {
  const ids = Array.from(state.selectedVideoIds);
  const slug = document.getElementById("expand-slug").value.trim() || null;
  try {
    showBanner("Building Gemini Web prompt...");
    const res = await api("/api/projects/expand/web-prompt", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_ids: ids, slug }),
    });
    state.geminiExpandContext = { slug: res.slug, video_ids: res.video_ids };
    syncGeminiWebUrl(res.gemini_web_url);
    document.getElementById("gemini-expand-prompt-text").value = res.prompt || "";
    document.getElementById("gemini-web-expand-drawer").classList.remove("hidden");
    showBanner(`Gemini Web expand prompt ready for '${res.slug}'. Copy and run it in Gemini Web.`, "success");
  } catch (err) {
    showBanner(`Prompt export failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-copy-gemini-expand-prompt")?.addEventListener("click", async () => {
  const text = document.getElementById("gemini-expand-prompt-text")?.value || "";
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showBanner("Copied Gemini Web expand prompt to clipboard.", "success");
  } catch (err) {
    showBanner(`Copy failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-close-gemini-expand-drawer")?.addEventListener("click", () => {
  document.getElementById("gemini-web-expand-drawer")?.classList.add("hidden");
});

function showGeminiExpandImportResult(res) {
  if (res.under_target_length) {
    const need = Math.max(1, Number(res.min_target_words || 1160) - Number(res.word_count || 0));
    showBanner(
      `Imported '${res.working_title}' (${res.word_count}w / ~${res.est_minutes} min) — below 8.0 min target (need +${need}w). Deepen thin beats to 58–68w each and re-import.`,
      "error",
    );
  } else {
    showBanner(
      `Imported '${res.working_title}' (${res.word_count}w / ~${res.est_minutes} min, ${res.beats} beats) from Gemini Web.`,
      "success",
    );
  }
}

document.getElementById("btn-import-gemini-expand")?.addEventListener("click", async () => {
  const rawJson = document.getElementById("gemini-expand-json-input")?.value?.trim() || "";
  if (!rawJson) {
    showBanner("Paste the Gemini Web JSON response first.", "error");
    return;
  }
  const ctx = state.geminiExpandContext || {};
  const ids = ctx.video_ids || Array.from(state.selectedVideoIds);
  const slug = ctx.slug || document.getElementById("expand-slug")?.value?.trim() || null;
  try {
    showBanner("Validating & importing Gemini Web script...");
    const res = await api("/api/projects/expand/web-import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_json: rawJson, video_ids: ids, slug }),
    });
    document.getElementById("gemini-expand-json-input").value = "";
    document.getElementById("gemini-web-expand-drawer")?.classList.add("hidden");
    await loadBankFacets();
    await loadBank(state.bankPage);
    await loadProjects(res.slug);
    document.querySelector('.tab-btn[data-tab="studio"]').click();
    showGeminiExpandImportResult(res);
  } catch (err) {
    showBanner(`Import failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-studio-expand-gemini-web")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  try {
    showBanner("Building Gemini Web expand prompt...");
    const res = await api(`/api/projects/${encodeURIComponent(state.currentSlug)}/expand/web-prompt`, {
      method: "POST",
    });
    state.studioGeminiExpandVideoIds = res.video_ids || null;
    syncGeminiWebUrl(res.gemini_web_url);
    document.getElementById("studio-gemini-expand-prompt-text").value = res.prompt || "";
    document.getElementById("gemini-web-studio-expand-drawer")?.classList.remove("hidden");
    showBanner("Gemini Web expand prompt ready. Copy and run it in Gemini Web.", "success");
  } catch (err) {
    showBanner(`Expand prompt export failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-copy-studio-gemini-expand-prompt")?.addEventListener("click", async () => {
  const text = document.getElementById("studio-gemini-expand-prompt-text")?.value || "";
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showBanner("Copied Gemini Web expand prompt to clipboard.", "success");
  } catch (err) {
    showBanner(`Copy failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-close-studio-gemini-expand-drawer")?.addEventListener("click", () => {
  document.getElementById("gemini-web-studio-expand-drawer")?.classList.add("hidden");
});

document.getElementById("btn-import-studio-gemini-expand")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const rawJson = document.getElementById("studio-gemini-expand-json-input")?.value?.trim() || "";
  if (!rawJson) {
    showBanner("Paste the Gemini Web JSON response first.", "error");
    return;
  }
  try {
    showBanner("Validating & importing Gemini Web script...");
    const res = await api("/api/projects/expand/web-import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        raw_json: rawJson,
        video_ids: state.studioGeminiExpandVideoIds,
        slug: state.currentSlug,
      }),
    });
    document.getElementById("studio-gemini-expand-json-input").value = "";
    document.getElementById("gemini-web-studio-expand-drawer")?.classList.add("hidden");
    await loadBankFacets();
    await loadBank(state.bankPage);
    await loadProjects(res.slug);
    showGeminiExpandImportResult(res);
  } catch (err) {
    showBanner(`Import failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-factcheck-gemini-web")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  try {
    showBanner("Building Gemini Web fact-check prompt...");
    const res = await api(`/api/projects/${encodeURIComponent(state.currentSlug)}/factcheck/web-prompt`, {
      method: "POST",
    });
    syncGeminiWebUrl(res.gemini_web_url);
    document.getElementById("gemini-fc-prompt-text").value = res.prompt || "";
    document.getElementById("gemini-web-factcheck-drawer").classList.remove("hidden");
    showBanner("Gemini Web fact-check prompt ready. Copy and run it in Gemini Web.", "success");
  } catch (err) {
    showBanner(`Fact-check prompt export failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-copy-gemini-fc-prompt")?.addEventListener("click", async () => {
  const text = document.getElementById("gemini-fc-prompt-text")?.value || "";
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showBanner("Copied Gemini Web fact-check prompt to clipboard.", "success");
  } catch (err) {
    showBanner(`Copy failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-close-gemini-fc-drawer")?.addEventListener("click", () => {
  document.getElementById("gemini-web-factcheck-drawer")?.classList.add("hidden");
});

document.getElementById("btn-import-gemini-factcheck")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const rawJson = document.getElementById("gemini-fc-json-input")?.value?.trim() || "";
  if (!rawJson) {
    showBanner("Paste the Gemini Web fact-check JSON response first.", "error");
    return;
  }
  try {
    showBanner("Applying Gemini Web fact-check results...");
    const res = await api(`/api/projects/${encodeURIComponent(state.currentSlug)}/factcheck/web-import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_json: rawJson }),
    });
    document.getElementById("gemini-fc-json-input").value = "";
    document.getElementById("gemini-web-factcheck-drawer")?.classList.add("hidden");
    await loadProjectDetail(state.currentSlug);
    showBanner(
      `Fact-check imported (${res.total_claims} claims checked, ${res.issues_fixed}/${res.issues_found} issues patched).`,
      "success",
    );
  } catch (err) {
    showBanner(`Fact-check import failed: ${err.message}`, "error");
  }
});

// ---------------- Project Studio ----------------

async function loadProjects(selectSlug = null) {
  const { projects } = await api("/api/projects");
  state.projects = projects;
  const sel = document.getElementById("project-select");
  sel.innerHTML = "";
  for (const p of projects) {
    const opt = document.createElement("option");
    opt.value = p.slug;
    opt.textContent = `${p.slug} — ${p.working_title} (${p.word_count}w)`;
    sel.appendChild(opt);
  }

  if (!projects.length) {
    document.getElementById("studio-empty").classList.remove("hidden");
    document.getElementById("studio-workspace").classList.add("hidden");
    return;
  }

  document.getElementById("studio-empty").classList.add("hidden");
  document.getElementById("studio-workspace").classList.remove("hidden");

  const chosen = selectSlug || (projects.some((p) => p.slug === state.currentSlug) ? state.currentSlug : projects[0].slug);
  sel.value = chosen;
  await loadProjectDetail(chosen);
}

document.getElementById("project-select").addEventListener("change", (e) => {
  loadProjectDetail(e.target.value);
});
document.getElementById("btn-refresh-projects").addEventListener("click", () => loadProjects(state.currentSlug));

async function loadProjectDetail(slug) {
  if (state.currentSlug && state.currentSlug !== slug) {
    state.selectedShotIds.clear();
  }
  state.currentSlug = slug;
  const proj = await api(`/api/projects/${slug}`);
  state.currentProject = proj;
  renderStepper(proj.state?.stages || {});
  renderScript(proj);
  renderTTS(proj);
  renderBGM(proj);
  renderVisuals(proj.visuals || [], proj.flow_audit || null);
  renderAssemble(proj);
  renderShortBranch(proj);
  renderPublish(proj);
  loadVoxStudio(slug);
}

function renderStepper(stages) {
  const wrap = document.getElementById("stage-stepper");
  const keys = [
    ["expand", "1. Script & Fact-Check"],
    ["tts", "2. Voiceover"],
    ["flow_pack", "3. Flow Pack"],
    ["assemble", "4. Assemble"],
    ["short_assemble", "5. Short Branch"],
    ["publish", "6. Publish"],
  ];
  wrap.innerHTML = keys
    .map(([k, label]) => {
      const done = stages[k]?.status === "done" || stages[k]?.status === "uploaded";
      return `<span class="step-badge ${done ? "done" : ""}">${label}</span>`;
    })
    .join("");
}

function renderScript(proj) {
  const s = proj.script;
  if (!s) return;
  document.getElementById("script-title").textContent = s.working_title;
  document.getElementById("script-meta").textContent =
    `${s.estimated_word_count} words (~${(s.estimated_word_count / 145).toFixed(1)} min @ 145 wpm) • ${s.beats.length} beats • ${
      proj.script_is_verified ? "Verified Script" : "Draft Script"
    }`;
  document.getElementById("script-hook-rationale").textContent = s.new_hook_rationale || "";

  const fcBar = document.getElementById("script-factcheck-bar");
  const fcClaims = proj.factcheck?.claims || [];
  if (fcBar) {
    if (proj.factcheck) {
      const verifiedCnt = fcClaims.filter((c) => c.verdict === "VERIFIED").length;
      const nonVerified = fcClaims.filter((c) => c.verdict !== "VERIFIED");
      const fixedCnt = nonVerified.filter((c) => c.fixed || Boolean(c.suggested_correction)).length;
      const unfixedCnt = Math.max(0, nonVerified.length - fixedCnt);
      const claimCardsHtml = fcClaims
        .map((c) => {
          const urls = (c.source_urls || [])
            .map((u) => `<a href="${escapeAttr(u)}" target="_blank" rel="noopener">${escapeHtml(u)}</a>`)
            .join(" | ");
          const fixedPill = c.fixed ? `<span class="pill ok">Auto-Fixed</span>` : "";
          return `
            <div class="claim-card" style="padding:0.55rem 0.7rem;">
              <div class="beat-head" style="margin-bottom:0.25rem;">
                <strong>${escapeHtml(c.claim_id)} (${escapeHtml(c.beat_id)})</strong>
                <div class="inline-controls">
                  ${fixedPill}
                  <span class="pill verdict-${escapeAttr(c.verdict)}">${escapeHtml(c.verdict)}</span>
                </div>
              </div>
              <div><strong>Claim:</strong> ${escapeHtml(c.claim_text)}</div>
              <div class="muted">${escapeHtml(c.explanation || "")}</div>
              ${c.suggested_correction ? `<div><strong>Correction applied:</strong> ${escapeHtml(c.suggested_correction)}</div>` : ""}
              ${urls ? `<div class="muted">Sources: ${urls}</div>` : ""}
            </div>
          `;
        })
        .join("");
      fcBar.innerHTML = `
        <div class="beat-head">
          <div>
            <strong>Combined Web Fact-Check</strong>
            <span class="pill ok">Verified: ${verifiedCnt}/${fcClaims.length}</span>
            ${fixedCnt ? `<span class="pill ok">Auto-Fixed: ${fixedCnt}</span>` : ""}
            ${unfixedCnt ? `<span class="pill warn">Needs Review: ${unfixedCnt}</span>` : ""}
          </div>
          <button type="button" id="btn-inline-run-factcheck" class="btn btn-secondary btn-sm">Re-run Fact-Check</button>
        </div>
        ${
          nonVerified.length
            ? `<ul style="margin:0.35rem 0 0 1.2rem; padding:0; font-size:0.85rem;">${nonVerified
                .map(
                  (c) =>
                    `<li style="margin-bottom:0.2rem;"><span class="pill verdict-${escapeAttr(c.verdict)}">${escapeHtml(c.verdict)}</span> ${
                      c.fixed ? `<span class="pill ok">Auto-Fixed</span> ` : ""
                    }<strong>${escapeHtml(c.beat_id)}:</strong> ${escapeHtml(c.claim_text)}${
                      c.suggested_correction
                        ? ` &rarr; <em>Patched: ${escapeHtml(c.suggested_correction)}</em>`
                        : ` &mdash; <span class="muted">${escapeHtml(c.explanation || "")}</span>`
                    }</li>`,
                )
                .join("")}</ul>`
            : `<div class="muted" style="font-size:0.85rem;">All ${fcClaims.length} extracted claims verified against Wikipedia, Wikiquote, Open Library &amp; Crossref.</div>`
        }
        ${
          fcClaims.length
            ? `<details style="margin-top:0.5rem;">
                <summary style="cursor:pointer; font-weight:600; font-size:0.85rem;">Show full claim-by-claim report (${fcClaims.length} claims)</summary>
                <div class="claims-list" style="margin-top:0.5rem;">${claimCardsHtml}</div>
              </details>`
            : ""
        }
      `;
      fcBar.classList.remove("hidden");
    } else {
      const fcErr = proj.state?.stages?.expand?.factcheck_error;
      fcBar.innerHTML = `
        <div class="beat-head">
          <div>
            <strong>Web Fact-Check</strong>
            <span class="pill warn">${fcErr ? "Auto Fact-Check Skipped" : "Pending"}</span>
            ${fcErr ? `<span class="muted" style="margin-left:0.4rem;">${escapeHtml(fcErr)}</span>` : ""}
          </div>
          <button type="button" id="btn-inline-run-factcheck" class="btn btn-primary btn-sm">Run Fact-Check Now</button>
        </div>
      `;
      fcBar.classList.remove("hidden");
    }
    document.getElementById("btn-inline-run-factcheck")?.addEventListener("click", async () => {
      try {
        const { job } = await api(`/api/projects/${state.currentSlug}/factcheck`, { method: "POST" });
        trackJob(job, () => loadProjectDetail(state.currentSlug));
      } catch (err) {
        showBanner(`Fact-check failed: ${err.message}`, "error");
      }
    });
  }

  const essenceBox = document.getElementById("script-essence-box");
  const eb = proj.essence_brief;
  if (eb || s.essence_summary) {
    const brief = eb?.brief || {};
    const orig = eb?.originality;
    const origBadge = orig
      ? `<span class="pill ${orig.passed ? "ok" : "warn"}">${
          orig.passed ? "Originality Passed" : "Review Overlap"
        } (${orig.ngram_overlap_pct}% 5-gram overlap, ${(orig.flagged_examples || []).length} flagged)</span>`
      : "";
    const qa = eb?.quality_audit;
    const qaBadge = qa
      ? `<span class="pill ${qa.passed ? "ok" : "warn"}">${
          qa.passed ? "Step-5 Audit Passed" : `${(qa.issues || []).length} audit note(s)`
        }</span>`
      : "";
    const qaIssuesHtml =
      qa && !qa.passed && (qa.issues || []).length
        ? `<div class="muted" style="margin-top:0.35rem;"><strong>Step-5 Audit Notes:</strong> ${qa.issues.map(escapeHtml).join(" &bull; ")}</div>`
        : "";
    const metaphor = s.central_metaphor || brief.paper_collage_central_metaphor || "";
    const analogies = (s.fresh_analogies_used?.length ? s.fresh_analogies_used : brief.fresh_story_angles) || [];
    const books = (s.source_books_and_theories?.length ? s.source_books_and_theories : brief.theories_and_source_books) || [];
    const refs = (eb?.verified_references || []).slice(0, 6);
    const refsHtml = refs.length
      ? `<div class="muted" style="margin-top:0.35rem;"><strong>Verified Web References:</strong> ${refs
          .map((r) => {
            const label = r.title || r.url || "";
            return `<a href="${escapeAttr(r.url || "#")}" target="_blank" rel="noopener">${escapeHtml(label)}</a>`;
          })
          .join(" &bull; ")}</div>`
      : "";
    const verifyItems = s.verify_list || [];
    const verifyHtml = verifyItems.length
      ? `<div class="muted" style="margin-top:0.5rem;"><strong>VERIFY List (${verifyItems.length}):</strong><ul style="margin:0.25rem 0 0 1.2rem; padding:0;">${verifyItems
          .map((v) => {
            const conf = (v.confidence || "medium").toLowerCase();
            const badgeCls = conf === "high" ? "ok" : "warn";
            return `<li style="margin-bottom:0.2rem;"><span class="pill ${badgeCls}">${escapeHtml(conf.toUpperCase())}</span> ${escapeHtml(v.claim || "")} <span class="muted">(${escapeHtml(v.source_to_check || "")})</span></li>`;
          })
          .join("")}</ul></div>`
      : "";
    const avoided = brief.forbidden_source_examples || [];
    essenceBox.innerHTML = `
      <div class="beat-head">
        <strong>Research, Quality Audit &amp; VERIFY Brief</strong>
        <div class="inline-controls">${origBadge}${qaBadge}</div>
      </div>
      <div><strong>Core Thesis:</strong> ${escapeHtml(s.essence_summary || brief.core_philosophical_thesis || "")}</div>
      ${metaphor ? `<div class="muted" style="margin-top:0.35rem;"><strong>Central Metaphor:</strong> ${escapeHtml(metaphor)}</div>` : ""}
      ${books.length ? `<div class="muted" style="margin-top:0.35rem;"><strong>Theory &amp; Source Books:</strong> ${books.map(escapeHtml).join(" &bull; ")}</div>` : ""}
      ${refsHtml}
      ${analogies.length ? `<div class="muted" style="margin-top:0.35rem;"><strong>Real Cases Used:</strong> ${analogies.map(escapeHtml).join(" &bull; ")}</div>` : ""}
      ${avoided.length ? `<div class="muted" style="margin-top:0.35rem;"><strong>Avoided Source Examples:</strong> ${avoided.map(escapeHtml).join(" &bull; ")}</div>` : ""}
      ${qaIssuesHtml}
      ${verifyHtml}
    `;
    essenceBox.classList.remove("hidden");
  } else {
    essenceBox.classList.add("hidden");
  }

  const wrap = document.getElementById("beats-editor");
  wrap.innerHTML = "";
  const claimsByBeat = new Map();
  for (const c of fcClaims) {
    if (!c.beat_id) continue;
    if (!claimsByBeat.has(c.beat_id)) claimsByBeat.set(c.beat_id, []);
    claimsByBeat.get(c.beat_id).push(c);
  }
  for (const beat of s.beats) {
    const card = document.createElement("div");
    card.className = "beat-card";
    card.dataset.beatId = beat.beat_id;
    const beatClaims = claimsByBeat.get(beat.beat_id) || [];
    let beatFcPill = "";
    if (beatClaims.length) {
      const flagged = beatClaims.filter((c) => c.verdict !== "VERIFIED");
      const tip = beatClaims.map((c) => `${c.verdict}: ${c.claim_text}`).join(" | ");
      if (flagged.length === 0) {
        beatFcPill = `<span class="pill ok" title="${escapeAttr(tip)}">&#10003; ${beatClaims.length} Fact${beatClaims.length > 1 ? "s" : ""} Verified</span>`;
      } else if (flagged.every((c) => Boolean(c.fixed))) {
        beatFcPill = `<span class="pill ok" title="${escapeAttr(tip)}">&#10003; Auto-Fixed (${flagged.length})</span>`;
      } else {
        const hasMisattr = flagged.some((c) => c.verdict === "MISATTRIBUTED");
        beatFcPill = `<span class="pill ${hasMisattr ? "bad" : "warn"}" title="${escapeAttr(tip)}">${flagged.map((c) => escapeHtml(c.verdict)).join(", ")}</span>`;
      }
    }
    card.innerHTML = `
      <div class="beat-head">
        <div>
          <strong>${escapeHtml(beat.beat_id)} — ${escapeHtml(beat.chapter)}</strong>
          ${beatFcPill}
        </div>
        <div class="inline-controls">
          <select class="beat-asset-type">
            <option value="still" ${beat.asset_type === "still" ? "selected" : ""}>still</option>
            <option value="video" ${beat.asset_type === "video" ? "selected" : ""}>video</option>
          </select>
          <label class="inline-label"><input type="checkbox" class="beat-short" ${beat.is_short_highlight ? "checked" : ""} /> Short</label>
          <label class="inline-label"><input type="checkbox" class="beat-sage" ${beat.narrator_present ? "checked" : ""} /> Narrator</label>
        </div>
      </div>
      <div class="muted" style="margin-bottom:0.4rem;">Scene: ${escapeHtml(beat.subject)}</div>
      <textarea class="beat-narration" rows="3">${escapeHtml(beat.narration)}</textarea>
    `;
    wrap.appendChild(card);
  }
}

document.getElementById("btn-copy-all-script").addEventListener("click", async () => {
  const s = state.currentProject?.script;
  if (!s) return;
  const cards = document.querySelectorAll("#beats-editor .beat-card");
  const lines = [`# ${s.working_title}`, ""];
  let currentChapter = "";
  let totalWords = 0;

  cards.forEach((card, idx) => {
    const narration = card.querySelector(".beat-narration").value.trim();
    const chapter = s.beats[idx]?.chapter || "";
    if (chapter && chapter !== currentChapter) {
      currentChapter = chapter;
      lines.push(`## ${chapter}`, "");
    }
    if (narration) {
      totalWords += narration.split(/\s+/).filter(Boolean).length;
      lines.push(narration, "");
    }
  });

  const text = lines.join("\n").trim();
  const btn = document.getElementById("btn-copy-all-script");
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    showBanner(`Copied full script (${totalWords} words) to clipboard.`, "success");
    btn.textContent = "Copied!";
    setTimeout(() => {
      btn.textContent = "Copy All Script";
    }, 1500);
  } catch (err) {
    showBanner(`Copy failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-save-script").addEventListener("click", async () => {
  if (!state.currentProject?.script) return;
  const updated = structuredClone(state.currentProject.script);
  const cards = document.querySelectorAll("#beats-editor .beat-card");
  cards.forEach((card, idx) => {
    updated.beats[idx].narration = card.querySelector(".beat-narration").value.trim();
    updated.beats[idx].asset_type = card.querySelector(".beat-asset-type").value;
    updated.beats[idx].is_short_highlight = card.querySelector(".beat-short").checked;
    updated.beats[idx].narrator_present = card.querySelector(".beat-sage").checked;
  });

  try {
    const res = await api(`/api/projects/${state.currentSlug}/script`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updated),
    });
    showBanner(`Saved script edits (${res.word_count} words).`, "success");
    await loadProjectDetail(state.currentSlug);
  } catch (err) {
    showBanner(`Save script failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-regenerate-script").addEventListener("click", () => {
  const slug = state.currentSlug || document.getElementById("project-select")?.value;
  if (!slug) {
    showBanner("No project selected to regenerate.", "error");
    return;
  }
  const overlay = document.getElementById("modal-overlay");
  const titleEl = document.getElementById("modal-title");
  const bodyEl = document.getElementById("modal-body");
  titleEl.textContent = "Regenerate Script?";
  bodyEl.innerHTML = `
    <p>Regenerate the script for <code>${escapeHtml(slug)}</code> from its source transcript(s)?</p>
    <p class="muted">This will replace the current script and reset Voiceover, Visual Prompts, and rendered MP4s (and re-run Fact-Check if checked).</p>
    <label class="inline-label" style="margin-top:0.5rem;">
      <input type="checkbox" id="regen-auto-factcheck" checked /> Automatically run Web Fact-Check after regenerating
    </label>
    <div class="inline-controls" style="justify-content:flex-end; margin-top:1rem;">
      <button type="button" id="btn-regen-cancel" class="btn btn-secondary">Cancel</button>
      <button type="button" id="btn-regen-confirm" class="btn btn-primary">Confirm Regenerate</button>
    </div>
  `;
  overlay.classList.remove("hidden");

  document.getElementById("btn-regen-cancel").addEventListener("click", () => {
    overlay.classList.add("hidden");
  });

  document.getElementById("btn-regen-confirm").addEventListener("click", async () => {
    const auto_factcheck = Boolean(document.getElementById("regen-auto-factcheck")?.checked ?? true);
    overlay.classList.add("hidden");
    try {
      const model = document.getElementById("regen-model").value;
      showBanner(`Starting script regeneration for ${slug}...`, "info", 5, false);
      const { job } = await api(`/api/projects/${encodeURIComponent(slug)}/regenerate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model, auto_factcheck }),
      });
      trackJob(job, async () => {
        await loadProjects(slug);
      });
    } catch (err) {
      showBanner(`Regenerate failed: ${err.message}`, "error");
    }
  });
});

// ---------------- TTS ----------------

function renderTTS(proj) {
  const box = document.getElementById("tts-player-box");
  const list = document.getElementById("tts-timings-list");
  const audioEl = document.getElementById("tts-audio");
  list.innerHTML = "";
  if (proj.media_urls?.narration_wav && proj.timings) {
    box.classList.remove("hidden");
    document.getElementById("tts-info").textContent =
      `${proj.timings.provider} (${proj.timings.voice}) • ${proj.timings.total_duration_sec}s`;
    const cacheTag = encodeURIComponent(
      proj.state?.stages?.tts?.updated_at || String(proj.timings.total_duration_sec || ""),
    );
    const nextUrl = `${proj.media_urls.narration_wav}?v=${cacheTag}`;
    if (audioEl.dataset.loadedUrl !== nextUrl) {
      audioEl.dataset.loadedUrl = nextUrl;
      audioEl.src = nextUrl;
    }
    for (const b of proj.timings.beats || []) {
      const row = document.createElement("div");
      row.textContent = `${b.beat_id} [${b.start_sec.toFixed(1)}s - ${b.end_sec.toFixed(1)}s] (${b.duration_sec.toFixed(1)}s) — ${b.chapter}`;
      list.appendChild(row);
    }
  } else {
    audioEl.pause();
    audioEl.removeAttribute("src");
    delete audioEl.dataset.loadedUrl;
    audioEl.load();
    box.classList.add("hidden");
  }
}

document.getElementById("btn-run-tts").addEventListener("click", async () => {
  try {
    const { job } = await api(`/api/projects/${state.currentSlug}/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: document.getElementById("tts-provider").value,
        voice: document.getElementById("tts-voice").value.trim() || null,
      }),
    });
    trackJob(job, () => loadProjectDetail(state.currentSlug));
  } catch (err) {
    showBanner(`TTS failed: ${err.message}`, "error");
  }
});

function _renderBGMControl(prefix, bgm) {
  const pill = document.getElementById(`${prefix}-status-pill`);
  const info = document.getElementById(`${prefix}-info`);
  const delBtn = document.getElementById(prefix === "short-bgm" ? "btn-short-del-bgm" : "btn-del-bgm");
  const playerBox = document.getElementById(`${prefix}-player-box`);
  const playerLabel = document.getElementById(`${prefix}-player-label`);
  const audioEl = document.getElementById(`${prefix}-audio`);
  if (!pill) return;

  const meta = bgm?.meta || null;
  const src = bgm?.active_source || "none";
  if (src === "short") {
    pill.className = "pill ok";
    pill.textContent = "Short BGM";
  } else if (src === "project") {
    pill.className = "pill ok";
    pill.textContent = prefix === "short-bgm" ? "Inheriting Long BGM" : "Project BGM";
  } else if (src === "brand") {
    pill.className = "pill warn";
    pill.textContent = "Brand Default";
  } else {
    pill.className = "pill";
    pill.textContent = "No BGM";
  }

  if (info) {
    if (meta && meta.original_filename) {
      const durTxt = meta.duration_sec ? `${meta.duration_sec}s` : "ready";
      info.textContent = `Uploaded: ${meta.original_filename} (${durTxt}) · loops & mixes at -12 dB`;
    } else if (bgm?.filename) {
      info.textContent = `Using ${src} track: ${bgm.filename} (mixed at -12 dB)`;
    } else {
      info.textContent =
        prefix === "short-bgm"
          ? "Upload dedicated Short audio or inherit Long Project BGM / Brand Audio Pack."
          : "Optional audio uploaded here (.mp3, .wav, .m4a, .flac) automatically loops & mixes at -12 dB during render.";
    }
  }

  if (delBtn) delBtn.classList.toggle("hidden", !bgm?.has_own_bgm);

  if (bgm?.media_url && playerBox && audioEl) {
    playerBox.classList.remove("hidden");
    if (playerLabel) {
      const origName = meta?.original_filename || bgm.filename || "";
      playerLabel.textContent = meta?.duration_sec ? `${origName} (${meta.duration_sec}s)` : origName;
    }
    const tag = encodeURIComponent(`${bgm.filename || "bgm"}_${meta?.original_filename || ""}_${meta?.duration_sec || ""}`);
    const nextUrl = `${bgm.media_url}?v=${tag}`;
    if (audioEl.dataset.loadedUrl !== nextUrl) {
      audioEl.dataset.loadedUrl = nextUrl;
      audioEl.src = nextUrl;
    }
  } else if (playerBox && audioEl) {
    audioEl.pause();
    audioEl.removeAttribute("src");
    delete audioEl.dataset.loadedUrl;
    audioEl.load();
    playerBox.classList.add("hidden");
  }
}

function renderBGM(proj) {
  _renderBGMControl("bgm", proj.bgm || {});
}

async function _runBGMUpload(branch, file) {
  if (!state.currentSlug || !file) return;
  try {
    const fd = new FormData();
    fd.append("branch", branch);
    fd.append("file", file);
    showBanner(`Uploading ${branch} background music (${file.name})...`);
    const res = await fetch(`/api/projects/${state.currentSlug}/bgm/upload`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = j.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    showBanner(`Uploaded ${branch} music: ${file.name}. Next render will mix it at -12 dB.`, "success");
    await loadProjectDetail(state.currentSlug);
  } catch (err) {
    showBanner(`Music upload failed: ${err.message}`, "error");
  }
}

async function _runBGMDelete(branch) {
  try {
    await api(`/api/projects/${state.currentSlug}/bgm?branch=${encodeURIComponent(branch)}`, {
      method: "DELETE",
    });
    showBanner(`Removed ${branch} project music.`, "success");
    await loadProjectDetail(state.currentSlug);
  } catch (err) {
    showBanner(`Remove music failed: ${err.message}`, "error");
  }
}

document.getElementById("btn-upload-bgm")?.addEventListener("click", () => {
  const inp = document.getElementById("input-bgm-upload");
  if (inp) {
    inp.value = "";
    inp.click();
  }
});
document.getElementById("input-bgm-upload")?.addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (file) _runBGMUpload("main", file);
});
document.getElementById("btn-del-bgm")?.addEventListener("click", () => _runBGMDelete("main"));

// ---------------- Google Flow Visuals ----------------

document.querySelectorAll("#visual-filters .pill").forEach((pill) => {
  pill.addEventListener("click", () => {
    document.querySelectorAll("#visual-filters .pill").forEach((p) => p.classList.remove("active"));
    pill.classList.add("active");
    state.visualFilter = pill.dataset.filter;
    renderVisuals(state.currentProject?.visuals || []);
  });
});

function getFallbackShotIds() {
  const proj = state.currentProject;
  if (!proj || proj.flow_uncompiled) return [];
  const visuals = proj.visuals || [];
  if (visuals.some((v) => v.is_fallback !== undefined)) {
    return visuals
      .filter((v) => Boolean(v.is_fallback))
      .map((v) => v.shot_id || v.beat_id)
      .filter(Boolean);
  }
  const fbIds = (proj.llm_fallback_batches || []).flatMap((f) => f.shot_ids || []);
  return Array.from(new Set(fbIds));
}

function isShotFallback(v, fallbackIdSet) {
  if (state.currentProject?.flow_uncompiled) return false;
  const shotLabel = v.shot_id || v.beat_id;
  return v.is_fallback !== undefined ? Boolean(v.is_fallback) : fallbackIdSet.has(shotLabel);
}

function updateVisualSelectionBar() {
  const count = state.selectedShotIds.size;
  const bulkBtn = document.getElementById("btn-regenerate-selected-visuals");
  if (bulkBtn) {
    bulkBtn.textContent = `Regenerate Selected (${count})`;
    bulkBtn.disabled = count === 0;
  }
  const uniqFb = getFallbackShotIds();
  const fbBtn = document.getElementById("btn-select-fallback-shots");
  if (fbBtn) {
    fbBtn.textContent = `Select Fallbacks (${uniqFb.length})`;
    fbBtn.disabled = uniqFb.length === 0;
  }
  const fbRegenBtn = document.getElementById("btn-regenerate-fallback-shots");
  if (fbRegenBtn) {
    fbRegenBtn.textContent = `Regenerate Fallbacks (${uniqFb.length})`;
    fbRegenBtn.disabled = uniqFb.length === 0;
  }
}

function _bindDropzone(dz, fi, onFile) {
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", async (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files.length) await onFile(e.dataTransfer.files[0]);
  });
  fi.addEventListener("change", async () => {
    if (fi.files.length) await onFile(fi.files[0]);
  });
}

function renderVisuals(visuals, flowAudit = state.currentProject?.flow_audit || null) {
  const stillCount = visuals.filter((v) => v.still_file || (v.asset_type === "still" && v.uploaded_file)).length;
  const animShots = visuals.filter((v) => v.asset_type === "video");
  const videoCount = animShots.filter((v) => v.video_file || v.uploaded_file).length;

  const themeSel = document.getElementById("visuals-theme-select");
  if (themeSel) {
    const availThemes = state.currentProject?.available_themes || {};
    const themeKeys = Object.keys(availThemes);
    if (themeKeys.length) {
      themeSel.innerHTML = themeKeys
        .map((tid) => `<option value="${escapeAttr(tid)}">Theme: ${escapeHtml(availThemes[tid].label || tid)}</option>`)
        .join("");
    }
    const activeTheme = state.currentProject?.flow_theme || "paper-philosophy-editorial";
    if (Array.from(themeSel.options).some((o) => o.value === activeTheme)) {
      themeSel.value = activeTheme;
    }
  }

  const bakeoffPanel = document.getElementById("style-bakeoff-panel");
  if (bakeoffPanel) {
    const bakeoff = state.currentProject?.style_bakeoff || [];
    if (bakeoff.length) {
      bakeoffPanel.classList.remove("hidden");
      bakeoffPanel.innerHTML = `
        <details class="prompt-box">
          <summary style="cursor:pointer; font-weight:600;">Style Bake-Off (S01 &mdash; Preview ${bakeoff.length} Themes in Google Flow)</summary>
          <div style="margin-top:0.65rem; display:grid; gap:0.6rem;">
            ${bakeoff
              .map(
                (opt, i) => `
              <div style="border-top:1px solid rgba(0,0,0,0.08); padding-top:0.5rem;">
                <div class="inline-controls" style="justify-content:space-between;">
                  <strong>${escapeHtml(opt.label || opt.theme)} <code>${escapeHtml(opt.theme)}</code></strong>
                  <button type="button" class="btn btn-secondary btn-sm btn-copy-bakeoff" data-idx="${i}">Copy S01 Prompt</button>
                </div>
                ${opt.description ? `<p class="muted" style="margin:0.2rem 0 0.35rem;">${escapeHtml(opt.description)}</p>` : ""}
                <div class="prompt-box">${escapeHtml(opt.still_prompt || "")}</div>
              </div>`
              )
              .join("")}
          </div>
        </details>
      `;
      bakeoffPanel.querySelectorAll(".btn-copy-bakeoff").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const item = bakeoff[Number(btn.dataset.idx)];
          if (!item?.still_prompt) return;
          await navigator.clipboard.writeText(item.still_prompt);
          showBanner(`Copied S01 bake-off prompt for ${item.theme}`, "success");
        });
      });
    } else {
      bakeoffPanel.classList.add("hidden");
      bakeoffPanel.innerHTML = "";
    }
  }

  const flowUrlInput = document.getElementById("flow-project-url");
  const openFlowBtn = document.getElementById("btn-open-flow-project");
  const savedFlowUrl = (state.currentProject?.flow_project_url || "").trim();
  if (flowUrlInput) flowUrlInput.value = savedFlowUrl;
  if (openFlowBtn) openFlowBtn.href = savedFlowUrl || "https://flow.google.com/";

  const auditHtml = flowAudit
    ? `<span class="pill ${flowAudit.passed ? "ok" : "warn"}">${
        flowAudit.passed ? "Flow Self-Check Passed" : `${(flowAudit.issues || []).length} prompt note(s)`
      }</span>`
    : "";
  const syncHtml = state.currentProject?.flow_out_of_sync
    ? `<span class="pill warn">Script changed — click Regenerate Visual Prompts to re-sync</span>`
    : "";
  const previewHtml = state.currentProject?.flow_uncompiled
    ? `<span class="pill bad">Preview (uncompiled) — click Regenerate Visual Prompts for AI Visual Planner</span>`
    : "";
  const fallbacks = state.currentProject?.llm_fallback_batches || [];
  const fallbackIdSet = new Set(fallbacks.flatMap((f) => f.shot_ids || []));
  const fallbackHtml = fallbacks.length
    ? `<span class="pill bad" title="${escapeAttr(fallbacks.map((f) => `${f.batch} (${f.shot_range}): ${f.reason}`).join("; "))}">LLM Fallback Warning: ${fallbacks.length} batch(es) [${escapeHtml(fallbacks.map((f) => f.shot_range).join(", "))}]</span>`
    : "";
  document.getElementById("visuals-progress").innerHTML =
    `${stillCount} / ${visuals.length} stills attached &middot; ${videoCount} / ${animShots.length} videos uploaded in <code>projects/${escapeHtml(state.currentSlug)}/05_visuals/</code> ${previewHtml} ${auditHtml} ${fallbackHtml} ${syncHtml}`;

  const validShotIds = new Set(visuals.map((v) => v.shot_id || v.beat_id));
  for (const sid of Array.from(state.selectedShotIds)) {
    if (!validShotIds.has(sid)) state.selectedShotIds.delete(sid);
  }

  const filtered = visuals.filter((v) => {
    const hasStill = Boolean(v.still_file || (v.asset_type === "still" && v.uploaded_file));
    const hasVideo = Boolean(v.video_file || (v.asset_type === "video" && v.uploaded_file));
    if (state.visualFilter === "video") return v.asset_type === "video";
    if (state.visualFilter === "still") return v.asset_type === "still";
    if (state.visualFilter === "missing") return !hasStill || (v.asset_type === "video" && !hasVideo);
    if (state.visualFilter === "fallback") return isShotFallback(v, fallbackIdSet);
    return true;
  });

  const grid = document.getElementById("visuals-grid");
  grid.innerHTML = "";

  for (const v of filtered) {
    const shotLabel = v.shot_id || v.beat_id;
    const isChecked = state.selectedShotIds.has(shotLabel);
    const card = document.createElement("div");
    card.className = `visual-card${isChecked ? " selected" : ""}`;

    const holdLabel = v.hold_sec ?? v.duration_sec;
    const stillPrompt = v.still_prompt || v.prompt || "";
    const animPrompt = v.animate_prompt && v.animate_prompt !== "no" ? v.animate_prompt : null;
    const stillMediaUrl = v.still_url || (v.asset_type === "still" ? v.media_url : null);
    const videoMediaUrl = v.video_url || (v.asset_type === "video" ? v.media_url : null);
    const bust = Date.now();

    const stillPreviewHtml = stillMediaUrl
      ? `<img class="preview-media" src="${escapeAttr(stillMediaUrl)}?t=${bust}" alt="${escapeAttr(shotLabel)} still" />`
      : `<div class="muted-box">Waiting for Flow STILL image: <code>${escapeHtml(shotLabel)}_still.png</code></div>`;

    const videoSlotHtml =
      v.asset_type === "video"
        ? `
          <div style="margin-top:0.5rem;">
            ${
              videoMediaUrl
                ? `<video class="preview-media" controls src="${escapeAttr(videoMediaUrl)}?t=${bust}"></video>`
                : `<div class="muted-box">After STILL approval &rarr; upload Veo clip: <code>${escapeHtml(v.target_filename)}</code></div>`
            }
            <div class="dropzone dropzone-video">
              Approved &rarr; Drop Veo MP4/MOV for ${escapeHtml(shotLabel)} or click to upload
              <input type="file" class="hidden file-input-video" accept=".mp4,.mov,.webm" />
            </div>
          </div>`
        : "";

    const shortBadge = v.is_short_highlight ? `<span class="pill ok">SHORT</span>` : "";
    const fallbackBadge = isShotFallback(v, fallbackIdSet) ? `<span class="pill bad">FALLBACK</span>` : "";
    const typePill = animPrompt ? `<span class="pill warn">ANIMATE</span>` : `<span class="pill">STILL</span>`;

    card.innerHTML = `
      <div class="beat-head">
        <label class="shot-select-label">
          <input type="checkbox" class="chk-select-shot" data-shot-id="${escapeAttr(shotLabel)}" ${isChecked ? "checked" : ""} />
          <strong><code>${escapeHtml(shotLabel)}</code> | ${escapeHtml(v.motif || v.chapter)} | hold ${holdLabel}s</strong>
        </label>
        <div>${shortBadge} ${fallbackBadge} ${typePill}</div>
      </div>
      ${v.script_line ? `<div class="muted" style="margin-bottom:0.3rem;">"${escapeHtml(v.script_line)}"</div>` : ""}
      <div class="prompt-box"><strong>STILL:</strong> ${escapeHtml(stillPrompt)}</div>
      ${animPrompt ? `<div class="prompt-box" style="margin-top:0.35rem;"><strong>ANIMATE:</strong> ${escapeHtml(animPrompt)}</div>` : ""}
      <div class="inline-controls">
        <button class="btn btn-secondary btn-sm btn-copy-still" type="button">Copy Still</button>
        ${animPrompt ? `<button class="btn btn-secondary btn-sm btn-copy-motion" type="button">Copy Motion</button>` : ""}
        <button class="btn btn-secondary btn-sm btn-regen-shot" type="button">Regenerate</button>
        <label class="inline-label" style="font-size:0.78rem;">
          <input type="checkbox" class="chk-save-lib" /> Save to Brand Library
        </label>
      </div>
      ${stillPreviewHtml}
      <div class="dropzone dropzone-still">
        Drop STILL PNG/JPG for ${escapeHtml(shotLabel)} or click to upload
        <input type="file" class="hidden file-input-still" accept=".png,.jpg,.jpeg,.webp" />
      </div>
      ${videoSlotHtml}
    `;

    card.querySelector(".chk-select-shot").addEventListener("change", (e) => {
      if (e.target.checked) {
        state.selectedShotIds.add(shotLabel);
      } else {
        state.selectedShotIds.delete(shotLabel);
      }
      card.classList.toggle("selected", e.target.checked);
      updateVisualSelectionBar();
    });

    card.querySelector(".btn-regen-shot").addEventListener("click", async () => {
      if (!state.currentSlug) return;
      const note = document.getElementById("visuals-regen-note")?.value || "";
      await runRegenerateVisuals(state.currentSlug, [shotLabel], note);
    });

    card.querySelector(".btn-copy-still").addEventListener("click", async () => {
      await navigator.clipboard.writeText(stillPrompt);
      showBanner(`Copied STILL prompt for ${shotLabel}`, "success");
    });
    const motionBtn = card.querySelector(".btn-copy-motion");
    if (motionBtn && animPrompt) {
      motionBtn.addEventListener("click", async () => {
        await navigator.clipboard.writeText(animPrompt);
        showBanner(`Copied ANIMATE prompt for ${shotLabel}`, "success");
      });
    }

    const libChk = card.querySelector(".chk-save-lib");
    _bindDropzone(
      card.querySelector(".dropzone-still"),
      card.querySelector(".file-input-still"),
      (file) => uploadBeatVisual(v, file, libChk.checked, "still"),
    );
    const dzVideo = card.querySelector(".dropzone-video");
    const fiVideo = card.querySelector(".file-input-video");
    if (dzVideo && fiVideo) {
      _bindDropzone(dzVideo, fiVideo, (file) => uploadBeatVisual(v, file, libChk.checked, "video"));
    }

    grid.appendChild(card);
  }
  updateVisualSelectionBar();
}

async function uploadBeatVisual(visual, file, saveToLib, assetTypeOverride = null) {
  const effectiveType = assetTypeOverride || visual.asset_type;
  const form = new FormData();
  form.append("file", file);
  form.append("asset_type", effectiveType);
  form.append("save_to_library", String(saveToLib));
  form.append("tags", `${visual.beat_id.toLowerCase()}, ${effectiveType}`);
  form.append("description", visual.chapter);

  try {
    const res = await api(`/api/projects/${state.currentSlug}/visuals/${visual.beat_id}`, {
      method: "POST",
      body: form,
    });
    showBanner(`Uploaded ${res.filename}`, "success");
    await loadProjectDetail(state.currentSlug);
  } catch (err) {
    showBanner(`Upload failed: ${err.message}`, "error");
  }
}

document.getElementById("btn-visuals-gemini-web")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const theme = document.getElementById("visuals-theme-select")?.value || null;
  try {
    showBanner("Building Gemini Web visuals prompt...");
    const res = await api(`/api/projects/${encodeURIComponent(state.currentSlug)}/visuals/web-prompt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ theme }),
    });
    syncGeminiWebUrl(res.gemini_web_url);
    document.getElementById("gemini-visuals-prompt-text").value = res.prompt || "";
    document.getElementById("gemini-web-visuals-drawer")?.classList.remove("hidden");
    showBanner(`Gemini Web visuals prompt ready (${res.shot_count} shots). Copy and run it in Gemini Web.`, "success");
  } catch (err) {
    showBanner(`Visuals prompt export failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-copy-gemini-visuals-prompt")?.addEventListener("click", async () => {
  const text = document.getElementById("gemini-visuals-prompt-text")?.value || "";
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    showBanner("Copied Gemini Web visuals prompt to clipboard.", "success");
  } catch (err) {
    showBanner(`Copy failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-close-gemini-visuals-drawer")?.addEventListener("click", () => {
  document.getElementById("gemini-web-visuals-drawer")?.classList.add("hidden");
});

document.getElementById("btn-import-gemini-visuals")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const rawJson = document.getElementById("gemini-visuals-json-input")?.value?.trim() || "";
  if (!rawJson) {
    showBanner("Paste the Gemini Web visuals JSON response first.", "error");
    return;
  }
  const theme = document.getElementById("visuals-theme-select")?.value || null;
  try {
    showBanner("Validating & importing Gemini Web visual plan...");
    const res = await api(`/api/projects/${encodeURIComponent(state.currentSlug)}/visuals/web-import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ raw_json: rawJson, theme }),
    });
    document.getElementById("gemini-visuals-json-input").value = "";
    document.getElementById("gemini-web-visuals-drawer")?.classList.add("hidden");
    await loadProjectDetail(state.currentSlug);
    const total = res.audit?.total_shots ?? "?";
    const anim = res.audit?.animate_count ?? "?";
    showBanner(`Imported Gemini Web visual plan (${total} shots, ${anim} Veo hero clips).`, "success");
  } catch (err) {
    showBanner(`Visuals import failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-save-flow-url").addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const url = (document.getElementById("flow-project-url")?.value || "").trim();
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.currentSlug)}/flow-project`, {
      method: "PUT",
      body: JSON.stringify({ flow_project_url: url }),
    });
    state.currentProject.flow_project_url = res.flow_project_url;
    const openBtn = document.getElementById("btn-open-flow-project");
    if (openBtn) openBtn.href = res.flow_project_url || "https://flow.google.com/";
    showBanner("Saved Google Flow project URL.", "success");
  } catch (err) {
    showBanner(`Save failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-copy-still-prompts").addEventListener("click", async () => {
  const visuals = state.currentProject?.visuals || [];
  if (!visuals.length) return;
  const text = visuals
    .map((v) => `${v.shot_id || v.beat_id}: ${v.still_prompt || v.prompt || ""}`)
    .join("\n\n");
  try {
    await navigator.clipboard.writeText(text);
    showBanner(`Copied ${visuals.length} STILL-only Google Flow prompts to clipboard.`, "success");
  } catch (err) {
    showBanner(`Copy failed: ${err.message}`, "error");
  }
});

const bulkAttachBtn = document.getElementById("btn-bulk-attach-stills");
const bulkAttachInput = document.getElementById("input-bulk-attach-stills");
bulkAttachBtn.addEventListener("click", () => bulkAttachInput.click());
bulkAttachInput.addEventListener("change", async () => {
  if (!state.currentSlug || !bulkAttachInput.files.length) return;
  const form = new FormData();
  form.append("asset_type", "still");
  for (const f of bulkAttachInput.files) {
    form.append("files", f);
  }
  bulkAttachInput.value = "";
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.currentSlug)}/visuals/bulk-attach`, {
      method: "POST",
      body: form,
    });
    showBanner(`Attached ${res.attached_count} image(s) into 05_visuals/.`, "success");
    await loadProjectDetail(state.currentSlug);
  } catch (err) {
    showBanner(`Bulk attach failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-copy-all-prompts").addEventListener("click", async () => {
  const proj = state.currentProject;
  if (!proj) return;
  let text = proj.flow_shot_sheet || "";
  const isUncompiled = !text || Boolean(proj.flow_uncompiled);
  if (!text) {
    const lines = [
      `# Google Flow Shot Sheet — ${proj.script?.working_title || proj.slug} (UNCOMPILED PREVIEW)`,
      "",
      "- **LLM Planner Status:** UNCOMPILED PREVIEW (Deterministic placeholder — click 'Regenerate Visual Prompts' in Studio to run AI Visual Planner)",
      "",
    ];
    for (const v of proj.visuals || []) {
      const sid = v.shot_id || v.beat_id;
      const line = v.script_line || v.chapter || "";
      const motif = v.motif || "cutout";
      const hold = v.hold_sec ?? v.duration_sec ?? 8;
      lines.push(`${sid} | ${line} | ${motif} | hold ${hold}s`);
      lines.push(`STILL: ${v.still_prompt || v.prompt || ""}`);
      lines.push(`ANIMATE: ${v.animate_prompt || "no"}`);
      lines.push("");
    }
    text = lines.join("\n").trim();
  }
  const btn = document.getElementById("btn-copy-all-prompts");
  try {
    await navigator.clipboard.writeText(text);
    if (isUncompiled) {
      showBanner(
        "Copied UNCOMPILED deterministic preview (AI Visual Planner has NOT run yet). Click 'Regenerate Visual Prompts' first.",
        "error",
      );
    } else {
      showBanner(`Copied ${(proj.visuals || []).length} Google Flow shot prompts to clipboard.`, "success");
    }
    btn.textContent = "Copied!";
    setTimeout(() => {
      btn.textContent = "Copy All Shot Prompts";
    }, 1500);
  } catch (err) {
    showBanner(`Copy failed: ${err.message}`, "error");
  }
});

async function runRegenerateVisuals(slug, shotIds = null, instruction = "", opts = {}) {
  const modeVal = document.getElementById("visuals-planner-mode")?.value || "ai:auto";
  const [modeKind, modelRaw] = modeVal.split(":");
  const ai = opts.forceAi ? true : modeKind !== "deterministic";
  const strict_llm = modeKind === "ai_strict";
  const model = modelRaw && modelRaw !== "none" ? modelRaw : null;
  const theme = document.getElementById("visuals-theme-select")?.value || null;
  const targeted = Array.isArray(shotIds) && shotIds.length > 0 ? shotIds : null;
  const cleanNote = (instruction || "").trim() || null;

  try {
    const startMsg = targeted
      ? `Regenerating ${targeted.length} Google Flow shot(s) (${targeted.slice(0, 5).join(", ")}${targeted.length > 5 ? "..." : ""})...`
      : `Starting Google Flow visual prompt regeneration for ${slug}...`;
    showBanner(startMsg, "info", 5, false);
    const { job } = await api(`/api/projects/${encodeURIComponent(slug)}/visuals/regenerate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ai, strict_llm, model, theme, shot_ids: targeted, instruction: cleanNote }),
    });
    trackJob(job, async (finished) => {
      if (targeted) {
        for (const sid of targeted) state.selectedShotIds.delete(sid);
      }
      await loadProjectDetail(slug);
      const fallbacks = finished?.result?.llm_fallback_batches || [];
      if (fallbacks.length) {
        const ranges = fallbacks.map((f) => `${f.batch} (${f.shot_range})`).join(", ");
        showBanner(
          `WARNING: LLM visual planner fell back on batch(es) [${ranges}]. Review shot sheet before generating assets.`,
          "error",
        );
      } else if (targeted) {
        showBanner(`Regenerated ${targeted.length} Google Flow shot prompt(s).`, "success");
      } else {
        showBanner("Regenerated Google Flow visual prompts & checked Brand Asset Library.", "success");
      }
    });
  } catch (err) {
    showBanner(`Regenerate visual prompts failed: ${err.message}`, "error");
  }
}

document.getElementById("btn-select-visible-shots").addEventListener("click", () => {
  document.querySelectorAll("#visuals-grid .chk-select-shot").forEach((chk) => {
    const sid = chk.dataset.shotId;
    if (sid) state.selectedShotIds.add(sid);
  });
  renderVisuals(state.currentProject?.visuals || [], state.currentProject?.flow_audit || null);
});

document.getElementById("btn-select-fallback-shots").addEventListener("click", () => {
  for (const sid of getFallbackShotIds()) state.selectedShotIds.add(sid);
  renderVisuals(state.currentProject?.visuals || [], state.currentProject?.flow_audit || null);
});

document.getElementById("btn-clear-selected-shots").addEventListener("click", () => {
  state.selectedShotIds.clear();
  renderVisuals(state.currentProject?.visuals || [], state.currentProject?.flow_audit || null);
});

document.getElementById("btn-regenerate-selected-visuals").addEventListener("click", async () => {
  const slug = state.currentSlug || document.getElementById("project-select")?.value;
  const ids = Array.from(state.selectedShotIds);
  if (!slug || !ids.length) return;
  const note = document.getElementById("visuals-regen-note")?.value || "";
  await runRegenerateVisuals(slug, ids, note);
});

document.getElementById("btn-regenerate-fallback-shots").addEventListener("click", async () => {
  const slug = state.currentSlug || document.getElementById("project-select")?.value;
  const ids = getFallbackShotIds();
  if (!slug || !ids.length) return;
  const note = document.getElementById("visuals-regen-note")?.value || "";
  await runRegenerateVisuals(slug, ids, note, { forceAi: true });
});

document.getElementById("btn-regenerate-visuals").addEventListener("click", async () => {
  const slug = state.currentSlug || document.getElementById("project-select")?.value;
  if (!slug) {
    showBanner("No project selected.", "error");
    return;
  }
  if (state.currentProject?.flow_uncompiled) {
    await runRegenerateVisuals(slug);
    return;
  }

  const overlay = document.getElementById("modal-overlay");
  const titleEl = document.getElementById("modal-title");
  const bodyEl = document.getElementById("modal-body");
  titleEl.textContent = "Regenerate Visual Prompts?";
  bodyEl.innerHTML = `
    <p>Regenerate all Google Flow visual prompts for <code>${escapeHtml(slug)}</code> from the current script?</p>
    <p class="muted">This overwrites <code>flow_shots.json</code>, <code>flow_prompts.csv</code>, and <code>flow_shot_sheet.md</code>. Your uploaded still/video media files will be kept.</p>
    <div class="inline-controls" style="justify-content:flex-end; margin-top:1rem;">
      <button type="button" id="btn-vis-regen-cancel" class="btn btn-secondary">Cancel</button>
      <button type="button" id="btn-vis-regen-confirm" class="btn btn-primary">Confirm Regenerate</button>
    </div>
  `;
  overlay.classList.remove("hidden");

  document.getElementById("btn-vis-regen-cancel").addEventListener("click", () => {
    overlay.classList.add("hidden");
  });

  document.getElementById("btn-vis-regen-confirm").addEventListener("click", async () => {
    overlay.classList.add("hidden");
    await runRegenerateVisuals(slug);
  });
});

// ---------------- Assemble ----------------

function _formatRenderMeta(stageInfo) {
  if (!stageInfo || stageInfo.render_time_sec == null) return "";
  const sec = Number(stageInfo.render_time_sec);
  const tStr = sec >= 60 ? `${Math.floor(sec / 60)}m ${Math.round(sec % 60)}s` : `${sec.toFixed(1)}s`;
  const parts = [stageInfo.engine || null, stageInfo.quality || null].filter(Boolean);
  return `<p class="muted" style="font-size:0.85rem; margin-top:0.45rem;">Render time: <strong>${escapeHtml(tStr)}</strong>${parts.length ? ` (${escapeHtml(parts.join(" · "))})` : ""}</p>`;
}

function renderAssemble(proj) {
  const w16 = document.getElementById("video-16x9-wrap");
  const ts = Date.now();
  const metaHtml = _formatRenderMeta(proj.state?.stages?.assemble);
  if (w16) {
    w16.innerHTML = proj.media_urls?.final_16x9
      ? `<video controls src="${escapeAttr(proj.media_urls.final_16x9)}?t=${ts}"></video>${metaHtml}`
      : `<div class="muted-box">Not rendered yet.</div>`;
  }
}

async function runAssemble(previewPlaceholders, engine = null) {
  try {
    const payload = { preview_placeholders: previewPlaceholders, include_short: false };
    if (engine) payload.engine = engine;
    const fpsVal = Number(document.getElementById("sel-assemble-fps")?.value || 0);
    if (fpsVal > 0) payload.fps = fpsVal;
    const qualityVal = document.getElementById("sel-assemble-quality")?.value;
    if (qualityVal) payload.quality = qualityVal;
    payload.captions = Boolean(document.getElementById("chk-assemble-captions")?.checked ?? true);
    const { job } = await api(`/api/projects/${state.currentSlug}/assemble`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    trackJob(job, () => loadProjectDetail(state.currentSlug));
  } catch (err) {
    showBanner(`Assemble failed: ${err.message}`, "error");
  }
}

document.getElementById("btn-assemble-preview").addEventListener("click", () => runAssemble(true));
document.getElementById("btn-assemble-final").addEventListener("click", () => runAssemble(false, "ffmpeg"));
document.getElementById("btn-assemble-hyperframes").addEventListener("click", () => runAssemble(false, "hyperframes"));

// ---------------- Short Branch (~60s) ----------------

function renderShortBranch(proj) {
  const sb = proj.short_branch || {};
  const sc = sb.script;
  const statusEl = document.getElementById("short-branch-status");
  if (statusEl) {
    statusEl.innerHTML = sb.ready
      ? `<span class="pill ok">Short Branch Active</span> Main Assemble &amp; HyperFrames now use this standalone ~60s Short automatically.`
      : `Optional standalone ~60s branch (when generated + voiced, Assemble automatically prefers this over slicing highlights).`;
  }

  const metaBox = document.getElementById("short-script-meta-box");
  const beatsList = document.getElementById("short-beats-list");
  if (!sc) {
    metaBox.textContent = "No standalone Short script yet. Click 'Summarize 8m -> Short Script' to distill the 8-minute essay.";
    beatsList.innerHTML = "";
  } else {
    const aud = sb.audit || {};
    const warnHtml = (aud.warnings || []).length
      ? ` <span class="pill warn">${escapeHtml(aud.warnings[0])}</span>`
      : ` <span class="pill ok">Pacing OK</span>`;
    metaBox.innerHTML = `
      <div><strong>${escapeHtml(sc.short_title || "")}</strong> — ${sc.word_count || 0} words (~${Number(sc.estimated_duration_sec || 0).toFixed(1)}s @ 145 WPM)${warnHtml}</div>
      <div class="muted" style="margin-top:0.25rem;">Angle: ${escapeHtml(sc.hook_angle || "")} &middot; Hashtags: ${escapeHtml((sc.hashtags || []).join(" "))}</div>
    `;
    beatsList.innerHTML = (sc.beats || [])
      .map(
        (b, i) => `
      <div class="beat-card" data-short-beat-idx="${i}">
        <div class="beat-head">
          <strong>${escapeHtml(b.beat_id)}</strong>
          <span class="pill">${escapeHtml(b.role)}</span>
          ${b.source_beat_id ? `<span class="pill warn">from ${escapeHtml(b.source_beat_id)}</span>` : ""}
          <span class="muted">${b.word_count || 0}w &middot; ~${Number(b.duration_est_sec || 0).toFixed(1)}s</span>
        </div>
        <textarea class="short-beat-narration" rows="2">${escapeHtml(b.narration || "")}</textarea>
        <div class="form-row" style="margin-top:0.35rem;">
          <label>On-Screen Overlay <input class="short-beat-overlay" type="text" value="${escapeAttr(b.on_screen_text || "")}" /></label>
          <label>Visual Cue <input class="short-beat-cue" type="text" value="${escapeAttr(b.visual_cue || "")}" /></label>
        </div>
      </div>`
      )
      .join("");
  }

  const ttsBox = document.getElementById("short-tts-player-box");
  if (sb.media_urls?.short_narration_wav) {
    const t = sb.timings || {};
    ttsBox.classList.remove("hidden");
    document.getElementById("short-tts-info").textContent = `${t.total_duration_sec || "?"}s via ${t.provider || "tts"} (${t.voice || ""})`;
    const audioEl = document.getElementById("short-tts-audio");
    audioEl.src = `${sb.media_urls.short_narration_wav}?t=${Date.now()}`;
  } else {
    ttsBox.classList.add("hidden");
  }

  _renderBGMControl("short-bgm", sb.bgm || {});

  const vThemeEl = document.getElementById("short-visuals-theme");
  if (vThemeEl && sb.theme) vThemeEl.value = sb.theme;

  const visGrid = document.getElementById("short-visuals-grid");
  const visuals = sb.visuals || [];
  if (!visuals.length) {
    visGrid.innerHTML = `<div class="muted-box">Compile Short Visuals after generating the Short script to get v4 Vox \`SH01..\` prompts &amp; main-asset reuse links.</div>`;
  } else {
    visGrid.innerHTML = visuals
      .map((sh) => {
        const mediaHtml = sh.media_url
          ? sh.media_url.endsWith(".mp4") || sh.media_url.endsWith(".mov") || sh.media_url.endsWith(".webm")
            ? `<video class="preview-media" controls src="${escapeAttr(sh.media_url)}?t=${Date.now()}"></video>`
            : `<img class="preview-media" src="${escapeAttr(sh.media_url)}?t=${Date.now()}" alt="${escapeAttr(sh.shot_id)}" />`
          : `<div class="muted-box" style="padding:0.75rem;">No asset yet (${escapeHtml(sh.target_filename || "")})</div>`;
        const srcBadge =
          sh.asset_source === "short"
            ? `<span class="pill ok">Short Uploaded</span>`
            : String(sh.asset_source || "").startsWith("reused:")
            ? `<span class="pill ok">Reusing ${escapeHtml(sh.reuse_main_shot_id || "")}</span>`
            : sh.reuse_main_shot_id
            ? `<span class="pill warn">Can reuse ${escapeHtml(sh.reuse_main_shot_id)}</span>`
            : `<span class="pill warn">Pending Upload</span>`;
        return `
        <div class="visual-card">
          <div class="visual-head">
            <strong>${escapeHtml(sh.shot_id)} (${escapeHtml(sh.beat_id)})</strong>
            <span class="pill">${escapeHtml(sh.asset_type)} &middot; ${Number(sh.duration_sec || 0).toFixed(1)}s</span>
            ${srcBadge}
          </div>
          ${mediaHtml}
          <div class="muted" style="font-size:0.82rem; margin:0.35rem 0;">${escapeHtml(sh.script_line || "")}</div>
          <div class="prompt-box" style="font-size:0.78rem;"><strong>STILL:</strong> ${escapeHtml(sh.still_prompt || "")}</div>
          ${sh.animate_prompt && sh.animate_prompt !== "no" ? `<div class="prompt-box" style="font-size:0.78rem; margin-top:0.25rem;"><strong>ANIMATE:</strong> ${escapeHtml(sh.animate_prompt)}</div>` : ""}
          <div class="inline-controls" style="margin-top:0.45rem;">
            <button type="button" class="btn btn-secondary btn-sm btn-short-copy" data-prompt="${escapeAttr(sh.still_prompt || "")}">Copy STILL</button>
            <label class="btn btn-secondary btn-sm" style="cursor:pointer;">
              Upload ${escapeHtml(sh.asset_type)}
              <input type="file" class="hidden input-short-shot-upload" data-shot-id="${escapeAttr(sh.shot_id)}" data-asset-type="${escapeAttr(sh.asset_type)}" accept="${sh.asset_type === "video" ? ".mp4,.mov,.webm" : ".png,.jpg,.jpeg,.webp"}" />
            </label>
          </div>
        </div>`;
      })
      .join("");

    visGrid.querySelectorAll(".btn-short-copy").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await navigator.clipboard.writeText(btn.dataset.prompt || "");
        showBanner("Copied Short STILL prompt.", "success");
      });
    });

    visGrid.querySelectorAll(".input-short-shot-upload").forEach((inp) => {
      inp.addEventListener("change", async () => {
        if (!inp.files?.length) return;
        const form = new FormData();
        form.append("file", inp.files[0]);
        form.append("asset_type", inp.dataset.assetType || "still");
        try {
          await api(`/api/projects/${state.currentSlug}/short/visuals/${inp.dataset.shotId}`, {
            method: "POST",
            body: form,
          });
          showBanner(`Uploaded ${inp.dataset.shotId}`, "success");
          await loadProjectDetail(state.currentSlug);
        } catch (err) {
          showBanner(`Short upload failed: ${err.message}`, "error");
        }
      });
    });
  }

  const vidWrap = document.getElementById("short-video-wrap");
  const shortMetaHtml = _formatRenderMeta(proj.state?.stages?.short_assemble);
  if (sb.media_urls?.short_9x16) {
    vidWrap.innerHTML = `<video controls style="max-height:460px;" src="${escapeAttr(sb.media_urls.short_9x16)}?t=${Date.now()}"></video>${shortMetaHtml}`;
  } else {
    vidWrap.innerHTML = `<div class="muted-box">Short branch 9:16 video not rendered yet.</div>`;
  }
}

document.getElementById("btn-short-gen-script")?.addEventListener("click", async () => {
  try {
    const payload = {
      target_duration_sec: Number(document.getElementById("short-target-sec")?.value || 55),
      angle: document.getElementById("short-angle")?.value || "",
      ai: Boolean(document.getElementById("short-script-ai")?.checked ?? true),
    };
    const { job } = await api(`/api/projects/${state.currentSlug}/short/script`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    trackJob(job, () => loadProjectDetail(state.currentSlug));
  } catch (err) {
    showBanner(`Short script generation failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-short-save-script")?.addEventListener("click", async () => {
  const sc = state.currentProject?.short_branch?.script;
  if (!sc) return;
  const updated = structuredClone(sc);
  document.querySelectorAll("#short-beats-list .beat-card").forEach((card) => {
    const idx = Number(card.dataset.shortBeatIdx);
    const beat = updated.beats[idx];
    if (!beat) return;
    beat.narration = card.querySelector(".short-beat-narration")?.value ?? beat.narration;
    beat.on_screen_text = card.querySelector(".short-beat-overlay")?.value ?? beat.on_screen_text;
    beat.visual_cue = card.querySelector(".short-beat-cue")?.value ?? beat.visual_cue;
  });
  try {
    await api(`/api/projects/${state.currentSlug}/short/script`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updated),
    });
    showBanner("Saved Short script edits.", "success");
    await loadProjectDetail(state.currentSlug);
  } catch (err) {
    showBanner(`Save Short script failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-short-gen-tts")?.addEventListener("click", async () => {
  try {
    const payload = {
      provider: document.getElementById("short-tts-provider")?.value || "gemini",
      voice: document.getElementById("short-tts-voice")?.value?.trim() || null,
    };
    const { job } = await api(`/api/projects/${state.currentSlug}/short/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    trackJob(job, () => loadProjectDetail(state.currentSlug));
  } catch (err) {
    showBanner(`Short TTS failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-short-upload-bgm")?.addEventListener("click", () => {
  const inp = document.getElementById("input-short-bgm-upload");
  if (inp) {
    inp.value = "";
    inp.click();
  }
});
document.getElementById("input-short-bgm-upload")?.addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (file) _runBGMUpload("short", file);
});
document.getElementById("btn-short-del-bgm")?.addEventListener("click", () => _runBGMDelete("short"));

document.getElementById("btn-short-gen-visuals")?.addEventListener("click", async () => {
  try {
    const payload = {
      theme: document.getElementById("short-visuals-theme")?.value || null,
      ai: Boolean(document.getElementById("short-visuals-ai")?.checked ?? true),
    };
    const { job } = await api(`/api/projects/${state.currentSlug}/short/visuals/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    trackJob(job, () => loadProjectDetail(state.currentSlug));
  } catch (err) {
    showBanner(`Short visual compilation failed: ${err.message}`, "error");
  }
});

async function runShortAssemble(previewPlaceholders, engine = "ffmpeg") {
  try {
    const payload = {
      preview_placeholders: previewPlaceholders,
      engine,
      captions: Boolean(document.getElementById("short-assemble-captions")?.checked ?? true),
      fps: Number(document.getElementById("short-assemble-fps")?.value || 24),
      quality: document.getElementById("short-assemble-quality")?.value || "standard",
      mirror_to_main_render: true,
    };
    const { job } = await api(`/api/projects/${state.currentSlug}/short/assemble`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    trackJob(job, () => loadProjectDetail(state.currentSlug));
  } catch (err) {
    showBanner(`Short assemble failed: ${err.message}`, "error");
  }
}

document.getElementById("btn-short-assemble-preview")?.addEventListener("click", () => runShortAssemble(true, "ffmpeg"));
document.getElementById("btn-short-assemble-ffmpeg")?.addEventListener("click", () => runShortAssemble(false, "ffmpeg"));
document.getElementById("btn-short-assemble-hf")?.addEventListener("click", () => runShortAssemble(false, "hyperframes"));

// ---------------- Publish ----------------

function renderPublish(proj) {
  const videosWrap = document.getElementById("publish-videos-wrap");
  if (videosWrap) {
    const slug = proj.slug || state.currentSlug || "video";
    const ts = Date.now();
    const longUrl = proj.media_urls?.final_16x9 || null;
    const longSrtUrl = proj.media_urls?.subtitles_srt || null;
    const shortUrl = proj.short_branch?.media_urls?.short_9x16 || proj.media_urls?.short_9x16 || null;
    const shortSrtUrl = proj.short_branch?.media_urls?.short_subtitles_srt || null;
    const hasMainScript = Boolean(proj.script);
    const hasShortScript = Boolean(proj.short_branch?.script);
    videosWrap.innerHTML = `
      <div class="video-card">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.5rem; flex-wrap:wrap;">
          <h3 style="margin:0;">Long Video (16:9)</h3>
          <div class="inline-controls">
            ${longUrl ? `<a id="btn-download-long" class="btn btn-primary btn-sm" href="${escapeAttr(longUrl)}" download="${escapeAttr(slug)}_16x9.mp4">Download Long (.mp4)</a>` : ""}
            ${hasMainScript ? `<a id="btn-download-clean-script" class="btn btn-secondary btn-sm" href="/api/projects/${encodeURIComponent(slug)}/subtitles/clean?branch=main" download="${escapeAttr(slug)}_english_us_subtitles.txt">Download Clean Script (.txt · EN-US)</a>` : ""}
            ${longSrtUrl ? `<a id="btn-download-long-srt" class="btn btn-secondary btn-sm" href="${escapeAttr(longSrtUrl)}" download="${escapeAttr(slug)}.srt">Download (.srt)</a>` : ""}
          </div>
        </div>
        ${longUrl
          ? `<video controls src="${escapeAttr(longUrl)}?t=${ts}"></video>`
          : `<div class="muted-box">Not rendered yet.</div>`}
      </div>
      <div class="video-card">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.5rem; flex-wrap:wrap;">
          <h3 style="margin:0;">Short Video (9:16)</h3>
          <div class="inline-controls">
            ${shortUrl ? `<a id="btn-download-short" class="btn btn-primary btn-sm" href="${escapeAttr(shortUrl)}" download="${escapeAttr(slug)}_short_9x16.mp4">Download Short (.mp4)</a>` : ""}
            ${hasShortScript ? `<a id="btn-download-short-clean-script" class="btn btn-secondary btn-sm" href="/api/projects/${encodeURIComponent(slug)}/subtitles/clean?branch=short" download="${escapeAttr(slug)}_short_english_us_subtitles.txt">Download Clean Script (.txt)</a>` : ""}
            ${shortSrtUrl ? `<a id="btn-download-short-srt" class="btn btn-secondary btn-sm" href="${escapeAttr(shortSrtUrl)}" download="${escapeAttr(slug)}_short.srt">Download (.srt)</a>` : ""}
          </div>
        </div>
        ${shortUrl
          ? `<video controls style="max-height:360px;" src="${escapeAttr(shortUrl)}?t=${ts}"></video>`
          : `<div class="muted-box">Not rendered yet.</div>`}
      </div>
    `;
  }

  const box = document.getElementById("publish-output");
  if (!proj.metadata) {
    box.innerHTML = "Run <strong>Generate Metadata (Dry Run)</strong> to build SEO title, chapter timestamps, citations, and Short metadata.";
    return;
  }
  const m = proj.metadata;
  const pub = proj.publish_result;
  const thumbPrompt = (m.thumbnail_prompt || "").trim();
  const thumbMode = m.thumbnail_mode || "text_free";
  const thumbHook = (m.thumbnail_hook || "").trim();
  const shortThumbPrompt = (m.short_thumbnail_prompt || "").trim();
  const shortThumbHook = (m.short_thumbnail_hook || "").trim();
  const hashtagList = (m.tags || [])
    .map((t) => String(t || "").trim().toLowerCase().replace(/^#+/, "").replace(/[^a-z0-9]+/g, ""))
    .filter(Boolean)
    .map((t) => `#${t}`);
  const tagsStr = hashtagList.join(" ");
  box.innerHTML = `
    <div><strong>YouTube Title:</strong> ${escapeHtml(m.title)}</div>
    <div><strong>Short Title:</strong> ${escapeHtml(m.short_title)}</div>
    <div style="margin:0.65rem 0;">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.35rem; flex-wrap:wrap;">
        <strong>Tags:</strong>
        ${tagsStr ? `<button type="button" id="btn-copy-publish-tags" class="btn btn-secondary btn-sm">Copy Tags (#hashtags)</button>` : ""}
      </div>
      <div>${hashtagList.map((t) => `<span class="pill">${escapeHtml(t)}</span>`).join(" ")}</div>
    </div>
    <div style="margin:0.75rem 0;">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.35rem; flex-wrap:wrap;">
        <div style="display:flex; align-items:center; gap:0.45rem; flex-wrap:wrap;">
          <strong>YouTube Thumbnail Visual Prompt (16:9):</strong>
          <span class="pill">${escapeHtml(thumbMode)}</span>
          ${thumbHook ? `<span class="pill warn">Hook: ${escapeHtml(thumbHook)}</span>` : ""}
        </div>
        ${thumbPrompt ? `<button type="button" id="btn-copy-thumb-prompt" class="btn btn-secondary btn-sm">Copy Thumbnail Prompt</button>` : ""}
      </div>
      ${thumbPrompt
        ? `<pre id="publish-thumb-prompt" class="readme-pre" style="margin:0;">${escapeHtml(thumbPrompt)}</pre>`
        : `<div class="muted" style="font-size:0.85rem;">Not generated yet — click <strong>Generate Metadata (Dry Run)</strong> to create a thumbnail prompt.</div>`}
    </div>
    <div style="margin:0.75rem 0;">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.35rem; flex-wrap:wrap;">
        <div style="display:flex; align-items:center; gap:0.45rem; flex-wrap:wrap;">
          <strong>YouTube Short Thumbnail Visual Prompt (9:16 Provocative Cover):</strong>
          <span class="pill">${escapeHtml(thumbMode)}</span>
          ${shortThumbHook ? `<span class="pill warn">Hook: ${escapeHtml(shortThumbHook)}</span>` : ""}
        </div>
        ${shortThumbPrompt ? `<button type="button" id="btn-copy-short-thumb-prompt" class="btn btn-secondary btn-sm">Copy Short Thumbnail Prompt</button>` : ""}
      </div>
      ${shortThumbPrompt
        ? `<pre id="publish-short-thumb-prompt" class="readme-pre" style="margin:0;">${escapeHtml(shortThumbPrompt)}</pre>`
        : `<div class="muted" style="font-size:0.85rem;">Not generated yet — click <strong>Generate Metadata (Dry Run)</strong> to create a Short thumbnail prompt.</div>`}
    </div>
    <div style="margin:0.75rem 0;">
      <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.35rem; flex-wrap:wrap;">
        <strong>YouTube Description:</strong>
        <button type="button" id="btn-copy-publish-desc" class="btn btn-secondary btn-sm">Copy Description</button>
      </div>
      <pre class="readme-pre" style="margin:0; white-space:pre-wrap;">${escapeHtml(m.description)}</pre>
    </div>
    ${pub ? `<div class="pill ok">Uploaded: ${escapeHtml(pub.main_url || "")} | ${escapeHtml(pub.short_url || "")}</div>` : ""}
  `;
  document.getElementById("btn-copy-publish-tags")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(tagsStr);
      showBanner("Copied YouTube hashtags to clipboard.", "success");
    } catch (err) {
      showBanner(`Copy failed: ${err.message}`, "error");
    }
  });
  document.getElementById("btn-copy-thumb-prompt")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(thumbPrompt);
      showBanner("Copied YouTube Thumbnail prompt to clipboard.", "success");
    } catch (err) {
      showBanner(`Copy failed: ${err.message}`, "error");
    }
  });
  document.getElementById("btn-copy-short-thumb-prompt")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(shortThumbPrompt);
      showBanner("Copied YouTube Short Thumbnail prompt to clipboard.", "success");
    } catch (err) {
      showBanner(`Copy failed: ${err.message}`, "error");
    }
  });
  document.getElementById("btn-copy-publish-desc")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(m.description || "");
      showBanner("Copied YouTube description to clipboard.", "success");
    } catch (err) {
      showBanner(`Copy failed: ${err.message}`, "error");
    }
  });
}

async function runPublish(dryRun) {
  try {
    const thumbnailMode = document.getElementById("sel-publish-thumb-mode")?.value || "baked_text";
    const { job } = await api(`/api/projects/${state.currentSlug}/publish`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dry_run: dryRun, privacy: "private", thumbnail_mode: thumbnailMode }),
    });
    trackJob(job, () => loadProjectDetail(state.currentSlug));
  } catch (err) {
    showBanner(`Publish failed: ${err.message}`, "error");
  }
}

document.getElementById("btn-publish-dry").addEventListener("click", () => runPublish(true));
document.getElementById("btn-publish-upload").addEventListener("click", () => runPublish(false));

// ---------------- Brand Studio ----------------

async function loadBrand() {
  const data = await api("/api/brand");
  document.getElementById("brand-style-editor").value = data.style_bible_yaml;
  document.getElementById("brand-guide-editor").value = data.channel_guide_md;
  document.getElementById("brand-ingredients-readme").textContent = data.ingredients_readme;

  const grid = document.getElementById("brand-assets-grid");
  grid.innerHTML = "";
  if (!(data.asset_library || []).length) {
    grid.innerHTML = `<div class="muted-box">No reusable Flow assets registered yet.</div>`;
    return;
  }
  for (const a of data.asset_library) {
    const tile = document.createElement("div");
    tile.className = "asset-tile";
    const url = `/api/brand/assets/${encodeURIComponent(a.filename)}`;
    const media = a.asset_type === "video"
      ? `<video class="preview-media" controls src="${url}"></video>`
      : `<img class="preview-media" src="${url}" alt="${escapeAttr(a.filename)}" />`;
    tile.innerHTML = `
      ${media}
      <div><strong>${escapeHtml(a.filename)}</strong></div>
      <div class="muted">${escapeHtml(a.description || "")}</div>
      <div>${(a.tags || []).map((t) => `<span class="pill warn">${escapeHtml(t)}</span>`).join(" ")}</div>
    `;
    grid.appendChild(tile);
  }
}

document.getElementById("btn-save-style").addEventListener("click", async () => {
  try {
    await api("/api/brand/style-bible", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: document.getElementById("brand-style-editor").value }),
    });
    showBanner("Saved style_bible.yaml", "success");
  } catch (err) {
    showBanner(`Save failed: ${err.message}`, "error");
  }
});

document.getElementById("btn-save-guide").addEventListener("click", async () => {
  try {
    await api("/api/brand/channel-guide", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: document.getElementById("brand-guide-editor").value }),
    });
    showBanner("Saved channel_guide.md", "success");
  } catch (err) {
    showBanner(`Save failed: ${err.message}`, "error");
  }
});

document.getElementById("brand-asset-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileEl = document.getElementById("brand-asset-file");
  if (!fileEl.files.length) return;
  const form = new FormData();
  form.append("file", fileEl.files[0]);
  form.append("tags", document.getElementById("brand-asset-tags").value);
  form.append("description", document.getElementById("brand-asset-desc").value);
  try {
    await api("/api/brand/assets", { method: "POST", body: form });
    fileEl.value = "";
    document.getElementById("brand-asset-tags").value = "";
    document.getElementById("brand-asset-desc").value = "";
    showBanner("Added asset to Brand Library.", "success");
    await loadBrand();
  } catch (err) {
    showBanner(`Asset upload failed: ${err.message}`, "error");
  }
});

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function escapeAttr(s) {
  return escapeHtml(s);
}

// Initial load
loadHealth().catch(console.error);
loadBankFacets().catch(console.error);
loadBank(1).catch(console.error);
loadProjects().catch(console.error);
resumeActiveJob().catch(console.error);

// ---------------- Vox Studio ----------------
let _voxPollTimer = null;
let _voxLatestMissing = [];

async function loadVoxStudio(slug = state.currentSlug) {
  if (!slug) return;
  try {
    const data = await api(`/api/vox/${encodeURIComponent(slug)}/status`);
    renderVoxStudio(data);
  } catch (err) {
    console.warn("Vox Studio status unavailable:", err);
  }
}

function _voxPillClass(status) {
  const s = String(status || "MISSING").toLowerCase();
  if (s === "pass") return "pass";
  if (s === "stale" || s === "running") return s;
  if (s === "fail") return "fail";
  return "missing";
}

function renderVoxStudio(data) {
  const steps = data.steps || {};
  const activeJob = data.active_job;
  const isRunning = activeJob && (activeJob.status === "running" || activeJob.status === "queued");

  const stepDefs = [
    ["1. Narration", steps.narration?.status || "MISSING"],
    ["2. Word Align", isRunning && activeJob.kind === "vox_word_align" ? "RUNNING" : (steps.word_align?.status || "MISSING")],
    ["3. Choreograph", isRunning && activeJob.kind === "vox_choreograph" ? "RUNNING" : (steps.choreograph?.status || "MISSING")],
    ["4. Assets & Cutouts", isRunning && activeJob.kind === "vox_prep_cutouts" ? "RUNNING" : (steps.assets?.status || "MISSING")],
    ["5. Render Vox", isRunning && activeJob.kind === "vox_assemble" ? "RUNNING" : (steps.render?.status || "MISSING")],
  ];

  const stepper = document.getElementById("vox-stepper");
  if (stepper) {
    stepper.innerHTML = stepDefs
      .map(([lbl, st]) => `<div class="vox-step-card"><span>${escapeHtml(lbl)}</span><span class="vox-pill ${_voxPillClass(st)}">${escapeHtml(st)}</span></div>`)
      .join("");
  }

  // Enforce strict prerequisite button states
  const btnWa = document.getElementById("btn-vox-word-align");
  const btnCh = document.getElementById("btn-vox-choreograph");
  const btnPc = document.getElementById("btn-vox-cutouts");
  const btnRnd = document.getElementById("btn-vox-render");
  const allowMissing = Boolean(document.getElementById("vox-allow-missing")?.checked);

  if (btnWa) {
    btnWa.disabled = !steps.narration?.ok || isRunning;
    btnWa.title = steps.narration?.ok ? "Run faster-whisper word alignment" : "Requires 04_audio/narration.wav";
  }
  if (btnCh) {
    btnCh.disabled = !steps.word_align?.ok || isRunning;
    btnCh.title = steps.word_align?.ok ? "Generate choreography.json + asset_checklist.md" : "Requires fresh word_timestamps.json";
  }
  const uncutCount = (steps.assets?.uncut_raw_files || []).length;
  if (btnPc) {
    btnPc.disabled = isRunning;
    btnPc.textContent = `4. Run Cutouts (${uncutCount} uncut)`;
  }
  if (btnRnd) {
    const canRender = (data.ready_to_render || allowMissing) && steps.choreograph?.ok && !isRunning;
    btnRnd.disabled = !canRender;
    btnRnd.title = canRender ? "Render 16:9 Vox Master MP4" : "All pre-flight gates must pass (or enable Allow Missing)";
  }

  // Uncut badge & Missing-only asset list
  const uncutBadge = document.getElementById("vox-uncut-badge");
  if (uncutBadge) uncutBadge.textContent = `${uncutCount} uncut in props_raw`;

  const missing = steps.assets?.missing || [];
  _voxLatestMissing = missing;
  const btnCopyAll = document.getElementById("btn-vox-copy-all-prompts");
  if (btnCopyAll) btnCopyAll.disabled = missing.length === 0;
  const missSummary = document.getElementById("vox-missing-summary");
  if (missSummary) {
    missSummary.textContent = missing.length === 0
      ? "All required assets are ready on disk."
      : `${missing.length} missing asset(s) needed for full render.`;
  }

  const missWrap = document.getElementById("vox-missing-list");
  if (missWrap) {
    if (missing.length === 0) {
      missWrap.innerHTML = `<div class="muted-box">All ready &mdash; nothing to generate.</div>`;
    } else {
      const grouped = {};
      for (const item of missing) {
        (grouped[item.bucket] = grouped[item.bucket] || []).push(item);
      }
      missWrap.innerHTML = Object.entries(grouped)
        .map(([bucket, items]) => `
          <div class="vox-bucket-group">
            <div class="vox-bucket-title">${escapeHtml(bucket)} (${escapeHtml(items[0].dest_dir)})</div>
            ${items.map((it, idx) => `
              <div class="vox-asset-card">
                <div class="vox-asset-meta">
                  <strong><code>${escapeHtml(it.filename)}</code></strong>
                  <span class="pill ${it.needs_cutout ? "warn" : "ok"}" style="margin-left:0.4rem;">
                    ${it.needs_cutout ? "Cutout (rembg)" : "Keep Uncut"}
                  </span>
                  <div class="vox-asset-prompt">${escapeHtml(it.prompt || "")}</div>
                </div>
                <div class="inline-controls">
                  <button class="btn btn-secondary btn-sm vox-copy-prompt-btn" data-prompt="${escapeHtml(it.prompt || "")}" type="button">Copy Flow Prompt</button>
                  <label class="btn btn-primary btn-sm" style="cursor:pointer; margin:0;">
                    Upload File
                    <input type="file" class="hidden vox-upload-input" data-bucket="${escapeHtml(it.bucket)}" data-target="${escapeHtml(it.filename)}" />
                  </label>
                </div>
              </div>
            `).join("")}
          </div>
        `).join("");

      missWrap.querySelectorAll(".vox-copy-prompt-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const text = btn.getAttribute("data-prompt") || "";
          await navigator.clipboard.writeText(text);
          showBanner("Copied Flow prompt to clipboard.", "ok");
        });
      });
      missWrap.querySelectorAll(".vox-upload-input").forEach((inp) => {
        inp.addEventListener("change", async (e) => {
          const file = e.target.files?.[0];
          if (!file) return;
          await uploadVoxAsset(inp.getAttribute("data-bucket"), inp.getAttribute("data-target"), file);
        });
      });
    }
  }

  // Uncut gallery (props_raw) & Cutouts gallery (props_cut)
  const uncutItems = steps.assets?.uncut_raw_items || [];
  const uncutSec = document.getElementById("vox-uncut-section");
  const uncutCnt = document.getElementById("vox-uncut-count");
  const uncutGal = document.getElementById("vox-uncut-gallery");
  if (uncutCnt) uncutCnt.textContent = String(uncutItems.length);
  if (uncutSec && uncutGal) {
    if (uncutItems.length > 0) {
      uncutSec.classList.remove("hidden");
      uncutGal.innerHTML = uncutItems.map((it) => `
        <div class="vox-thumb-card">
          <div class="vox-thumb-img-wrap"><img src="${escapeHtml(it.url)}" alt="${escapeHtml(it.filename)}" loading="lazy" /></div>
          <div class="vox-thumb-name">${escapeHtml(it.filename)}</div>
        </div>
      `).join("");
    } else {
      uncutSec.classList.add("hidden");
      uncutGal.innerHTML = "";
    }
  }

  const cutItems = steps.assets?.cut_items || [];
  const cutCnt = document.getElementById("vox-cut-count");
  const cutGal = document.getElementById("vox-cut-gallery");
  const cutDet = document.getElementById("vox-cut-details");
  if (cutCnt) cutCnt.textContent = String(cutItems.length);
  if (cutGal) {
    cutGal.innerHTML = cutItems.map((it) => `
      <div class="vox-thumb-card" data-cut-card="${escapeHtml(it.filename)}">
        <div class="vox-thumb-img-wrap"><img src="${escapeHtml(it.url)}" alt="${escapeHtml(it.filename)}" loading="lazy" /></div>
        <div class="vox-thumb-name">${escapeHtml(it.filename)}</div>
        <div class="vox-thumb-actions">
          <select class="vox-recut-mode" title="Cutout mode">
            <option value="auto" selected>Auto</option>
            <option value="border_only">Border-only</option>
          </select>
          <button class="btn btn-secondary btn-sm vox-recut-btn" data-filename="${escapeHtml(it.filename)}" type="button">Re-cut</button>
        </div>
      </div>
    `).join("");

    cutGal.querySelectorAll(".vox-recut-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const card = btn.closest(".vox-thumb-card");
        const mode = card?.querySelector(".vox-recut-mode")?.value || "auto";
        const filename = btn.getAttribute("data-filename");
        const imgEl = card?.querySelector("img");
        if (!filename || !state.currentSlug) return;
        btn.disabled = true;
        const origLabel = btn.textContent;
        btn.textContent = "Re-cutting...";
        try {
          const res = await api(`/api/vox/${encodeURIComponent(state.currentSlug)}/props/recut`, {
            method: "POST",
            body: JSON.stringify({ filename, mode }),
          });
          if (imgEl) {
            const base = (imgEl.getAttribute("src") || "").split("?")[0];
            imgEl.src = `${base}?t=${Date.now()}`;
          }
          const logBox = document.getElementById("vox-log-box");
          if (logBox) {
            logBox.classList.remove("hidden");
            const line = `[Re-cut] ${res.filename}: ${res.method} (${res.elapsed_sec}s, ${res.width}x${res.height})`;
            logBox.textContent = logBox.textContent ? `${logBox.textContent}\n${line}` : line;
          }
          showBanner(`Re-cut ${res.filename} via ${res.method} (${res.elapsed_sec}s)`, "ok");
        } catch (err) {
          showBanner(`Re-cut failed: ${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = origLabel;
        }
      });
    });
  }
  if (cutDet && uncutItems.length === 0 && cutItems.length > 0) {
    cutDet.open = true;
  }

  // Available [OK] list
  const avail = steps.assets?.available || [];
  const availCnt = document.getElementById("vox-avail-count");
  const availList = document.getElementById("vox-available-list");
  if (availCnt) availCnt.textContent = String(avail.length);
  if (availList) {
    availList.innerHTML = avail
      .map((a) => `<span class="pill ok">[OK] ${escapeHtml(a.filename)}</span>`)
      .join("");
  }

  // VoxConfig fields
  const cfg = data.config || {};
  const ovBadge = document.getElementById("vox-override-badge");
  if (ovBadge) ovBadge.textContent = data.has_override ? "Episode Override Active" : "Brand Defaults";
  const setVal = (id, val) => { const el = document.getElementById(id); if (el) el.value = val ?? ""; };
  setVal("vc-bgm_base_db", cfg.audio?.bgm_base_db);
  setVal("vc-sfx_boost", cfg.audio?.sfx_boost);
  setVal("vc-sidechain_ratio", cfg.audio?.sidechain_ratio);
  setVal("vc-shake_px", cfg.motion?.shake_px);
  const chkShake = document.getElementById("vc-shake_climax_only");
  if (chkShake) chkShake.checked = Boolean(cfg.motion?.shake_climax_only);
  setVal("vc-boil_fps", cfg.motion?.boil_fps);
  setVal("vc-drift_scale_max", cfg.motion?.drift_scale_max);
  setVal("vc-crimson_overscan", cfg.visuals?.crimson_overscan);
  setVal("vc-prop_viewport_height_pct", cfg.visuals?.prop_viewport_height_pct);
  setVal("vc-max_static_hold_sec", cfg.strict_gates?.max_static_hold_sec);

  // Pre-flight table
  const pfWrap = document.getElementById("vox-preflight-table");
  if (pfWrap) {
    pfWrap.innerHTML = (data.preflight_checks || [])
      .map((c) => `
        <div class="vox-pf-row">
          <span class="vox-pill ${c.ok ? "pass" : "fail"}">${c.ok ? "PASS" : "FAIL"}</span>
          <strong>${escapeHtml(c.name)}</strong>
          <span class="muted">${escapeHtml(c.detail)}</span>
        </div>
      `).join("");
  }

  // Live job logs
  const logBox = document.getElementById("vox-log-box");
  if (logBox && activeJob) {
    const lines = (activeJob.logs && activeJob.logs.length) ? activeJob.logs : [`[${activeJob.progress || 0}%] ${activeJob.message || activeJob.status}`];
    if (activeJob.error) lines.push(`ERROR: ${activeJob.error}`);
    logBox.textContent = lines.join("\n");
    logBox.classList.remove("hidden");
  } else if (logBox) {
    logBox.classList.add("hidden");
  }

  if (isRunning && !_voxPollTimer) {
    _voxPollTimer = setInterval(() => loadVoxStudio(state.currentSlug), 1500);
  } else if (!isRunning && _voxPollTimer) {
    clearInterval(_voxPollTimer);
    _voxPollTimer = null;
  }

  // Video preview
  const vidWrap = document.getElementById("vox-video-wrap");
  const vidEl = document.getElementById("vox-preview-video");
  const vidMeta = document.getElementById("vox-video-meta");
  if (vidWrap && vidEl && steps.render?.exists) {
    vidWrap.classList.remove("hidden");
    const mb = (steps.render.size_bytes / (1024 * 1024)).toFixed(1);
    if (vidMeta) vidMeta.textContent = `${mb} MB`;
    const nextSrc = `${steps.render.video_url}?t=${Math.round(steps.render.mtime || 0)}`;
    if (!vidEl.getAttribute("src") || !vidEl.getAttribute("src").includes(String(Math.round(steps.render.mtime || 0)))) {
      vidEl.src = nextSrc;
    }
  } else if (vidWrap) {
    vidWrap.classList.add("hidden");
  }
}

async function runVoxStep(step, body = {}) {
  if (!state.currentSlug) return;
  try {
    const res = await api(`/api/vox/${encodeURIComponent(state.currentSlug)}/run/${step}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    if (res.job) {
      showBanner(`Started ${step}...`, "info", 5, true);
      trackJob(res.job, () => loadVoxStudio(state.currentSlug));
    }
    await loadVoxStudio(state.currentSlug);
  } catch (err) {
    showBanner(`Vox ${step} blocked: ${err.message}`, "err");
  }
}

async function uploadVoxAsset(bucket, targetFilename, file) {
  if (!state.currentSlug) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("bucket", bucket);
  fd.append("target_filename", targetFilename);
  try {
    const resp = await fetch(`/api/vox/${encodeURIComponent(state.currentSlug)}/upload-asset`, {
      method: "POST",
      body: fd,
    });
    const json = await resp.json();
    if (!resp.ok) throw new Error(json.detail || "Upload failed");
    showBanner(`Uploaded ${targetFilename} -> ${bucket}/`, "ok");
    if (json.status) renderVoxStudio(json.status);
  } catch (err) {
    showBanner(`Upload failed: ${err.message}`, "err");
  }
}

document.getElementById("subtab-vox")?.addEventListener("click", () => loadVoxStudio());
document.getElementById("btn-vox-refresh")?.addEventListener("click", () => loadVoxStudio());
document.getElementById("btn-vox-copy-all-prompts")?.addEventListener("click", async () => {
  if (!_voxLatestMissing.length) return;
  const lines = _voxLatestMissing.map(
    (it) => `[${it.bucket}] ${it.filename} (${it.dest_dir}):\n${it.prompt || ""}`
  );
  await navigator.clipboard.writeText(lines.join("\n\n"));
  showBanner(`Copied ${_voxLatestMissing.length} missing Flow prompt(s) to clipboard.`, "ok");
});
document.getElementById("btn-vox-word-align")?.addEventListener("click", () => runVoxStep("word-align"));
document.getElementById("btn-vox-choreograph")?.addEventListener("click", () => runVoxStep("choreograph"));
document.getElementById("btn-vox-cutouts")?.addEventListener("click", () => runVoxStep("prep-cutouts"));
document.getElementById("vox-allow-missing")?.addEventListener("change", () => loadVoxStudio());
document.getElementById("btn-vox-render")?.addEventListener("click", () => {
  const quality = document.getElementById("vox-quality-select")?.value || "standard";
  const allowMissing = Boolean(document.getElementById("vox-allow-missing")?.checked);
  runVoxStep("assemble", { quality, allow_missing: allowMissing });
});

document.getElementById("btn-vox-save-cfg")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  const payload = {
    audio: {
      bgm_base_db: Number(document.getElementById("vc-bgm_base_db")?.value),
      sfx_boost: Number(document.getElementById("vc-sfx_boost")?.value),
      sidechain_ratio: Number(document.getElementById("vc-sidechain_ratio")?.value),
    },
    motion: {
      shake_px: Number(document.getElementById("vc-shake_px")?.value),
      shake_climax_only: Boolean(document.getElementById("vc-shake_climax_only")?.checked),
      boil_fps: Number(document.getElementById("vc-boil_fps")?.value),
      drift_scale_max: Number(document.getElementById("vc-drift_scale_max")?.value),
    },
    visuals: {
      crimson_overscan: Number(document.getElementById("vc-crimson_overscan")?.value),
      prop_viewport_height_pct: Number(document.getElementById("vc-prop_viewport_height_pct")?.value),
    },
    strict_gates: {
      max_static_hold_sec: Number(document.getElementById("vc-max_static_hold_sec")?.value),
    },
  };
  try {
    await api(`/api/vox/${encodeURIComponent(state.currentSlug)}/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    showBanner("Saved episode VoxConfig override.", "ok");
    await loadVoxStudio();
  } catch (err) {
    showBanner(`Invalid config: ${err.message}`, "err");
  }
});

document.getElementById("btn-vox-reset-cfg")?.addEventListener("click", async () => {
  if (!state.currentSlug) return;
  await api(`/api/vox/${encodeURIComponent(state.currentSlug)}/config`, { method: "DELETE" });
  showBanner("Reset VoxConfig to brand defaults.", "ok");
  await loadVoxStudio();
});
