const STATE = {
  items: [],
  running: false,
  stopRequested: false
};

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function sleepStoppable(ms) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (STATE.stopRequested) return;
    await sleep(Math.min(200, end - Date.now()));
  }
}

function log(msg) {
  const box = $("vfs-log");
  box.textContent = `[${new Date().toLocaleTimeString()}] ${msg}\n` + box.textContent;
}

function setBanner(text) {
  const b = $("vfs-pick-banner");
  if (text) {
    b.textContent = text;
    b.classList.add("show");
  } else {
    b.classList.remove("show");
  }
}

function parseVoxList(rawText) {
  const lines = rawText.replace(/\r\n/g, "\n").split("\n");
  const headerRe = /^\[([^\]]+)\]\s+(\S+)(?:\s+\([^)]*\))?:\s*$/;
  const items = [];
  let current = null;

  for (const line of lines) {
    const m = line.trim().match(headerRe);
    if (m) {
      if (current && current.prompt.trim()) items.push(current);
      const bucket = m[1].trim();
      const filename = m[2].trim();
      const isVideo = bucket === "hero" || filename.toLowerCase().endsWith(".mp4");
      current = {
        id: `${bucket}:${filename}:${items.length}`,
        bucket,
        filename,
        kind: isVideo ? "video" : "image",
        prompt: "",
        status: "pending"
      };
    } else if (current) {
      const trimmed = line.trim();
      if (trimmed) {
        current.prompt = current.prompt ? `${current.prompt} ${trimmed}` : trimmed;
      }
    }
  }
  if (current && current.prompt.trim()) items.push(current);
  return items;
}

async function getActiveFlowTab() {
  const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (activeTab?.id && /flow\.google|labs\.google/i.test(activeTab.url || "")) {
    return activeTab;
  }

  const flowTabs = await chrome.tabs.query({
    url: [
      "https://flow.google.com/*",
      "https://*.flow.google.com/*",
      "https://flow.google/*",
      "https://labs.google/*",
      "https://labs.google.com/*"
    ]
  });

  if (!flowTabs.length) {
    throw new Error("No open Google Flow tab found. Open your Flow project first.");
  }

  const target =
    flowTabs.find((t) => t.windowId === activeTab?.windowId && /\/project\//i.test(t.url || "")) ||
    flowTabs.find((t) => t.windowId === activeTab?.windowId) ||
    flowTabs.find((t) => /\/project\//i.test(t.url || "")) ||
    flowTabs[0];

  await chrome.tabs.update(target.id, { active: true });
  await sleep(300);
  return target;
}

async function isFlowFocused(tabId) {
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    func: () => document.hasFocus()
  });
  return !!result;
}

async function ensureFlowFocus(tabId, timeoutMs = 15000) {
  if (await isFlowFocused(tabId)) return;
  setBanner("Click once anywhere inside the Flow tab so Enter goes to Flow...");
  log("Waiting for click inside Flow tab...");
  const start = Date.now();
  try {
    while (Date.now() - start < timeoutMs) {
      if (STATE.stopRequested) throw new Error("Stopped by user.");
      if (await isFlowFocused(tabId)) {
        await sleep(150);
        return;
      }
      await sleep(150);
    }
    throw new Error("Timed out waiting for focus on the Flow tab.");
  } finally {
    setBanner("");
  }
}

async function pasteAndFocusInFlow(tabId, promptText) {
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    world: "MAIN",
    args: [promptText],
    func: async (text) => {
      const wait = (ms) => new Promise((r) => setTimeout(r, ms));
      const isVisible = (el) => {
        if (!el) return false;
        const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      };

      const editorSelectors = [
        'flow-rich-text-editor div.ProseMirror[contenteditable="true"]',
        'div.ProseMirror[aria-label="What do you want to create?"]',
        'div.ProseMirror[contenteditable="true"]'
      ];
      let editor = null;
      for (const sel of editorSelectors) {
        editor = Array.from(document.querySelectorAll(sel)).find(isVisible);
        if (editor) break;
      }
      if (!editor) return { ok: false, error: "Flow ProseMirror prompt box not found." };

      editor.focus();
      const sel = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(editor);
      sel.removeAllRanges();
      sel.addRange(range);
      document.execCommand("delete", false);
      await wait(80);

      let pasted = false;
      try {
        const dt = new DataTransfer();
        dt.setData("text/plain", text);
        editor.dispatchEvent(new ClipboardEvent("paste", {
          clipboardData: dt,
          bubbles: true,
          cancelable: true
        }));
        await wait(120);
        pasted = editor.textContent.trim().length > 0;
      } catch {
        pasted = false;
      }

      if (!pasted) {
        document.execCommand("insertText", false, text);
        await wait(120);
      }

      if (!editor.textContent.trim()) {
        return { ok: false, error: "Could not insert text into ProseMirror." };
      }

      const findBtn = () => {
        const scope =
          editor.closest("flow-base-prompt-box") ||
          editor.closest("flow-prompt-box") ||
          document;
        const selectors = [
          'flow-generate-icon-button button[aria-label="Start generation"]',
          'button[aria-label="Start generation"]',
          "button.generate-icon-button"
        ];
        for (const s of selectors) {
          const b = Array.from(scope.querySelectorAll(s)).find(isVisible);
          if (b) return b;
        }
        return null;
      };

      const isDisabled = (b) =>
        !b ||
        b.disabled ||
        b.getAttribute("disabled") === "true" ||
        b.getAttribute("disabled") === "" ||
        b.getAttribute("aria-disabled") === "true" ||
        b.classList.contains("mat-mdc-button-disabled");

      let btn = null;
      for (let i = 0; i < 25; i++) {
        btn = findBtn();
        if (!isDisabled(btn)) break;
        await wait(150);
      }
      if (isDisabled(btn)) {
        return { ok: false, error: "Start generation button stayed disabled." };
      }

      editor.focus();
      const endRange = document.createRange();
      endRange.selectNodeContents(editor);
      endRange.collapse(false);
      sel.removeAllRanges();
      sel.addRange(endRange);
      await wait(100);

      return { ok: true };
    }
  });

  if (!result?.ok) {
    throw new Error(result?.error || "Paste script failed.");
  }
}

async function isEditorEmpty(tabId) {
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    func: () => {
      const ed = document.querySelector('div.ProseMirror[contenteditable="true"]');
      return !ed || ed.textContent.trim().length === 0;
    }
  });
  return !!result;
}

async function pasteAndSubmitInFlow(tabId, promptText, apiBase) {
  await ensureFlowFocus(tabId);
  await pasteAndFocusInFlow(tabId, promptText);

  const enterRes = await chrome.runtime.sendMessage({ type: "PRESS_ENTER_LOCAL", apiBase });
  if (!enterRes?.ok) {
    throw new Error(`Local Enter failed (is /api/vox/send-enter running?): ${enterRes?.error}`);
  }

  await sleep(600);
  if (!(await isEditorEmpty(tabId))) {
    await chrome.scripting.executeScript({
      target: { tabId },
      func: () => document.querySelector('div.ProseMirror[contenteditable="true"]')?.focus()
    });
    await sleep(150);
    await chrome.runtime.sendMessage({ type: "PRESS_ENTER_LOCAL", apiBase });
    await sleep(600);
  }

  return { cleared: await isEditorEmpty(tabId) };
}

// Scrolls Flow's actual cdkVirtualScrollingElement container top-to-bottom and returns tiles in strict visual grid order
async function scanAllTilesInFlow(tabId, filterMode, targetCount) {
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    args: [filterMode, targetCount],
    func: async (mode, needed) => {
      const wait = (ms) => new Promise((r) => setTimeout(r, ms));
      const scroller =
        document.querySelector("[cdkvirtualscrollingelement]") ||
        document.querySelector(".cdk-virtual-scrollable.page-container") ||
        document.querySelector("cdk-virtual-scroll-viewport.tiles-container") ||
        document.scrollingElement ||
        document.body;

      const seen = new Map(); // mediaId/src -> { id, src, kind, title, absY, absX }

      function harvest() {
        const sRect = scroller.getBoundingClientRect();
        const tiles = document.querySelectorAll("flow-grid-tile-container");

        tiles.forEach((tile) => {
          const title = (
            tile.getAttribute("aria-label") ||
            tile.querySelector(".footer-title")?.textContent ||
            ""
          ).trim();

          const rect = tile.getBoundingClientRect();
          if (rect.width === 0 || rect.height === 0) return;
          const absY = Math.round(rect.top - sRect.top + scroller.scrollTop);
          const absX = Math.round(rect.left - sRect.left);

          const video = tile.querySelector("video");
          if (video && (mode === "all" || mode === "video")) {
            const src = video.currentSrc || video.src || video.querySelector("source")?.src || "";
            const id = video.dataset?.mediaId || src;
            if (src && !seen.has(id)) {
              seen.set(id, { id, src, kind: "video", title, absY, absX });
            }
            return;
          }

          const img = tile.querySelector("img.image") || tile.querySelector("img");
          if (img && (mode === "all" || mode === "image")) {
            const src = img.currentSrc || img.src || "";
            if (!src || /avatar|googleusercontent\.com\/a\//i.test(src)) return;
            const id = img.dataset?.mediaId || src;
            if (!seen.has(id)) {
              seen.set(id, { id, src, kind: "image", title, absY, absX });
            }
          }
        });
      }

      const origScroll = scroller.scrollTop;
      scroller.scrollTop = 0;
      await wait(400);
      harvest();

      const stepPx = Math.max(260, Math.floor((scroller.clientHeight || 700) * 0.65));
      let stuck = 0;
      let prevTop = scroller.scrollTop;

      for (let step = 0; step < 50; step++) {
        if (seen.size >= Math.max(needed + 4, needed)) {
          // One extra step if we just hit needed, otherwise stop cleanly
          if (seen.size >= needed + 4) break;
        }
        scroller.scrollTop = prevTop + stepPx;
        await wait(350);
        harvest();

        if (Math.abs(scroller.scrollTop - prevTop) < 2) {
          stuck++;
          if (stuck >= 2) break;
        } else {
          stuck = 0;
          prevTop = scroller.scrollTop;
        }
      }

      scroller.scrollTop = origScroll;

      // Sort strictly top-to-bottom, left-to-right (rows are ~281px apart)
      return Array.from(seen.values()).sort((a, b) =>
        Math.abs(a.absY - b.absY) > 40 ? a.absY - b.absY : a.absX - b.absX
      );
    }
  });
  return result || [];
}

async function collectTileSrcsInFlow(tabId, kind) {
  const tiles = await scanAllTilesInFlow(tabId, kind, 4);
  return tiles.map((t) => t.src);
}

async function fetchBlobInTab(tabId, mediaUrl) {
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    args: [mediaUrl],
    func: async (url) => {
      const resp = await fetch(url, { credentials: "include" });
      if (!resp.ok) throw new Error(`In-tab fetch HTTP ${resp.status}`);
      const blob = await resp.blob();
      return await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onloadend = () => {
          const str = String(reader.result || "");
          const comma = str.indexOf(",");
          resolve({ base64: comma >= 0 ? str.slice(comma + 1) : str, mimeType: blob.type });
        };
        reader.onerror = () => reject(new Error("FileReader failed"));
        reader.readAsDataURL(blob);
      });
    }
  });
  return result;
}

async function waitForNewMedia(tabId, kind, knownSrcs, timeoutMs = 120000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (STATE.stopRequested) throw new Error("Stopped by user.");
    const srcs = await collectTileSrcsInFlow(tabId, kind);
    const fresh = srcs.find((s) => !knownSrcs.has(s));
    if (fresh) {
      await sleep(900);
      return fresh;
    }
    await sleep(1500);
  }
  throw new Error(`Timed out waiting for generated ${kind} tile.`);
}

async function uploadMediaForItem(tabId, item, mediaSrc, apiBase, slug) {
  if (mediaSrc.startsWith("blob:") || mediaSrc.startsWith("data:")) {
    const { base64, mimeType } = await fetchBlobInTab(tabId, mediaSrc);
    const res = await chrome.runtime.sendMessage({
      type: "UPLOAD_TO_VOX",
      payload: {
        apiBase,
        slug,
        bucket: item.bucket,
        targetFilename: item.filename,
        dataBase64: base64,
        mimeType
      }
    });
    if (!res?.ok) throw new Error(res?.error || `Upload failed (HTTP ${res?.status || "?"})`);
    return res;
  }

  const bgRes = await chrome.runtime.sendMessage({
    type: "UPLOAD_TO_VOX",
    payload: {
      apiBase,
      slug,
      bucket: item.bucket,
      targetFilename: item.filename,
      mediaUrl: mediaSrc
    }
  });
  if (bgRes?.ok) return bgRes;

  const { base64, mimeType } = await fetchBlobInTab(tabId, mediaSrc);
  const retryRes = await chrome.runtime.sendMessage({
    type: "UPLOAD_TO_VOX",
    payload: {
      apiBase,
      slug,
      bucket: item.bucket,
      targetFilename: item.filename,
      dataBase64: base64,
      mimeType
    }
  });
  if (!retryRes?.ok) {
    throw new Error(retryRes?.error || bgRes?.error || `Upload failed (HTTP ${retryRes?.status || "?"})`);
  }
  return retryRes;
}

async function pickTileOnceInFlow(tabId) {
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId },
    func: () =>
      new Promise((resolve) => {
        const timer = setTimeout(() => {
          document.removeEventListener("click", onClick, true);
          resolve({ ok: false, error: "Pick timed out (30s)." });
        }, 30000);

        function onClick(e) {
          const mediaEl = e.target.closest("img, video") || e.target.querySelector?.("img, video");
          if (!mediaEl) return;
          e.preventDefault();
          e.stopPropagation();
          clearTimeout(timer);
          document.removeEventListener("click", onClick, true);
          const src = mediaEl.currentSrc || mediaEl.src || mediaEl.querySelector?.("source")?.src || "";
          resolve(src ? { ok: true, src } : { ok: false, error: "No media src on clicked tile." });
        }

        document.addEventListener("click", onClick, true);
      })
  });
  return result;
}

// ---- UI wiring ----
chrome.storage.local.get(["vfsApi", "vfsSlug", "vfsDelay", "vfsWaitEach"], (data) => {
  if (data.vfsApi) $("vfs-api").value = data.vfsApi;
  if (data.vfsSlug) $("vfs-slug").value = data.vfsSlug;
  $("vfs-delay").value = data.vfsDelay != null ? data.vfsDelay : 4;
  $("vfs-autosync").checked = Boolean(data.vfsWaitEach);
});

function saveSettings() {
  chrome.storage.local.set({
    vfsApi: $("vfs-api").value.trim(),
    vfsSlug: $("vfs-slug").value.trim(),
    vfsDelay: Number($("vfs-delay").value) || 4,
    vfsWaitEach: $("vfs-autosync").checked
  });
}

$("vfs-api").addEventListener("change", saveSettings);
$("vfs-slug").addEventListener("change", saveSettings);
$("vfs-delay").addEventListener("change", saveSettings);
$("vfs-autosync").addEventListener("change", saveSettings);

function getFilteredItems() {
  const mode = $("vfs-filter").value;
  return STATE.items.filter((it) => mode === "all" || it.kind === mode);
}

function renderQueue() {
  const q = $("vfs-queue");
  q.innerHTML = "";
  for (const item of getFilteredItems()) {
    const div = document.createElement("div");
    div.className = "item";
    div.innerHTML = `
      <div class="item-top">
        <span class="name"></span>
        <span class="badge ${item.status}">${item.status}</span>
      </div>
      <div class="preview"></div>
      <div class="row">
        <button data-act="send" type="button">Send</button>
        <button data-act="copy" type="button">Copy</button>
        <button data-act="pick" type="button">Pick Tile &amp; Upload</button>
      </div>
    `;
    div.querySelector(".name").textContent = `[${item.bucket}] ${item.filename}`;
    div.querySelector(".preview").textContent = item.prompt;

    div.querySelector('[data-act="send"]').addEventListener("click", async () => {
      try {
        const tab = await getActiveFlowTab();
        item.status = "running";
        renderQueue();
        const res = await pasteAndSubmitInFlow(tab.id, item.prompt, $("vfs-api").value.trim());
        item.status = res.cleared ? "sent" : "error";
        log(res.cleared ? `Submitted ${item.filename}` : `Text stayed in Flow for ${item.filename}`);
      } catch (err) {
        item.status = "error";
        log(`Error on ${item.filename}: ${err.message}`);
      }
      renderQueue();
    });

    div.querySelector('[data-act="copy"]').addEventListener("click", async () => {
      await navigator.clipboard.writeText(item.prompt);
      log(`Copied prompt for ${item.filename}`);
    });

    div.querySelector('[data-act="pick"]').addEventListener("click", async () => {
      try {
        const tab = await getActiveFlowTab();
        setBanner(`Click any generated tile in Flow for ${item.filename}...`);
        const pick = await pickTileOnceInFlow(tab.id);
        setBanner("");
        if (!pick?.ok) throw new Error(pick?.error || "Pick cancelled.");

        item.status = "running";
        renderQueue();
        await uploadMediaForItem(tab.id, item, pick.src, $("vfs-api").value.trim(), $("vfs-slug").value.trim());
        item.status = "synced";
        log(`Uploaded ${item.filename} -> brand/assets/${item.bucket}/`);
      } catch (err) {
        setBanner("");
        item.status = "error";
        log(`Upload failed (${item.filename}): ${err.message}`);
      }
      renderQueue();
    });

    q.appendChild(div);
  }
}

$("vfs-parse").addEventListener("click", () => {
  STATE.items = parseVoxList($("vfs-raw").value);
  log(`Parsed ${STATE.items.length} item(s).`);
  renderQueue();
});

$("vfs-filter").addEventListener("change", renderQueue);

$("vfs-stop").addEventListener("click", () => {
  STATE.stopRequested = true;
  setBanner("");
  log("Stop requested.");
});

// ---- Batch Sync All Completed Tiles (exact newest-first grid order) ----
$("vfs-sync-all").addEventListener("click", async () => {
  if (STATE.running) return;
  const allItems = getFilteredItems();
  if (!allItems.length) {
    log("No items in current filter. Paste your list and click Parse List first.");
    return;
  }

  STATE.running = true;
  STATE.stopRequested = false;
  const mode = $("vfs-filter").value;
  const apiBase = $("vfs-api").value.trim();
  const slug = $("vfs-slug").value.trim();

  try {
    const tab = await getActiveFlowTab();
    log(`Scrolling Flow grid to collect ${allItems.length} tile(s)...`);
    const tiles = await scanAllTilesInFlow(tab.id, mode, allItems.length);
    if (!tiles.length) {
      throw new Error("No generated tiles found in Flow grid.");
    }
    log(`Harvested ${tiles.length} tile(s) from Flow.`);

    // Pair full list against top N newest tiles (last submitted = index 0 top-left)
    const pools = {
      image: tiles.filter((t) => t.kind === "image"),
      video: tiles.filter((t) => t.kind === "video")
    };
    const cursor = { image: 0, video: 0 };
    const pairs = new Map(); // item.id -> tile

    for (let i = allItems.length - 1; i >= 0; i--) {
      const item = allItems[i];
      const pool = pools[item.kind];
      if (cursor[item.kind] < pool.length) {
        pairs.set(item.id, pool[cursor[item.kind]++]);
      }
    }

    let okCount = 0;
    for (let i = 0; i < allItems.length; i++) {
      if (STATE.stopRequested) break;
      const item = allItems[i];
      const tile = pairs.get(item.id);
      if (!tile) {
        log(`Missing tile for ${item.filename} (only ${pools[item.kind].length} ${item.kind} tiles found).`);
        continue;
      }

      try {
        item.status = "running";
        renderQueue();
        await uploadMediaForItem(tab.id, item, tile.src, apiBase, slug);
        item.status = "synced";
        okCount++;
        const label = tile.title ? ` ← "${tile.title}"` : "";
        log(`[${okCount}/${allItems.length}] ${item.filename}${label}`);
      } catch (err) {
        item.status = "error";
        log(`Upload error on ${item.filename}: ${err.message}`);
      }
      renderQueue();
      await sleepStoppable(200);
    }

    log(`Sync complete: ${okCount}/${allItems.length} uploaded. Refresh Vox Studio UI.`);
  } catch (err) {
    log(`Sync All failed: ${err.message}`);
  } finally {
    STATE.running = false;
  }
});

// ---- Batch Submit Queue ----
$("vfs-run").addEventListener("click", async () => {
  if (STATE.running) return;
  const list = getFilteredItems().filter((i) => i.status !== "synced" && i.status !== "sent");
  if (!list.length) {
    log("No pending items in current filter.");
    return;
  }

  STATE.running = true;
  STATE.stopRequested = false;
  const waitEach = $("vfs-autosync").checked;
  const delaySec = Math.max(1, Number($("vfs-delay").value) || 4);
  const delayMs = delaySec * 1000;
  const apiBase = $("vfs-api").value.trim();
  const slug = $("vfs-slug").value.trim();

  try {
    const tab = await getActiveFlowTab();
    await ensureFlowFocus(tab.id);

    for (let idx = 0; idx < list.length; idx++) {
      if (STATE.stopRequested) break;
      const item = list[idx];
      const isLast = idx === list.length - 1;

      try {
        item.status = "running";
        renderQueue();

        const known = waitEach ? new Set(await collectTileSrcsInFlow(tab.id, item.kind)) : null;
        const res = await pasteAndSubmitInFlow(tab.id, item.prompt, apiBase);
        if (!res.cleared) {
          throw new Error("Prompt stayed in box after Enter — keep Flow tab focused.");
        }

        if (waitEach) {
          log(`[${idx + 1}/${list.length}] Submitted ${item.filename} — waiting for ${item.kind} tile...`);
          const fresh = await waitForNewMedia(tab.id, item.kind, known, item.kind === "video" ? 240000 : 120000);
          await uploadMediaForItem(tab.id, item, fresh, apiBase, slug);
          item.status = "synced";
          log(`[${idx + 1}/${list.length}] Synced ${item.filename} -> brand/assets/${item.bucket}/`);
        } else {
          item.status = "sent";
          log(
            `[${idx + 1}/${list.length}] Submitted ${item.filename}` +
            (isLast ? "" : ` — next in ${delaySec}s...`)
          );
        }

        renderQueue();
        if (!isLast && !STATE.stopRequested) {
          await sleepStoppable(delayMs);
        }
      } catch (err) {
        item.status = "error";
        log(`Failed ${item.filename}: ${err.message}`);
        renderQueue();
        if (STATE.stopRequested) break;
        await sleepStoppable(3000);
      }
    }
  } catch (err) {
    log(`Queue error: ${err.message}`);
  } finally {
    STATE.running = false;
    log("Queue finished.");
  }
});