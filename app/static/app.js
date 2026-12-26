(() => {
  "use strict";

  // Constants aligned with backend config.py, ingestion.py, and schemas.py
  const ALLOWED_EXTENSIONS = new Set([".pdf", ".txt", ".md"]);
  const PDF_MAGIC_BYTES = [0x25, 0x50, 0x44, 0x46, 0x2d]; // "%PDF-"
  const HARD_MAX_FILE_BYTES = 50 * 1024 * 1024; // config.py le=50
  const DOC_ID_RE = /^[a-fA-F0-9_-]{8,64}$/;
  const CONTROL_CHARS_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g;
  const MIN_QUESTION_LEN = 2;
  const MAX_QUESTION_LEN = 1000;
  const MAX_HISTORY_ITEMS = 50;

  // Timeouts (query exceeds backend max llm_timeout_seconds=120)
  const TIMEOUT_HEALTH_MS = 10000;
  const TIMEOUT_INGEST_MS = 120000;
  const TIMEOUT_QUERY_MS = 125000;
  const TIMEOUT_DELETE_MS = 15000;

  // Storage keys
  const STORAGE_DOCS_KEY = "rag_starter_docs_v1";
  const STORAGE_THEME_KEY = "rag_starter_theme_v1";
  const SESSION_API_KEY = "rag_starter_api_key_v1";

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  // Safe storage helpers (handles private browsing / blocked storage)
  function safeStorageGet(storage, key) {
    try {
      return storage.getItem(key);
    } catch {
      return null;
    }
  }

  function safeStorageSet(storage, key, value) {
    try {
      storage.setItem(key, value);
    } catch {
      // Ignore quota/security errors gracefully.
    }
  }

  function safeStorageRemove(storage, key) {
    try {
      storage.removeItem(key);
    } catch {
      // Ignore errors gracefully.
    }
  }

  // App state
  const state = {
    docs: loadDocs(),
    apiKey: safeStorageGet(window.sessionStorage, SESSION_API_KEY) || "",
    activeFilterDocId: "",
    docSearch: "",
    totalChunks: null,
    isUploading: false,
    isQuerying: false,
    queryController: null,
    pendingDeleteId: null,
    pendingDeleteTimer: null,
    healthOnline: null,
    historyCount: 0,
  };

  // Element cache
  const dom = {
    healthPill: $("health-pill"),
    healthPillText: $("health-pill-text"),
    apiKeyToggle: $("api-key-toggle"),
    apiKeyLabel: $("api-key-label"),
    apiKeyDrawer: $("api-key-drawer"),
    apiKeyForm: $("api-key-form"),
    apiKeyInput: $("api-key-input"),
    apiKeyVisibility: $("api-key-visibility"),
    apiKeyClear: $("api-key-clear"),
    apiKeyHint: $("api-key-hint"),
    themeToggle: $("theme-toggle"),
    themeSun: $("theme-icon-sun"),
    themeMoon: $("theme-icon-moon"),
    offlineBanner: $("offline-banner"),
    offlineBannerText: $("offline-banner-text"),
    offlineRetryBtn: $("offline-retry-btn"),
    dropzone: $("dropzone"),
    fileInput: $("file-input"),
    uploadQueue: $("upload-queue"),
    kbCountBadge: $("kb-count-badge"),
    refreshHealthBtn: $("refresh-health-btn"),
    kbMismatchBanner: $("kb-mismatch-banner"),
    clearLocalDocsBtn: $("clear-local-docs-btn"),
    docSearchWrap: $("doc-search-wrap"),
    docSearchInput: $("doc-search-input"),
    docList: $("doc-list"),
    docEmptyState: $("doc-empty-state"),
    manualDocForm: $("manual-doc-form"),
    manualDocInput: $("manual-doc-input"),
    manualFilterBtn: $("manual-filter-btn"),
    manualDeleteBtn: $("manual-delete-btn"),
    manualDocError: $("manual-doc-error"),
    diagChunks: $("diag-chunks"),
    diagCollection: $("diag-collection"),
    diagLlm: $("diag-llm"),
    diagEmbed: $("diag-embed"),
    clearChatBtn: $("clear-chat-btn"),
    chatStream: $("chat-stream"),
    chatEmptyState: $("chat-empty-state"),
    chatEmptyTitle: $("chat-empty-title"),
    chatEmptySubtitle: $("chat-empty-subtitle"),
    chatTips: $("chat-tips"),
    queryForm: $("query-form"),
    filterDocSelect: $("filter-doc-select"),
    topKSelect: $("top-k-select"),
    activeFilterChip: $("active-filter-chip"),
    activeFilterText: $("active-filter-text"),
    clearFilterBtn: $("clear-filter-btn"),
    questionInput: $("question-input"),
    askBtn: $("ask-btn"),
    askBtnLabel: $("ask-btn-label"),
    stopBtn: $("stop-btn"),
    queryError: $("query-error"),
    charCounter: $("char-counter"),
    toastContainer: $("toast-container"),
  };

  // --- Persistence ---
  function loadDocs() {
    const raw = safeStorageGet(window.localStorage, STORAGE_DOCS_KEY);
    if (!raw) return [];
    try {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed.filter(
        (d) =>
          d &&
          typeof d.doc_id === "string" &&
          DOC_ID_RE.test(d.doc_id) &&
          typeof d.filename === "string"
      );
    } catch {
      return [];
    }
  }

  function saveDocs() {
    safeStorageSet(window.localStorage, STORAGE_DOCS_KEY, JSON.stringify(state.docs));
  }

  function upsertLocalDoc(entry) {
    const idx = state.docs.findIndex((d) => d.doc_id === entry.doc_id);
    if (idx >= 0) {
      state.docs[idx] = { ...state.docs[idx], ...entry };
    } else {
      state.docs.unshift(entry);
    }
    saveDocs();
    renderDocs();
    renderFilterOptions();
  }

  function removeLocalDoc(docId) {
    const before = state.docs.length;
    state.docs = state.docs.filter((d) => d.doc_id !== docId);
    if (state.docs.length !== before) {
      saveDocs();
    }
    if (state.activeFilterDocId === docId) {
      setFilterDocId("");
    }
    renderDocs();
    renderFilterOptions();
  }

  // --- Theme ---
  function initTheme() {
    const saved = safeStorageGet(window.localStorage, STORAGE_THEME_KEY);
    const prefersDark =
      window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    applyTheme(saved || (prefersDark ? "dark" : "light"));
  }

  function applyTheme(theme) {
    const mode = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", mode);
    dom.themeSun.hidden = mode === "dark";
    dom.themeMoon.hidden = mode !== "dark";
    safeStorageSet(window.localStorage, STORAGE_THEME_KEY, mode);
  }

  // --- Toasts & Clipboard ---
  function showToast(message, variant = "info") {
    const toast = el("div", `toast toast-${variant}`, message);
    dom.toastContainer.appendChild(toast);
    while (dom.toastContainer.children.length > 4) {
      dom.toastContainer.firstElementChild.remove();
    }
    window.setTimeout(() => toast.remove(), variant === "error" ? 5000 : 3200);
  }

  async function copyText(text, successMsg) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      showToast(successMsg || "Copied to clipboard.", "ok");
    } catch {
      showToast("Could not copy automatically.", "warn");
    }
  }

  // --- API Helpers ---
  function buildHeaders(extra = {}) {
    const headers = { ...extra };
    if (state.apiKey) {
      headers["X-API-Key"] = state.apiKey;
    }
    return headers;
  }

  async function fetchWithTimeout(url, options, timeoutMs, externalSignal) {
    const controller = new AbortController();
    let timedOut = false;

    const timer = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);

    const onExternalAbort = () => controller.abort();
    if (externalSignal) {
      if (externalSignal.aborted) {
        controller.abort();
      } else {
        externalSignal.addEventListener("abort", onExternalAbort, { once: true });
      }
    }

    try {
      const response = await fetch(url, { ...options, signal: controller.signal });
      return response;
    } catch (err) {
      if (timedOut) {
        const timeoutErr = new Error("Request timed out. The server took too long to respond.");
        timeoutErr.isTimeout = true;
        throw timeoutErr;
      }
      if (err && err.name === "AbortError") {
        const abortErr = new Error("Request cancelled.");
        abortErr.isCancelled = true;
        throw abortErr;
      }
      const netErr = new Error("Network error: cannot reach the FastAPI server.");
      netErr.isNetwork = true;
      throw netErr;
    } finally {
      window.clearTimeout(timer);
      if (externalSignal) {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    }
  }

  async function readJsonSafe(response) {
    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) return null;
    try {
      return await response.json();
    } catch {
      return null;
    }
  }

  function formatApiError(response, data) {
    const status = response.status;
    let message = "";

    if (data && typeof data === "object") {
      if (typeof data.detail === "string" && data.detail.trim()) {
        message = data.detail.trim();
      } else if (Array.isArray(data.detail) && data.detail.length > 0) {
        // FastAPI Pydantic 422 validation errors
        message = data.detail
          .map((item) => {
            const loc = Array.isArray(item.loc)
              ? item.loc.filter((p) => p !== "body").join(".")
              : "";
            const msg = item.msg || "Invalid value";
            return loc ? `${loc}: ${msg}` : msg;
          })
          .join(" | ");
      } else if (typeof data.error === "string" && data.error.trim()) {
        // SlowAPI 429 rate-limit response format
        message = data.error.trim();
      }
    }

    if (!message) {
      if (status === 401) message = "Invalid or missing X-API-Key header.";
      else if (status === 404) message = "Resource not found.";
      else if (status === 413) message = "File exceeds the server's maximum upload size.";
      else if (status === 415) message = "Unsupported file type. Allowed: .pdf, .txt, .md.";
      else if (status === 422) message = "The server could not validate or parse the request.";
      else if (status === 429) message = "Rate limit exceeded. Please wait a moment and retry.";
      else if (status >= 500) message = "Internal server error while processing your request.";
      else message = `Request failed (HTTP ${status}).`;
    }

    const reqId = (data && data.request_id) || response.headers.get("X-Request-ID");
    if (status >= 500 && reqId) {
      message += ` (Ref: ${reqId})`;
    }
    return message;
  }

  function promptApiKey(reason) {
    dom.apiKeyDrawer.hidden = false;
    dom.apiKeyToggle.setAttribute("aria-expanded", "true");
    dom.apiKeyHint.textContent = reason || "Enter the APP_API_KEY configured in your server .env.";
    dom.apiKeyHint.hidden = false;
    dom.apiKeyInput.focus();
  }

  function updateApiKeyUi() {
    const hasKey = Boolean(state.apiKey);
    dom.apiKeyToggle.classList.toggle("has-key", hasKey);
    dom.apiKeyLabel.textContent = hasKey ? "Key Set" : "API Key";
    dom.apiKeyInput.value = state.apiKey;
  }

  // --- Health Check ---
  async function checkHealth(showToastOnOk = false) {
    dom.healthPill.className = "status-pill status-loading";
    dom.healthPillText.textContent = "Checking…";

    try {
      const response = await fetchWithTimeout("/health", { method: "GET" }, TIMEOUT_HEALTH_MS);
      const data = await readJsonSafe(response);

      if (!response.ok || !data) {
        throw new Error(formatApiError(response, data));
      }

      state.healthOnline = true;
      state.totalChunks = typeof data.total_chunks === "number" ? data.total_chunks : 0;

      dom.healthPill.className =
        state.totalChunks > 0 ? "status-pill status-ok" : "status-pill status-warn";
      dom.healthPillText.textContent = `${state.totalChunks} chunk${state.totalChunks === 1 ? "" : "s"}`;

      dom.diagChunks.textContent = String(state.totalChunks);
      dom.diagCollection.textContent = data.collection_name || "—";
      dom.diagCollection.title = data.collection_name || "";
      dom.diagLlm.textContent = data.llm_model || "—";
      dom.diagLlm.title = data.llm_model || "";
      dom.diagEmbed.textContent = data.embedding_model || "—";
      dom.diagEmbed.title = data.embedding_model || "";

      dom.offlineBanner.hidden = true;
      updateEmptyStates();

      if (showToastOnOk) {
        showToast(`Connected — ${state.totalChunks} chunks indexed.`, "ok");
      }
    } catch (err) {
      state.healthOnline = false;
      dom.healthPill.className = "status-pill status-error";
      dom.healthPillText.textContent = "Offline";
      dom.offlineBannerText.textContent = err.message || "Cannot reach the backend API.";
      dom.offlineBanner.hidden = false;
    }
  }

  function updateEmptyStates() {
    const emptyKb = state.totalChunks === 0;
    dom.kbMismatchBanner.hidden = !(emptyKb && state.docs.length > 0);

    if (emptyKb) {
      dom.chatEmptyTitle.textContent = "Knowledge base is empty";
      dom.chatEmptySubtitle.textContent =
        "Upload a PDF, TXT, or Markdown file on the left to index it, then ask questions here.";
      dom.chatTips.hidden = true;
    } else {
      dom.chatEmptyTitle.textContent = "Ready to search your documents";
      dom.chatEmptySubtitle.textContent =
        "Ask a natural-language question below to retrieve matching chunks and generate a grounded answer.";
      dom.chatTips.hidden = false;
    }
  }

  // --- Client-side File Validation ---
  function getExtension(filename) {
    const idx = filename.lastIndexOf(".");
    if (idx <= 0) return "";
    return filename.slice(idx).toLowerCase();
  }

  async function validateFile(file) {
    if (!file || !file.name) return "Invalid file selected.";

    const ext = getExtension(file.name);
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      return `Unsupported file type '${ext || "none"}'. Allowed: .pdf, .txt, .md.`;
    }

    if (file.size === 0) {
      return "File is empty (0 bytes).";
    }

    if (file.size > HARD_MAX_FILE_BYTES) {
      const mb = (file.size / (1024 * 1024)).toFixed(1);
      return `File is ${mb} MB, exceeding the maximum allowed size (50 MB).`;
    }

    if (ext === ".pdf") {
      try {
        const header = new Uint8Array(await file.slice(0, 5).arrayBuffer());
        const isPdf =
          header.length === PDF_MAGIC_BYTES.length &&
          PDF_MAGIC_BYTES.every((byte, i) => header[i] === byte);
        if (!isPdf) {
          return "File has a .pdf extension but invalid PDF signature (%PDF-).";
        }
      } catch {
        // Fall through and let server validate if slice reading fails.
      }
    }

    return null;
  }

  // --- Upload Flow (Sequential to respect SQLite write lock & rate limit) ---
  function setDropzoneBusy(busy) {
    state.isUploading = busy;
    dom.dropzone.classList.toggle("is-busy", busy);
    dom.fileInput.disabled = busy;
  }

  function createQueueItem(filename, statusText, badgeClass, message) {
    const li = el("li", "queue-item");
    const top = el("div", "queue-item-top");
    const nameEl = el("span", "queue-item-name", filename);
    nameEl.title = filename;
    const badgeEl = el("span", `badge ${badgeClass}`, statusText);
    const msgEl = el("p", "queue-item-msg", message || "");
    msgEl.hidden = !message;
    top.append(nameEl, badgeEl);
    li.append(top, msgEl);
    return {
      li,
      update(nextStatus, nextBadgeClass, nextMsg, isError = false) {
        badgeEl.textContent = nextStatus;
        badgeEl.className = `badge ${nextBadgeClass}`;
        msgEl.textContent = nextMsg || "";
        msgEl.hidden = !nextMsg;
        li.classList.toggle("is-error", isError);
      },
    };
  }

  async function handleFiles(fileList) {
    const files = Array.from(fileList || []);
    // Always reset input so re-uploading the same filename fires `change` again.
    dom.fileInput.value = "";
    if (!files.length) return;

    if (state.isUploading) {
      showToast("Please wait for the current upload to finish.", "warn");
      return;
    }

    setDropzoneBusy(true);
    dom.uploadQueue.textContent = "";

    const rows = files.map((file) => createQueueItem(file.name, "Pending", "badge-neutral", ""));
    rows.forEach((row) => dom.uploadQueue.appendChild(row.li));

    let stopReason = null;
    let shouldRefreshHealth = false;

    for (let i = 0; i < files.length; i += 1) {
      const file = files[i];
      const row = rows[i];

      if (stopReason) {
        row.update("Skipped", "badge-warn", stopReason, false);
        continue;
      }

      const validationError = await validateFile(file);
      if (validationError) {
        row.update("Rejected", "badge-danger", validationError, true);
        continue;
      }

      row.update("Uploading…", "badge-neutral", `Sending ${(file.size / 1024).toFixed(1)} KB…`);

      const formData = new FormData();
      formData.append("file", file, file.name);

      try {
        const response = await fetchWithTimeout(
          "/ingest",
          {
            method: "POST",
            headers: buildHeaders(),
            body: formData,
          },
          TIMEOUT_INGEST_MS
        );
        const data = await readJsonSafe(response);

        if (!response.ok) {
          const errMsg = formatApiError(response, data);
          row.update("Failed", "badge-danger", errMsg, true);
          if (response.status === 401) {
            stopReason = "Stopped — API key required.";
            promptApiKey(errMsg);
          } else if (response.status === 429) {
            stopReason = "Stopped — rate limit reached.";
          }
          continue;
        }

        const isUnchanged = data && data.status === "unchanged";
        const chunks = data ? data.chunks_created : 0;
        const filename = (data && data.filename) || file.name;
        const docId = data && data.doc_id;

        if (isUnchanged) {
          row.update(
            "Unchanged",
            "badge-warn",
            `Already indexed (${chunks} chunk${chunks === 1 ? "" : "s"}). Zero embedding cost.`
          );
        } else {
          row.update(
            "Indexed",
            "badge-ok",
            `${chunks} chunk${chunks === 1 ? "" : "s"} · ${(data.characters_extracted || 0).toLocaleString()} chars`
          );
        }

        if (docId) {
          upsertLocalDoc({
            doc_id: docId,
            filename,
            chunks,
            last_status: isUnchanged ? "unchanged" : "ingested",
            updated_at: new Date().toISOString(),
          });
        }
        shouldRefreshHealth = true;
      } catch (err) {
        row.update("Failed", "badge-danger", err.message || "Upload failed.", true);
      }
    }

    setDropzoneBusy(false);
    if (shouldRefreshHealth) {
      await checkHealth(false);
    }
  }

  // --- Knowledge Base Rendering & Delete ---
  function renderFilterOptions() {
    const previous = state.activeFilterDocId;
    dom.filterDocSelect.textContent = "";
    dom.filterDocSelect.appendChild(el("option", "", "All documents")).value = "";

    for (const doc of state.docs) {
      const opt = el("option", "", `${doc.filename} (${doc.doc_id.slice(0, 8)})`);
      opt.value = doc.doc_id;
      dom.filterDocSelect.appendChild(opt);
    }

    // Preserve a manually entered doc_id even if not in local doc list.
    if (previous && !state.docs.some((d) => d.doc_id === previous)) {
      const manualOpt = el("option", "", `Custom: ${previous}`);
      manualOpt.value = previous;
      dom.filterDocSelect.appendChild(manualOpt);
    }

    dom.filterDocSelect.value = previous;
  }

  function setFilterDocId(docId) {
    state.activeFilterDocId = docId;
    renderFilterOptions();
    renderDocs();

    if (docId) {
      const match = state.docs.find((d) => d.doc_id === docId);
      dom.activeFilterText.textContent = match
        ? `Filter: ${match.filename}`
        : `Filter: ${docId.slice(0, 12)}`;
      dom.activeFilterChip.title = `Restricting queries to doc_id ${docId}`;
      dom.activeFilterChip.hidden = false;
    } else {
      dom.activeFilterChip.hidden = true;
    }
  }

  function clearPendingDelete() {
    if (state.pendingDeleteTimer) {
      window.clearTimeout(state.pendingDeleteTimer);
      state.pendingDeleteTimer = null;
    }
    state.pendingDeleteId = null;
  }

  function requestInlineDelete(docId) {
    clearPendingDelete();
    state.pendingDeleteId = docId;
    renderDocs();
    state.pendingDeleteTimer = window.setTimeout(() => {
      state.pendingDeleteId = null;
      renderDocs();
    }, 5000);
  }

  async function executeDelete(docId) {
    if (!DOC_ID_RE.test(docId)) {
      showToast("Invalid doc_id format.", "error");
      return;
    }
    clearPendingDelete();

    try {
      const response = await fetchWithTimeout(
        `/documents/${encodeURIComponent(docId)}`,
        {
          method: "DELETE",
          headers: buildHeaders(),
        },
        TIMEOUT_DELETE_MS
      );
      const data = await readJsonSafe(response);

      if (!response.ok) {
        const msg = formatApiError(response, data);
        if (response.status === 401) {
          promptApiKey(msg);
          return;
        }
        if (response.status === 404) {
          removeLocalDoc(docId);
          showToast("No chunks existed on the server for that ID; removed from local list.", "warn");
          await checkHealth(false);
          return;
        }
        showToast(msg, "error");
        return;
      }

      removeLocalDoc(docId);
      const removed = data ? data.chunks_removed : 0;
      showToast(`Deleted doc (${removed} chunk${removed === 1 ? "" : "s"} removed).`, "ok");
      await checkHealth(false);
    } catch (err) {
      showToast(err.message || "Delete failed.", "error");
    }
  }

  function renderDocs() {
    dom.kbCountBadge.textContent = `${state.docs.length} doc${state.docs.length === 1 ? "" : "s"}`;
    dom.docSearchWrap.hidden = state.docs.length <= 3;

    const query = state.docSearch.trim().toLowerCase();
    const filtered = query
      ? state.docs.filter(
          (d) =>
            d.filename.toLowerCase().includes(query) || d.doc_id.toLowerCase().includes(query)
        )
      : state.docs;

    dom.docList.textContent = "";
    dom.docEmptyState.hidden = state.docs.length > 0;

    if (state.docs.length > 0 && filtered.length === 0) {
      const emptyFilter = el("li", "empty-mini", "No documents match your filter.");
      dom.docList.appendChild(emptyFilter);
      return;
    }

    for (const doc of filtered) {
      const isActive = state.activeFilterDocId === doc.doc_id;
      const isConfirming = state.pendingDeleteId === doc.doc_id;

      const li = el("li", `doc-item${isActive ? " is-active" : ""}`);
      const head = el("div", "doc-item-head");
      const nameEl = el("span", "doc-name", doc.filename);
      nameEl.title = doc.filename;

      const statusBadge =
        doc.last_status === "unchanged"
          ? el("span", "badge badge-warn", "unchanged")
          : doc.last_status === "seen"
          ? el("span", "badge badge-neutral", "cited")
          : el("span", "badge badge-ok", "indexed");

      head.append(nameEl, statusBadge);

      const meta = el("div", "doc-meta");
      const idChip = el("button", "doc-id-chip", doc.doc_id);
      idChip.type = "button";
      idChip.title = "Click to copy doc_id";
      idChip.addEventListener("click", () => copyText(doc.doc_id, `Copied ${doc.doc_id}`));
      meta.appendChild(idChip);

      if (typeof doc.chunks === "number") {
        meta.appendChild(el("span", "", `${doc.chunks} chunk${doc.chunks === 1 ? "" : "s"}`));
      }

      const actions = el("div", "doc-actions");
      const filterBtn = el("button", "btn btn-sm btn-ghost", isActive ? "Clear filter" : "Filter");
      filterBtn.type = "button";
      filterBtn.addEventListener("click", () => setFilterDocId(isActive ? "" : doc.doc_id));
      actions.appendChild(filterBtn);

      if (isConfirming) {
        const confirmBtn = el("button", "btn btn-sm btn-danger-solid", "Confirm delete");
        confirmBtn.type = "button";
        confirmBtn.addEventListener("click", () => executeDelete(doc.doc_id));

        const cancelBtn = el("button", "btn btn-sm btn-ghost", "Cancel");
        cancelBtn.type = "button";
        cancelBtn.addEventListener("click", () => {
          clearPendingDelete();
          renderDocs();
        });
        actions.append(confirmBtn, cancelBtn);
      } else {
        const delBtn = el("button", "btn btn-sm btn-danger-ghost", "Delete");
        delBtn.type = "button";
        delBtn.addEventListener("click", () => requestInlineDelete(doc.doc_id));
        actions.appendChild(delBtn);
      }

      li.append(head, meta, actions);
      dom.docList.appendChild(li);
    }

    updateEmptyStates();
  }

  // --- Query Validation & Safe Markdown Rendering ---
  function sanitizeQuestion(raw) {
    return raw.replace(CONTROL_CHARS_RE, "").trim();
  }

  function updateCharCounter() {
    const len = dom.questionInput.value.length;
    dom.charCounter.textContent = `${len} / ${MAX_QUESTION_LEN}`;
    dom.charCounter.classList.toggle("is-near-limit", len >= 900);
  }

  function autoResizeTextarea() {
    dom.questionInput.style.height = "auto";
    dom.questionInput.style.height = `${Math.min(dom.questionInput.scrollHeight, 150)}px`;
  }

  function setQueryError(message) {
    dom.queryError.textContent = message || "";
  }

  function setQueryBusy(busy) {
    state.isQuerying = busy;
    dom.askBtn.hidden = busy;
    dom.stopBtn.hidden = !busy;
    dom.questionInput.disabled = busy;
    dom.filterDocSelect.disabled = busy;
    dom.topKSelect.disabled = busy;
  }

  function appendInlineFormatting(parent, text) {
    // Linear-time inline parser for **bold**, `code`, and *italic* using only text nodes.
    let i = 0;
    let buffer = "";

    const flush = () => {
      if (buffer) {
        parent.appendChild(document.createTextNode(buffer));
        buffer = "";
      }
    };

    while (i < text.length) {
      const ch = text[i];

      if (ch === "`") {
        const end = text.indexOf("`", i + 1);
        if (end > i + 1) {
          flush();
          parent.appendChild(el("code", "", text.slice(i + 1, end)));
          i = end + 1;
          continue;
        }
      }

      if (ch === "*" && text[i + 1] === "*") {
        const end = text.indexOf("**", i + 2);
        if (end > i + 2) {
          flush();
          const strong = el("strong", "", "");
          appendInlineFormatting(strong, text.slice(i + 2, end));
          parent.appendChild(strong);
          i = end + 2;
          continue;
        }
      }

      if (ch === "*" && text[i + 1] !== " " && text[i + 1] !== "*") {
        const end = text.indexOf("*", i + 1);
        if (end > i + 1 && text[end - 1] !== " ") {
          flush();
          parent.appendChild(el("em", "", text.slice(i + 1, end)));
          i = end + 1;
          continue;
        }
      }

      buffer += ch;
      i += 1;
    }

    flush();
  }

  function renderMarkdownSafe(text) {
    const frag = document.createDocumentFragment();
    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");

    let inCode = false;
    let codeLines = [];
    let listEl = null;
    let listType = null;
    let paraLines = [];

    const flushPara = () => {
      if (!paraLines.length) return;
      const p = document.createElement("p");
      paraLines.forEach((line, idx) => {
        if (idx > 0) p.appendChild(document.createElement("br"));
        appendInlineFormatting(p, line);
      });
      frag.appendChild(p);
      paraLines = [];
    };

    const flushList = () => {
      if (listEl) {
        frag.appendChild(listEl);
        listEl = null;
        listType = null;
      }
    };

    const flushCode = () => {
      const pre = document.createElement("pre");
      pre.appendChild(el("code", "", codeLines.join("\n")));
      frag.appendChild(pre);
      codeLines = [];
      inCode = false;
    };

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();

      if (trimmed.startsWith("```")) {
        flushPara();
        flushList();
        if (inCode) {
          flushCode();
        } else {
          inCode = true;
          codeLines = [];
        }
        continue;
      }

      if (inCode) {
        codeLines.push(rawLine);
        continue;
      }

      if (!trimmed) {
        flushPara();
        flushList();
        continue;
      }

      const headingMatch = /^(#{1,3})\s+(.*)$/.exec(trimmed);
      if (headingMatch) {
        flushPara();
        flushList();
        const h = document.createElement("h4");
        appendInlineFormatting(h, headingMatch[2]);
        frag.appendChild(h);
        continue;
      }

      const bulletMatch = /^[-*]\s+(.*)$/.exec(trimmed);
      if (bulletMatch) {
        flushPara();
        if (listType !== "ul") {
          flushList();
          listEl = document.createElement("ul");
          listType = "ul";
        }
        const li = document.createElement("li");
        appendInlineFormatting(li, bulletMatch[1]);
        listEl.appendChild(li);
        continue;
      }

      const orderedMatch = /^\d+\.\s+(.*)$/.exec(trimmed);
      if (orderedMatch) {
        flushPara();
        if (listType !== "ol") {
          flushList();
          listEl = document.createElement("ol");
          listType = "ol";
        }
        const li = document.createElement("li");
        appendInlineFormatting(li, orderedMatch[1]);
        listEl.appendChild(li);
        continue;
      }

      flushList();
      paraLines.push(rawLine);
    }

    if (inCode) flushCode();
    flushPara();
    flushList();

    return frag;
  }

  function buildCitationsElement(citations) {
    const details = el("details", "citations");
    details.open = citations.length <= 3;
    details.appendChild(
      el("summary", "", `Sources & Citations (${citations.length})`)
    );

    const list = el("div", "citation-list");
    for (const c of citations) {
      const card = el("div", "citation-card");
      const top = el("div", "citation-top");

      const pageLabel = typeof c.page === "number" ? ` · p.${c.page}` : "";
      const sourceText = `${c.source}${pageLabel} (chunk #${c.chunk_index})`;
      top.appendChild(el("span", "citation-source", sourceText));

      const pct = Math.max(0, Math.min(100, Math.round((Number(c.similarity_score) || 0) * 100)));
      const scoreWrap = el("div", "citation-score-wrap");
      const bar = el("div", "score-bar");
      const fill = el(
        "div",
        `score-fill${pct < 45 ? " is-low" : pct < 65 ? " is-mid" : ""}`
      );
      fill.style.width = `${pct}%`;
      bar.appendChild(fill);
      scoreWrap.append(bar, el("span", "", `${pct}%`));
      top.appendChild(scoreWrap);

      const snippet = el("p", "citation-snippet", c.snippet || "");

      const foot = el("div", "citation-foot");
      if (typeof c.doc_id === "string" && DOC_ID_RE.test(c.doc_id)) {
        const idBtn = el("button", "doc-id-chip", c.doc_id);
        idBtn.type = "button";
        idBtn.title = "Copy doc_id";
        idBtn.addEventListener("click", () => copyText(c.doc_id, `Copied ${c.doc_id}`));

        const filterBtn = el("button", "link-action", "Filter this doc");
        filterBtn.type = "button";
        filterBtn.addEventListener("click", () => {
          setFilterDocId(c.doc_id);
          dom.questionInput.focus();
        });

        foot.append(idBtn, filterBtn);
      }

      card.append(top, snippet, foot);
      list.appendChild(card);
    }

    details.appendChild(list);
    return details;
  }

  function scrollChatToBottom() {
    dom.chatStream.scrollTop = dom.chatStream.scrollHeight;
  }

  async function handleQuerySubmit(event) {
    event.preventDefault();
    if (state.isQuerying) return;

    const cleaned = sanitizeQuestion(dom.questionInput.value);
    if (cleaned.length < MIN_QUESTION_LEN) {
      setQueryError(`Please enter at least ${MIN_QUESTION_LEN} non-whitespace characters.`);
      dom.questionInput.focus();
      return;
    }
    if (cleaned.length > MAX_QUESTION_LEN) {
      setQueryError(`Question must be ${MAX_QUESTION_LEN} characters or fewer.`);
      return;
    }

    const docIdFilter = state.activeFilterDocId || "";
    if (docIdFilter && !DOC_ID_RE.test(docIdFilter)) {
      setQueryError("Selected doc_id filter is invalid.");
      return;
    }

    const topKRaw = dom.topKSelect.value;
    const payload = { question: cleaned };
    if (docIdFilter) payload.doc_id = docIdFilter;
    if (topKRaw) {
      const k = Number.parseInt(topKRaw, 10);
      if (Number.isInteger(k) && k >= 1 && k <= 10) {
        payload.top_k = k;
      }
    }

    setQueryError("");
    dom.chatEmptyState.hidden = true;
    dom.clearChatBtn.hidden = false;

    // Trim oldest items if session history grows very large.
    while (state.historyCount >= MAX_HISTORY_ITEMS) {
      const firstExchange = dom.chatStream.querySelector(".exchange");
      if (!firstExchange) break;
      firstExchange.remove();
      state.historyCount -= 1;
    }

    const exchange = el("div", "exchange");
    exchange.appendChild(el("div", "q-bubble", cleaned));

    const metaParts = [];
    if (docIdFilter) metaParts.push(`doc: ${docIdFilter.slice(0, 8)}`);
    if (payload.top_k) metaParts.push(`top_k: ${payload.top_k}`);
    if (metaParts.length) {
      exchange.appendChild(el("div", "q-meta", metaParts.join(" · ")));
    }

    const answerCard = el("div", "a-card");
    const typing = el("div", "typing");
    typing.append(
      el("span", "typing-dot"),
      el("span", "typing-dot"),
      el("span", "typing-dot"),
      el("span", "", "Retrieving & generating…")
    );
    answerCard.appendChild(typing);
    exchange.appendChild(answerCard);

    dom.chatStream.appendChild(exchange);
    state.historyCount += 1;
    dom.questionInput.value = "";
    updateCharCounter();
    autoResizeTextarea();
    scrollChatToBottom();

    const controller = new AbortController();
    state.queryController = controller;
    setQueryBusy(true);

    try {
      const response = await fetchWithTimeout(
        "/query",
        {
          method: "POST",
          headers: buildHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify(payload),
        },
        TIMEOUT_QUERY_MS,
        controller.signal
      );
      const data = await readJsonSafe(response);
      answerCard.textContent = "";

      if (!response.ok || !data) {
        const msg = formatApiError(response, data);
        answerCard.classList.add("is-error");
        answerCard.appendChild(el("p", "a-error-text", msg));
        if (response.status === 401) promptApiKey(msg);
        return;
      }

      const head = el("div", "a-head");
      const headLeft = el("div", "a-head-left");
      const badge = data.grounded
        ? el("span", "badge badge-ok", "Grounded")
        : el("span", "badge badge-warn", "No Match / Fallback");
      headLeft.appendChild(badge);

      const latencyText =
        typeof data.latency_ms === "number" ? `${Math.round(data.latency_ms)} ms` : "";
      const chunksCount = typeof data.retrieved_chunks === "number" ? data.retrieved_chunks : 0;
      const metaEl = el(
        "span",
        "a-meta",
        [data.model, `${chunksCount} chunks`, latencyText].filter(Boolean).join(" · ")
      );
      const reqId = response.headers.get("X-Request-ID");
      if (reqId) metaEl.title = `X-Request-ID: ${reqId}`;
      headLeft.appendChild(metaEl);

      const copyBtn = el("button", "subtle-icon-btn", "Copy");
      copyBtn.type = "button";
      copyBtn.title = "Copy answer text";
      copyBtn.addEventListener("click", () => copyText(data.answer || "", "Answer copied."));

      head.append(headLeft, copyBtn);

      const body = el("div", "a-body");
      body.appendChild(renderMarkdownSafe(data.answer || ""));

      answerCard.append(head, body);

      if (Array.isArray(data.citations) && data.citations.length > 0) {
        answerCard.appendChild(buildCitationsElement(data.citations));

        // Silently register cited docs not yet known in this browser so user can filter/delete.
        for (const c of data.citations) {
          if (
            c &&
            typeof c.doc_id === "string" &&
            DOC_ID_RE.test(c.doc_id) &&
            !state.docs.some((d) => d.doc_id === c.doc_id)
          ) {
            upsertLocalDoc({
              doc_id: c.doc_id,
              filename: typeof c.source === "string" ? c.source : c.doc_id,
              chunks: null,
              last_status: "seen",
              updated_at: new Date().toISOString(),
            });
          }
        }
      }
    } catch (err) {
      answerCard.textContent = "";
      if (err.isCancelled) {
        answerCard.classList.remove("is-error");
        answerCard.appendChild(el("p", "muted small", "Request cancelled."));
      } else {
        answerCard.classList.add("is-error");
        answerCard.appendChild(el("p", "a-error-text", err.message || "Query failed."));
      }
    } finally {
      state.queryController = null;
      setQueryBusy(false);
      scrollChatToBottom();
      dom.questionInput.focus();
    }
  }

  // --- Wire Events ---
  function bindEvents() {
    dom.themeToggle.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });

    dom.healthPill.addEventListener("click", () => checkHealth(true));
    dom.refreshHealthBtn.addEventListener("click", () => checkHealth(true));
    dom.offlineRetryBtn.addEventListener("click", () => checkHealth(true));

    // API Key drawer
    dom.apiKeyToggle.addEventListener("click", () => {
      const opening = dom.apiKeyDrawer.hidden;
      dom.apiKeyDrawer.hidden = !opening;
      dom.apiKeyToggle.setAttribute("aria-expanded", String(opening));
      if (opening) {
        dom.apiKeyHint.hidden = true;
        dom.apiKeyInput.focus();
      }
    });

    dom.apiKeyVisibility.addEventListener("click", () => {
      const show = dom.apiKeyInput.type === "password";
      dom.apiKeyInput.type = show ? "text" : "password";
      dom.apiKeyVisibility.textContent = show ? "Hide" : "Show";
      dom.apiKeyVisibility.setAttribute("aria-label", show ? "Hide API key" : "Show API key");
    });

    dom.apiKeyForm.addEventListener("submit", (e) => {
      e.preventDefault();
      state.apiKey = dom.apiKeyInput.value.trim();
      if (state.apiKey) {
        safeStorageSet(window.sessionStorage, SESSION_API_KEY, state.apiKey);
        showToast("API key saved for this browser tab.", "ok");
      } else {
        safeStorageRemove(window.sessionStorage, SESSION_API_KEY);
        showToast("API key cleared.", "info");
      }
      dom.apiKeyHint.hidden = true;
      dom.apiKeyDrawer.hidden = true;
      dom.apiKeyToggle.setAttribute("aria-expanded", "false");
      updateApiKeyUi();
    });

    dom.apiKeyClear.addEventListener("click", () => {
      state.apiKey = "";
      safeStorageRemove(window.sessionStorage, SESSION_API_KEY);
      dom.apiKeyHint.hidden = true;
      updateApiKeyUi();
      showToast("API key cleared.", "info");
    });

    // Dropzone & file input
    dom.dropzone.addEventListener("click", () => {
      if (!state.isUploading) dom.fileInput.click();
    });
    dom.dropzone.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && !state.isUploading) {
        e.preventDefault();
        dom.fileInput.click();
      }
    });
    dom.fileInput.addEventListener("change", (e) => handleFiles(e.target.files));

    ["dragenter", "dragover"].forEach((evt) => {
      dom.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        if (!state.isUploading) dom.dropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      dom.dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dom.dropzone.classList.remove("is-dragover");
      });
    });
    dom.dropzone.addEventListener("drop", (e) => {
      if (e.dataTransfer && e.dataTransfer.files) {
        handleFiles(e.dataTransfer.files);
      }
    });

    // Prevent browser from accidentally navigating when dropping a file outside dropzone.
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => {
      if (!dom.dropzone.contains(e.target)) {
        e.preventDefault();
      }
    });

    // Doc list controls
    dom.docSearchInput.addEventListener("input", (e) => {
      state.docSearch = e.target.value;
      renderDocs();
    });

    dom.clearLocalDocsBtn.addEventListener("click", () => {
      state.docs = [];
      saveDocs();
      setFilterDocId("");
      showToast("Local document list cleared.", "info");
    });

    // Manual doc ID controls
    const getValidatedManualId = () => {
      const value = dom.manualDocInput.value.trim();
      if (!DOC_ID_RE.test(value)) {
        dom.manualDocError.textContent = "Enter 8–64 characters using 0-9, a-f, A-F, _, or -.";
        dom.manualDocError.hidden = false;
        return null;
      }
      dom.manualDocError.hidden = true;
      return value;
    };

    dom.manualDocForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const id = getValidatedManualId();
      if (!id) return;
      setFilterDocId(id);
      showToast(`Filtering queries to ${id}.`, "info");
      dom.questionInput.focus();
    });

    dom.manualFilterBtn.addEventListener("click", () => {
      const id = getValidatedManualId();
      if (!id) return;
      setFilterDocId(id);
      showToast(`Filtering queries to ${id}.`, "info");
      dom.questionInput.focus();
    });

    dom.manualDeleteBtn.addEventListener("click", () => {
      const id = getValidatedManualId();
      if (!id) return;
      const btn = dom.manualDeleteBtn;
      if (btn.dataset.confirmId === id) {
        btn.dataset.confirmId = "";
        btn.textContent = "Delete";
        btn.className = "btn btn-sm btn-danger-ghost";
        executeDelete(id);
        dom.manualDocInput.value = "";
      } else {
        btn.dataset.confirmId = id;
        btn.textContent = "Confirm?";
        btn.className = "btn btn-sm btn-danger-solid";
        window.setTimeout(() => {
          if (btn.dataset.confirmId === id) {
            btn.dataset.confirmId = "";
            btn.textContent = "Delete";
            btn.className = "btn btn-sm btn-danger-ghost";
          }
        }, 5000);
      }
    });

    dom.manualDocInput.addEventListener("input", () => {
      dom.manualDocError.hidden = true;
      dom.manualDeleteBtn.dataset.confirmId = "";
      dom.manualDeleteBtn.textContent = "Delete";
      dom.manualDeleteBtn.className = "btn btn-sm btn-danger-ghost";
    });

    // Query & composer controls
    dom.filterDocSelect.addEventListener("change", (e) => {
      setFilterDocId(e.target.value);
    });
    dom.clearFilterBtn.addEventListener("click", () => setFilterDocId(""));

    dom.questionInput.addEventListener("input", () => {
      setQueryError("");
      updateCharCounter();
      autoResizeTextarea();
    });

    dom.questionInput.addEventListener("keydown", (e) => {
      // Guard against IME composition submitting mid-character (CJK / Indic / accented input).
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        dom.queryForm.requestSubmit();
      }
    });

    dom.queryForm.addEventListener("submit", handleQuerySubmit);

    dom.stopBtn.addEventListener("click", () => {
      if (state.queryController) {
        state.queryController.abort();
      }
    });

    dom.clearChatBtn.addEventListener("click", () => {
      dom.chatStream.querySelectorAll(".exchange").forEach((n) => n.remove());
      state.historyCount = 0;
      dom.chatEmptyState.hidden = false;
      dom.clearChatBtn.hidden = true;
    });

    dom.chatTips.addEventListener("click", (e) => {
      const chip = e.target.closest(".tip-chip");
      if (!chip || state.isQuerying) return;
      dom.questionInput.value = chip.dataset.prompt || "";
      updateCharCounter();
      autoResizeTextarea();
      dom.questionInput.focus();
    });
  }

  // --- Bootstrap ---
  initTheme();
  updateApiKeyUi();
  renderDocs();
  renderFilterOptions();
  updateCharCounter();
  bindEvents();
  checkHealth(false);
})();
