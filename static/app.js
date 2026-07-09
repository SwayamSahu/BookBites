/* BookBites frontend: library management, upload with progress polling,
   reader with search-highlight overlays positioned from normalized bboxes. */

const $ = (sel) => document.querySelector(sel);

const state = {
  bookId: null,
  book: null,
  currentPage: null,
  matches: [],
  activeMatch: -1,
  pollTimer: null,
};

// ---------- library ----------

async function loadLibrary() {
  const books = await fetch("/api/books").then((r) => r.json());
  const list = $("#book-list");
  list.innerHTML = "";
  if (!books.length) {
    list.innerHTML = '<p style="color:var(--muted);font-size:14px">No books yet — create one above.</p>';
    return;
  }
  for (const b of books) {
    const card = document.createElement("div");
    card.className = "book-card";
    card.innerHTML = `
      <span class="title"></span>
      <span class="meta">${b.pages_done ?? 0}/${b.page_count ?? 0} pages ready</span>
      <button class="delete" title="Delete book">✕</button>`;
    card.querySelector(".title").textContent = b.title;
    card.addEventListener("click", () => openBook(b.id));
    card.querySelector(".delete").addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete "${b.title}" and all its pages?`)) return;
      await fetch(`/api/books/${b.id}`, { method: "DELETE" });
      loadLibrary();
    });
    list.appendChild(card);
  }
}

$("#create-book-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = new FormData();
  form.append("title", $("#book-title").value);
  form.append("lang", $("#book-lang").value);
  const { id } = await fetch("/api/books", { method: "POST", body: form }).then((r) => r.json());
  $("#book-title").value = "";
  openBook(id);
});

// ---------- book / reader ----------

async function openBook(id) {
  state.bookId = id;
  state.matches = [];
  state.activeMatch = -1;
  $("#search-input").value = "";
  $("#search-results").innerHTML = "";
  $("#search-summary").textContent = "";
  $("#library-view").hidden = true;
  $("#book-view").hidden = false;
  $("#export-pdf").href = `/api/books/${id}/export/pdf`;
  await refreshBook();
  const first = firstDonePage();
  showPage(first ? first.page_number : null);
  startPolling();
}

async function refreshBook() {
  state.book = await fetch(`/api/books/${state.bookId}`).then((r) => r.json());
  $("#book-view-title").textContent = state.book.title;
  updateBanner();
  updatePageIndicator();
}

function donePages() {
  return (state.book?.pages ?? []).filter((p) => p.status === "done");
}
function firstDonePage() {
  return donePages()[0] ?? null;
}

function updateBanner() {
  const pages = state.book?.pages ?? [];
  const pending = pages.filter((p) => p.status === "pending" || p.status === "processing").length;
  const errors = pages.filter((p) => p.status === "error").length;
  const lowQuality = pages.filter((p) => p.status === "done" && !p.quality_ok).length;
  const banner = $("#processing-banner");
  const parts = [];
  if (pending) parts.push(`⏳ Processing ${pending} page${pending > 1 ? "s" : ""}…`);
  if (errors) parts.push(`⚠️ ${errors} page${errors > 1 ? "s" : ""} failed`);
  if (lowQuality) parts.push(`📷 ${lowQuality} page${lowQuality > 1 ? "s look" : " looks"} blurry — consider retaking`);
  banner.textContent = parts.join("   ·   ");
  banner.hidden = parts.length === 0;
}

function startPolling() {
  stopPolling();
  state.pollTimer = setInterval(async () => {
    const before = donePages().length;
    await refreshBook();
    const after = donePages().length;
    const pages = state.book.pages ?? [];
    const pending = pages.some((p) => p.status === "pending" || p.status === "processing");
    if (after > before && state.currentPage == null) {
      showPage(firstDonePage().page_number);
    }
    if (!pending) stopPolling();
  }, 1500);
}
function stopPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = null;
}

$("#back-btn").addEventListener("click", () => {
  stopPolling();
  $("#book-view").hidden = true;
  $("#library-view").hidden = false;
  loadLibrary();
});

// ---------- upload ----------

async function uploadFiles(bookId, files) {
  const form = new FormData();
  for (const f of files) form.append("files", f);
  const data = await fetch(`/api/books/${bookId}/pages`, {
    method: "POST",
    body: form,
  }).then((r) => r.json());
  if (data.rejected?.length) {
    alert(
      "Some files could not be added:\n" +
        data.rejected.map((r) => `• ${r.filename}: ${r.error}`).join("\n")
    );
  }
  return data;
}

$("#page-files").addEventListener("change", async (e) => {
  const files = e.target.files;
  if (!files.length) return;
  await uploadFiles(state.bookId, files);
  e.target.value = "";
  await refreshBook();
  startPolling();
});

// One-click PDF -> ebook from the library view: create a book named after
// the file, upload it, and open the reader while pages process.
$("#pdf-quick").addEventListener("change", async (e) => {
  const files = e.target.files;
  if (!files.length) return;
  const title = files[0].name.replace(/\.pdf$/i, "") || "Imported PDF";
  const form = new FormData();
  form.append("title", title);
  form.append("lang", $("#book-lang").value);
  const { id } = await fetch("/api/books", { method: "POST", body: form }).then((r) => r.json());
  const data = await uploadFiles(id, files);
  e.target.value = "";
  if (!data.accepted?.length) {
    // Nothing usable in the upload (e.g. password-protected): drop the empty book.
    await fetch(`/api/books/${id}`, { method: "DELETE" });
    loadLibrary();
    return;
  }
  openBook(id);
});

// ---------- page display ----------

function updatePageIndicator() {
  const done = donePages();
  const idx = done.findIndex((p) => p.page_number === state.currentPage);
  $("#page-indicator").textContent = done.length
    ? `Page ${idx + 1} of ${done.length}`
    : "No pages yet";
}

function showPage(pageNumber) {
  state.currentPage = pageNumber;
  const img = $("#page-image");
  const empty = $("#empty-state");
  const wrap = $("#page-wrap");
  if (pageNumber == null) {
    wrap.style.display = "none";
    empty.style.display = "block";
    $("#delete-page").disabled = true;
    updatePageIndicator();
    return;
  }
  empty.style.display = "none";
  wrap.style.display = "block";
  $("#delete-page").disabled = false;
  img.onload = () => renderHighlights();
  img.src = `/api/books/${state.bookId}/pages/${pageNumber}/image?t=${Date.now()}`;
  updatePageIndicator();
}

function stepPage(delta) {
  const done = donePages();
  if (!done.length) return;
  const idx = done.findIndex((p) => p.page_number === state.currentPage);
  const next = done[Math.min(done.length - 1, Math.max(0, idx + delta))];
  if (next && next.page_number !== state.currentPage) showPage(next.page_number);
}
$("#prev-page").addEventListener("click", () => stepPage(-1));
$("#next-page").addEventListener("click", () => stepPage(1));

$("#delete-page").addEventListener("click", async () => {
  if (state.currentPage == null) return;
  const pageNumber = state.currentPage;
  if (!confirm(`Delete page ${pageNumber}? This can't be undone.`)) return;
  const res = await fetch(`/api/books/${state.bookId}/pages/${pageNumber}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    alert("Could not delete this page.");
    return;
  }
  state.currentPage = null;
  state.matches = [];
  state.activeMatch = -1;
  await refreshBook();
  const first = firstDonePage();
  showPage(first ? first.page_number : null);
  // Page numbers after the deleted one shift down; re-run any active search.
  const q = $("#search-input").value.trim();
  if (q) runSearch(q);
});

// ---------- search ----------

let searchTimer = null;
$("#search-input").addEventListener("input", (e) => {
  clearTimeout(searchTimer);
  const q = e.target.value.trim();
  searchTimer = setTimeout(() => runSearch(q), 250);
});

async function runSearch(q) {
  if (!q) {
    state.matches = [];
    state.activeMatch = -1;
    $("#search-results").innerHTML = "";
    $("#search-summary").textContent = "";
    renderHighlights();
    return;
  }
  const data = await fetch(
    `/api/books/${state.bookId}/search?q=${encodeURIComponent(q)}`
  ).then((r) => r.json());
  state.matches = data.matches;
  state.activeMatch = -1;
  const pagesWithHits = new Set(data.matches.map((m) => m.page_number)).size;
  $("#search-summary").textContent = data.total
    ? `${data.total} match${data.total > 1 ? "es" : ""} on ${pagesWithHits} page${pagesWithHits > 1 ? "s" : ""}`
    : "No matches";
  const results = $("#search-results");
  results.innerHTML = "";
  data.matches.forEach((m, i) => {
    const item = document.createElement("div");
    item.className = "result-item";
    item.innerHTML = `<div class="page-label">Page ${m.page_number}</div><div>${m.snippet}</div>`;
    item.addEventListener("click", () => goToMatch(i));
    results.appendChild(item);
  });
  if (data.matches.length) goToMatch(0);
  else renderHighlights();
}

function goToMatch(index) {
  state.activeMatch = index;
  const match = state.matches[index];
  document.querySelectorAll(".result-item").forEach((el, i) =>
    el.classList.toggle("active", i === index)
  );
  const activeEl = document.querySelectorAll(".result-item")[index];
  if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
  if (match.page_number !== state.currentPage) {
    showPage(match.page_number); // renderHighlights fires on image load
  } else {
    renderHighlights();
  }
}

function renderHighlights() {
  const layer = $("#highlight-layer");
  layer.innerHTML = "";
  const img = $("#page-image");
  if (!img.clientWidth) return;
  const active = state.matches[state.activeMatch];
  state.matches.forEach((m, i) => {
    if (m.page_number !== state.currentPage) return;
    for (const box of m.boxes) {
      const div = document.createElement("div");
      div.className = "highlight-box" + (m === active ? " current" : "");
      div.style.left = box.x * 100 + "%";
      div.style.top = box.y * 100 + "%";
      div.style.width = box.w * 100 + "%";
      div.style.height = box.h * 100 + "%";
      layer.appendChild(div);
    }
  });
  const currentBox = layer.querySelector(".current");
  if (currentBox) currentBox.scrollIntoView({ block: "center", behavior: "smooth" });
}

window.addEventListener("resize", () => renderHighlights());

// keyboard: n / p for next/prev match
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "n" && state.matches.length)
    goToMatch(Math.min(state.matches.length - 1, state.activeMatch + 1));
  if (e.key === "p" && state.matches.length)
    goToMatch(Math.max(0, state.activeMatch - 1));
  if (e.key === "ArrowRight") stepPage(1);
  if (e.key === "ArrowLeft") stepPage(-1);
});

loadLibrary();
