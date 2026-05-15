/*
 * BFS2 training triage board — vanilla JS port of the page-18 reference.
 *
 * Recipe metadata is injected into window.BFS2_RECIPES by the page template.
 * Drag-and-drop, filter, reset, and "copy as markdown" mirror the reference
 * page; persistence is added on top via localStorage.
 */

(function () {
  const LS_KEY = "bfs2_training_state";
  const LS_INITIALS = "bfs2_user_initials";
  const COLUMNS = [
    {
      key: "not-started",
      label: "Not started",
      rationale: "Haven't opened the recipe yet.",
    },
    {
      key: "in-progress",
      label: "In progress",
      rationale: "Working through the steps right now.",
    },
    {
      key: "submitted",
      label: "Submitted",
      rationale: "Filed a completion issue; awaiting verification.",
    },
    {
      key: "verified",
      label: "Verified",
      rationale: "Confirmed by trainer or QC checklist.",
    },
  ];
  const RUNTIME_PTS = { S: 1, M: 2, L: 3 };

  // Map a saved column key back to a known column, falling back to
  // "not-started" if the key is missing or no longer recognized.
  function normalizeColumn(col) {
    return COLUMNS.some((c) => c.key === col) ? col : "not-started";
  }

  // Slugify the modality so it produces a single stable CSS class token
  // (e.g. "lattice light sheet" → "lattice-light-sheet"). Without this,
  // `className = "tag tag-" + r.tag` would emit multiple class tokens for
  // any multi-word modality and break .tag-* styling.
  function slugifyTag(value) {
    return (value || "")
      .replace(/^r-/, "")
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "");
  }

  const recipes = (window.BFS2_RECIPES || []).map((r) => ({
    ...r,
    runtime: r.runtime || "M",
    tag: slugifyTag(r.modality),
  }));

  let state = loadState();
  let activeFilter = null;
  let dragId = null;
  let pendingSubmitSlug = null;

  const board = document.getElementById("board");
  const summary = document.getElementById("summary");
  const filterBadge = document.getElementById("filterBadge");
  const resetBtn = document.getElementById("resetBtn");
  const copyBtn = document.getElementById("copyBtn");
  const bgSeg = document.getElementById("bg-seg");
  const modalBackdrop = document.getElementById("modal-backdrop");
  const modalSlug = document.getElementById("modal-slug");
  const modalNotes = document.getElementById("modal-notes");
  const modalCancel = document.getElementById("modal-cancel");
  const modalSubmit = document.getElementById("modal-submit");

  const colBodies = {};
  const colCounts = {};
  const colFoots = {};

  // Build the four columns
  COLUMNS.forEach((c) => {
    const col = document.createElement("section");
    col.className = "col";
    col.dataset.col = c.key;

    const head = document.createElement("div");
    head.className = "col-head";
    const h3 = document.createElement("h3");
    h3.textContent = c.label;
    const count = document.createElement("span");
    count.className = "count";
    head.append(h3, count);

    const body = document.createElement("div");
    body.className = "col-body";

    const foot = document.createElement("div");
    foot.className = "col-foot";

    col.append(head, body, foot);
    board.appendChild(col);

    colBodies[c.key] = body;
    colCounts[c.key] = count;
    colFoots[c.key] = foot;

    col.addEventListener("dragover", (e) => {
      e.preventDefault();
      e.dataTransfer.dropEffect = "move";
      col.classList.add("dragover");
    });
    col.addEventListener("dragleave", (e) => {
      if (!col.contains(e.relatedTarget)) col.classList.remove("dragover");
    });
    col.addEventListener("drop", (e) => {
      e.preventDefault();
      col.classList.remove("dragover");
      if (!dragId) return;
      moveRecipe(dragId, c.key);
    });
  });

  function loadState() {
    try {
      const raw = localStorage.getItem(LS_KEY);
      if (raw) return JSON.parse(raw);
    } catch (_) {}
    const init = {};
    recipes.forEach((r) => {
      init[r.slug] = "not-started";
    });
    return init;
  }

  function saveState() {
    try {
      localStorage.setItem(LS_KEY, JSON.stringify(state));
    } catch (_) {}
  }

  function moveRecipe(slug, col) {
    if (col === "submitted" && state[slug] !== "submitted") {
      pendingSubmitSlug = slug;
      modalSlug.textContent = slug;
      modalNotes.value = "";
      modalBackdrop.classList.add("on");
      return;
    }
    state[slug] = col;
    saveState();
    render();
  }

  function makeCard(r) {
    const card = document.createElement("article");
    card.className = "ticket";
    card.draggable = true;
    card.dataset.id = r.slug;
    if (activeFilter && r.tag !== activeFilter) card.classList.add("dim");

    const top = document.createElement("div");
    top.className = "ticket-top";
    const tid = document.createElement("span");
    tid.className = "tid";
    tid.textContent = r.slug;
    const tag = document.createElement("button");
    tag.type = "button";
    tag.className = "tag tag-" + r.tag;
    tag.textContent = r.tag;
    tag.addEventListener("click", (e) => {
      e.stopPropagation();
      activeFilter = activeFilter === r.tag ? null : r.tag;
      render();
    });
    const est = document.createElement("span");
    est.className = "est";
    est.textContent = r.runtime;
    top.append(tid, tag, est);

    const title = document.createElement("div");
    title.className = "ttitle";
    const link = document.createElement("a");
    link.href = r.slug + ".html";
    link.textContent = r.title;
    title.appendChild(link);

    const bot = document.createElement("div");
    bot.className = "ticket-bot";
    const owner = document.createElement("span");
    owner.className = "owner";
    owner.textContent = (localStorage.getItem(LS_INITIALS) || "??").slice(0, 2).toUpperCase();
    bot.appendChild(owner);

    card.append(top, title, bot);

    card.addEventListener("dragstart", (e) => {
      dragId = r.slug;
      card.classList.add("dragging");
      e.dataTransfer.effectAllowed = "move";
      e.dataTransfer.setData("text/plain", r.slug);
    });
    card.addEventListener("dragend", () => {
      dragId = null;
      card.classList.remove("dragging");
      document.querySelectorAll(".col.dragover").forEach((el) => el.classList.remove("dragover"));
    });
    return card;
  }

  function render() {
    COLUMNS.forEach((c) => {
      colBodies[c.key].innerHTML = "";
    });
    const counts = {};
    const pts = {};
    COLUMNS.forEach((c) => {
      counts[c.key] = 0;
      pts[c.key] = 0;
    });

    recipes.forEach((r) => {
      // Normalize stale or unknown column keys back to "not-started" so a
      // schema change (e.g. renamed column) doesn't double-count or write
      // counts/pts under an invalid key.
      const col = normalizeColumn(state[r.slug]);
      const body = colBodies[col];
      body.appendChild(makeCard(r));
      counts[col] += 1;
      pts[col] += RUNTIME_PTS[r.runtime] || 0;
    });

    COLUMNS.forEach((c) => {
      colCounts[c.key].textContent = counts[c.key];
      colFoots[c.key].innerHTML =
        "load <b>" + pts[c.key] + " pt" + (pts[c.key] === 1 ? "" : "s") + "</b>";
    });

    if (summary) {
      summary.innerHTML = COLUMNS.map(
        (c) => "<b>" + counts[c.key] + "</b>&nbsp;" + c.key,
      ).join('<span class="dot">·</span>');
    }

    if (activeFilter) {
      filterBadge.textContent = "filter: " + activeFilter + " ×";
      filterBadge.classList.add("on");
    } else {
      filterBadge.classList.remove("on");
    }
  }

  filterBadge.addEventListener("click", () => {
    activeFilter = null;
    render();
  });

  resetBtn.addEventListener("click", () => {
    if (!confirm("Reset training progress for this browser?")) return;
    state = {};
    recipes.forEach((r) => {
      state[r.slug] = "not-started";
    });
    saveState();
    render();
  });

  // Light/dark toggle (page-02 idiom; flips .stage backgrounds only)
  if (bgSeg) {
    bgSeg.addEventListener("change", (e) => {
      const dark = e.target.value === "dark";
      document
        .querySelectorAll(".stage, .artboard .stage")
        .forEach((s) => s.classList.toggle("dark", dark));
    });
  }

  // ── Copy as markdown ─────────────────────────────────────────────
  function buildMarkdown() {
    const lines = [];
    lines.push("# BFS2 training record");
    lines.push("");
    const initials = (localStorage.getItem(LS_INITIALS) || "??").toUpperCase();
    lines.push("Trainee: **" + initials + "**  |  Generated: " + new Date().toISOString().slice(0, 10));
    lines.push("");
    COLUMNS.forEach((c) => {
      // Use the same normalization as render() so a renamed column doesn't
      // silently drop recipes from the exported markdown record while the
      // on-screen board correctly buckets them under "not-started".
      const rows = recipes.filter((r) => normalizeColumn(state[r.slug]) === c.key);
      lines.push("## " + c.label + " (" + rows.length + ")");
      lines.push("");
      lines.push("_" + c.rationale + "_");
      lines.push("");
      rows.forEach((r) => {
        lines.push("- **" + r.slug + "** — " + r.title);
      });
      lines.push("");
    });
    return lines.join("\n");
  }

  let copyTimer = null;
  copyBtn.addEventListener("click", () => {
    const md = buildMarkdown();
    const flash = () => {
      copyBtn.textContent = "Copied ✓";
      copyBtn.classList.add("copied");
      clearTimeout(copyTimer);
      copyTimer = setTimeout(() => {
        copyBtn.textContent = "Copy training record as markdown";
        copyBtn.classList.remove("copied");
      }, 1200);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(md).then(flash, flash);
    } else {
      const ta = document.createElement("textarea");
      ta.value = md;
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
      } catch (e) {}
      document.body.removeChild(ta);
      flash();
    }
  });

  // ── Completion-issue modal ──────────────────────────────────────
  modalCancel.addEventListener("click", () => {
    modalBackdrop.classList.remove("on");
    pendingSubmitSlug = null;
  });
  modalSubmit.addEventListener("click", () => {
    if (!pendingSubmitSlug) {
      modalBackdrop.classList.remove("on");
      return;
    }
    const slug = pendingSubmitSlug;
    const initials = (localStorage.getItem(LS_INITIALS) || "??").toUpperCase();
    const notes = modalNotes.value.trim();
    const params = new URLSearchParams({
      title: "[training] " + slug + " completion (" + initials + ")",
      labels: "training-completion",
      body:
        "Recipe: `" + slug + "`\n" +
        "Trainee initials: **" + initials + "**\n" +
        "Submitted: " + new Date().toISOString() + "\n\n" +
        "## Notes\n\n" + (notes || "_(none)_") + "\n\n" +
        "## Verification checklist\n\nAll items in the recipe page should be ticked off — paste a screenshot or copy the page checkbox state.\n",
    });
    // Only flip the card to "submitted" if the popup actually opened.
    // Browser popup blockers return null/undefined; in that case keep the
    // modal open so the user can retry rather than leaving the board in a
    // submitted state with no issue filed.
    const win = window.open(
      "https://github.com/AllenCell/biofile-segmentation/issues/new?" + params.toString(),
      "_blank",
      "noopener",
    );
    if (!win) {
      alert(
        "Your browser blocked the popup that would open the completion issue. " +
        "Allow popups for this site and click 'Open completion issue' again.",
      );
      return;
    }
    state[slug] = "submitted";
    saveState();
    modalBackdrop.classList.remove("on");
    pendingSubmitSlug = null;
    render();
  });

  // First-visit prompt for initials
  if (!localStorage.getItem(LS_INITIALS)) {
    setTimeout(() => {
      const v = window.prompt(
        "Enter your initials (2 chars) so the training record carries your name:",
        "",
      );
      if (v) localStorage.setItem(LS_INITIALS, v.slice(0, 2).toUpperCase());
      render();
    }, 200);
  }

  render();
})();
