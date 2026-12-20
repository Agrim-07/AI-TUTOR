// Web chat client. Model text is always inserted with textContent (never innerHTML) to prevent XSS.
"use strict";

const chat = document.getElementById("chat");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const sendButton = document.getElementById("send");
const fileInput = document.getElementById("file");
const attachButton = document.getElementById("attach");

// Identity: today an anonymous per-browser device id (local demo only). Phase 2 replaces this with a
// server-side sign-in session (OIDC); only identityHeaders() and the server's IdentityResolver change.
function identityHeaders() {
  return { "X-Tutor-Device": userId() };
}

async function download(kind) {
  const res = await fetch("/api/export/" + kind, { headers: identityHeaders() });
  if (!res.ok) { addBubble("tutor", "Could not build the PDF yet (" + res.status + ")."); return; }
  const name = (res.headers.get("Content-Disposition") || "").match(/filename="([^"]+)"/);
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name ? name[1] : kind + ".pdf";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function userId() {
  let id = localStorage.getItem("tutor_user_id");
  if (!id) {
    id = "web_" + crypto.randomUUID().replace(/-/g, "");
    localStorage.setItem("tutor_user_id", id);
  }
  return id;
}

function addBubble(role, text) {
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

// The check question the user can see. Every message says which question it replies to, so the tutor
// never grades text that was written before a question appeared.
let questionOnScreen = "";

function addButtons(bubble, labels, questionId) {
  if (!labels || labels.length === 0) return;
  const row = document.createElement("div");
  row.className = "buttons";
  for (const label of labels) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.addEventListener("click", () => send(label, questionId));
    row.appendChild(b);
  }
  bubble.appendChild(row);
}

function clearThinking(ctx) {
  if (ctx.thinking) { ctx.thinking.remove(); ctx.thinking = null; }
}

function handleEvent(event, ctx) {
  clearThinking(ctx);
  if (event.type === "delta") {
    if (!ctx.streaming) ctx.streaming = addBubble("tutor streaming", "");
    ctx.streaming.textContent += event.text;
  } else if (event.type === "reply") {
    if (ctx.streaming) { ctx.streaming.classList.remove("streaming"); ctx.streaming = null; }
    if (event.question_id) questionOnScreen = event.question_id;
    addButtons(addBubble("tutor", event.text), event.buttons, event.question_id);
  } else if (event.type === "done" && ctx.streaming) {
    ctx.streaming.classList.remove("streaming");
  }
  chat.scrollTop = chat.scrollHeight;
}

async function readEvents(res, ctx) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, cut);
      buffer = buffer.slice(cut + 2);
      if (frame.startsWith("data: ")) handleEvent(JSON.parse(frame.slice(6)), ctx);
    }
  }
}

async function post(url, init, waitingText) {
  sendButton.disabled = true;
  const ctx = { streaming: null, thinking: waitingText ? addBubble("tutor thinking", waitingText) : null };
  try {
    const res = await fetch(url, init);
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      addBubble("tutor", typeof body.detail === "string" ? body.detail : "Request failed (" + res.status + ").");
      return;
    }
    await readEvents(res, ctx);
  } catch (err) {
    addBubble("tutor", "Connection problem. Is the tutor still running?");
  } finally {
    clearThinking(ctx);
    sendButton.disabled = false;
    input.focus();
    refreshPanel();
  }
}

function send(text, questionId) {
  if (text) addBubble("me", text);
  return post("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...identityHeaders() },
    body: JSON.stringify({ message: text, reply_to: questionId || questionOnScreen }),
  }, text ? "Thinking… (local model; a reply can take a few minutes on a CPU)" : null);
}

function uploadFile(file) {
  addBubble("me", "📎 " + file.name);
  const form = new FormData();
  form.append("file", file);
  return post("/api/upload", { method: "POST", body: form, headers: identityHeaders() }, "Reading your file…");
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function layerClass(layer) {
  const letter = (layer || "").charAt(0);
  return "ABCD".includes(letter) && layer.charAt(1) === ":" ? "layer" + letter : "";
}

function renderMap(map) {
  const root = document.getElementById("tab-map");
  root.replaceChildren();
  if (!map) { root.append(el("div", "muted", "No syllabus yet.")); return; }
  const c = map.counts;
  root.append(el("div", "muted small", `${c.total} concepts · ${c["taught"] + c["practised"]} covered · progress and retention shown separately`));
  for (const unit of map.units) {
    root.append(el("div", "unit", unit.unit));
    for (const topic of unit.topics) {
      root.append(el("div", "topic", topic.topic));
      for (const concept of topic.concepts) {
        if (!concept.subtopic && topic.concepts.length === 1 && concept.progress === "not started") continue;
        const row = el("div", "concept");
        row.append(el("span", "", concept.subtopic || "(whole topic)"));
        const tags = el("span", "tags");
        if (concept.origin !== "official") tags.append(el("span", "tag origin", concept.origin));
        tags.append(el("span", "tag " + concept.progress.replace(" ", "-"), concept.progress));
        tags.append(el("span", "tag " + layerClass(concept.layer), concept.layer.startsWith("not") ? "layer ?" : concept.layer.slice(0, 1)));
        row.append(tags);
        root.append(row);
      }
    }
  }
}

function renderPlan(plan) {
  const root = document.getElementById("tab-plan");
  root.replaceChildren();
  if (!plan) { root.append(el("div", "muted", "No plan yet.")); return; }
  for (const note of plan.notes) root.append(el("div", "muted small", note));
  for (const day of plan.days.slice(0, 14)) {
    root.append(el("div", "day", new Date(day.day + "T00:00").toDateString()));
    for (const item of day.items) {
      root.append(el("div", "item", `${item.kind === "learn" ? "📖" : item.kind === "skim" ? "👀" : "🔁"} ${item.title} · ${item.minutes}m`));
    }
  }
  if (plan.skipped.length) root.append(el("div", "muted small", "Skipped for time: " + plan.skipped.join(", ")));
}

// While the background analysis runs, keep the panel current without waiting for the next message.
const ANALYSIS_POLL_MS = 5000;
let analysisTimer = null;

async function refreshPanel() {
  clearTimeout(analysisTimer);
  try {
    const res = await fetch("/api/subject", { headers: identityHeaders() });
    if (!res.ok) return;
    const view = await res.json();
    document.getElementById("subject-badge").textContent = view.active || "";
    document.getElementById("analysis").textContent = view.active ? "Deep analysis: " + (view.analysis || "none") : "";
    if (view.analysis === "queued" || view.analysis === "running") {
      clearTimeout(analysisTimer);
      analysisTimer = setTimeout(refreshPanel, ANALYSIS_POLL_MS);
    }
    const pyq = view.pyq || {};
    for (const kind of ["notes", "qa", "pyq", "solutions"]) {
      const link = document.getElementById("dl-" + kind);
      link.hidden = !view.active || ((kind === "pyq" || kind === "solutions") && !pyq.in_scope);
      link.dataset.kind = kind;
    }
    document.getElementById("pyq-status").textContent = pyq.papers
      ? `PYQs: ${pyq.papers} paper(s), ${pyq.in_scope} in syllabus, ${pyq.not_in_syllabus} not, `
        + `${pyq.to_review} to review · mapping ${(pyq.mapping || {}).status || "none"} · ${pyq.solved} solved`
      : "";
    renderMap(view.map);
    renderPlan(view.plan);
  } catch (err) { /* panel is optional */ }
}

for (const tab of document.querySelectorAll(".tabs button")) {
  tab.addEventListener("click", () => {
    for (const other of document.querySelectorAll(".tabs button")) other.classList.toggle("active", other === tab);
    document.getElementById("tab-map").hidden = tab.dataset.tab !== "map";
    document.getElementById("tab-plan").hidden = tab.dataset.tab !== "plan";
  });
}

for (const kind of ["notes", "qa", "pyq", "solutions"]) {
  document.getElementById("dl-" + kind).addEventListener("click", (e) => { e.preventDefault(); download(kind); });
}

attachButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) uploadFile(fileInput.files[0]);
  fileInput.value = "";
});

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  send(text);
});

async function checkHosted() {
  try {
    const health = await (await fetch("/api/health")).json();
    const jobs = Object.keys(health.hosted_jobs || {});
    const banner = document.getElementById("hosted-banner");
    if (jobs.length) {
      banner.textContent = "Privacy notice: hosted models are enabled, so text for these steps leaves this computer: "
        + jobs.join(", ") + ". Local-only mode keeps everything on your machine.";
      banner.hidden = false;
    }
  } catch (err) { /* health is optional */ }
}

checkHosted();
send(""); // greet / resume on load
