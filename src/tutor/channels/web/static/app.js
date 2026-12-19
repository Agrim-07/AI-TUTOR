// Web chat client. Model text is always inserted with textContent (never innerHTML) to prevent XSS.
"use strict";

const chat = document.getElementById("chat");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const sendButton = document.getElementById("send");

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

function addButtons(bubble, labels) {
  if (!labels || labels.length === 0) return;
  const row = document.createElement("div");
  row.className = "buttons";
  for (const label of labels) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = label;
    b.addEventListener("click", () => send(label));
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
    addButtons(addBubble("tutor", event.text), event.buttons);
  } else if (event.type === "done" && ctx.streaming) {
    ctx.streaming.classList.remove("streaming");
  }
  chat.scrollTop = chat.scrollHeight;
}

async function send(text) {
  if (text) addBubble("me", text);
  sendButton.disabled = true;
  const ctx = { streaming: null, thinking: text ? addBubble("tutor thinking", "Thinking… (local model; the first reply can take up to a minute)") : null };
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId(), message: text }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      addBubble("tutor", body.detail || "Request failed (" + res.status + ").");
      return;
    }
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
  } catch (err) {
    addBubble("tutor", "Connection problem. Is the tutor still running?");
  } finally {
    clearThinking(ctx);
    sendButton.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  send(text);
});

send(""); // greet / resume on load
