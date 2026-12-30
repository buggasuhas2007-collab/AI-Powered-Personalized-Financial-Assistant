const API_BASE = "http://127.0.0.1:8000";

const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const hitlBanner = document.getElementById("hitlBanner");

function getSessionId() {
  return document.getElementById("sessionIdInput").value.trim() || "default";
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, m => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[m]));
}

function formatBasicMarkdown(text) {
  return escapeHtml(text)
    .replace(/\*\*(.*?)\*\*/g, "<strong class='text-white font-semibold'>$1</strong>")
    .replace(/\*(.*?)\*/g, "<em>$1</em>")
    .replace(/\n/g, "<br>");
}

function appendMessage(role, htmlContent, intentBadge = null) {
  const wrapper = document.createElement("div");
  wrapper.className = role === "user" ? "flex justify-end" : "flex justify-start";

  const bubble = document.createElement("div");
  bubble.className = role === "user"
    ? "max-w-xl bg-emerald-600/20 border border-emerald-500/30 text-slate-100 rounded-xl px-4 py-2.5 text-sm"
    : "max-w-2xl bg-slate-900 border border-slate-800 text-slate-200 rounded-xl px-4 py-3 text-sm leading-relaxed";

  const body = document.createElement("div");
  body.className = "msg-body";
  body.innerHTML = htmlContent;
  bubble.appendChild(body);

  if (intentBadge) {
    const badge = document.createElement("div");
    badge.className = "msg-badge mt-2 text-[10px] uppercase tracking-wider text-slate-500";
    badge.textContent = `intent: ${intentBadge}`;
    bubble.appendChild(badge);
  }

  wrapper.appendChild(bubble);
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return bubble;
}

function renderSidebar({ user_profile, expenses, budget }) {
  const total = budget?.total_spent ?? 0;
  document.getElementById("totalSpent").textContent = `$${Number(total).toFixed(2)}`;
  const catEl = document.getElementById("budgetCategories");
  const entries = Object.entries(budget?.categories || {});
  catEl.innerHTML = entries.length
    ? entries.map(([k, v]) => `
        <div class="flex justify-between">
          <span class="capitalize text-slate-300">${escapeHtml(k)}</span>
          <span class="text-slate-200 font-medium">$${Number(v).toFixed(2)}</span>
        </div>`).join("")
    : "No expenses logged yet.";

  const profEl = document.getElementById("profileBox");
  const pEntries = Object.entries(user_profile || {});
  profEl.innerHTML = pEntries.length
    ? pEntries.map(([k, v]) => `
        <div class="flex justify-between gap-2">
          <span class="capitalize text-slate-500">${escapeHtml(k.replace("_", " "))}</span>
          <span class="text-slate-200 text-right">${escapeHtml(v)}</span>
        </div>`).join("")
    : "Not set yet.";

  const expEl = document.getElementById("expensesList");
  const list = expenses || [];
  expEl.innerHTML = list.length
    ? list.slice(0, 8).map(e => `
        <div class="flex justify-between items-start border-b border-slate-800/70 pb-1.5">
          <div>
            <div class="capitalize text-slate-200 font-medium">${escapeHtml(e.category)}</div>
            ${e.description ? `<div class="text-[11px] text-slate-500">${escapeHtml(e.description)}</div>` : ""}
          </div>
          <span class="text-emerald-400 font-medium">$${Number(e.amount).toFixed(2)}</span>
        </div>`).join("")
    : "None yet.";
}

async function loadInitialData() {
  const sid = getSessionId();
  try {
    const [profRes, expRes] = await Promise.all([
      fetch(`${API_BASE}/api/profile/${encodeURIComponent(sid)}`),
      fetch(`${API_BASE}/api/expenses/${encodeURIComponent(sid)}`)
    ]);
    const user_profile = await profRes.json();
    const expData = await expRes.json();
    renderSidebar({ user_profile, expenses: expData.expenses, budget: expData.budget });
  } catch (err) {
    console.error("Failed to load initial data:", err);
  }
}

async function fetchStock() {
  const sym = document.getElementById("stockInput").value.trim().toUpperCase();
  const out = document.getElementById("stockResult");
  if (!sym) return;
  out.textContent = `Fetching ${sym}...`;
  try {
    const res = await fetch(`${API_BASE}/api/stock/${encodeURIComponent(sym)}`);
    const data = await res.json();
    if (!res.ok) {
      out.innerHTML = `<span class="text-rose-400">${escapeHtml(data.detail || "Error")}</span>`;
      return;
    }
    const badge = data.cached
      ? `<span class="text-amber-400">cached (${data.cache_age_sec}s)</span>`
      : `<span class="text-emerald-400">live</span>`;
    out.innerHTML = `
      <div class="flex items-baseline justify-between mt-1">
        <span class="text-base font-bold text-white">$${data.price.toFixed(2)}</span>
        <span class="text-slate-300">${escapeHtml(data.change_percent)}</span>
      </div>
      <div class="text-[11px] mt-1">${escapeHtml(data.symbol)} · ${badge}</div>
    `;
  } catch (err) {
    out.innerHTML = `<span class="text-rose-400">Backend unreachable.</span>`;
  }
}

async function resolveHitl(approved) {
  const sid = getSessionId();
  try {
    const res = await fetch(`${API_BASE}/api/hitl/resolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sid, approved })
    });
    const data = await res.json();
    hitlBanner.classList.add("hidden");
    appendMessage("assistant", formatBasicMarkdown(data.reply || "Resolved."), "hitl");
  } catch (err) {
    console.error("HITL resolve failed:", err);
  }
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = messageInput.value.trim();
  if (!text) return;

  messageInput.value = "";
  sendBtn.disabled = true;
  hitlBanner.classList.add("hidden");
  appendMessage("user", escapeHtml(text));

  const assistantBubble = appendMessage("assistant", `<span class="cursor-blink text-emerald-400">▌</span>`);
  const bodyEl = assistantBubble.querySelector(".msg-body");
  let fullText = "";

  try {
    const res = await fetch(`${API_BASE}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: getSessionId(), message: text })
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n\n");
      buffer = lines.pop();

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const payload = JSON.parse(line.slice(6));

        if (payload.type === "token") {
          fullText += payload.content;
          bodyEl.innerHTML = formatBasicMarkdown(fullText) + `<span class="cursor-blink text-emerald-400">▌</span>`;
          chatMessages.scrollTop = chatMessages.scrollHeight;
        } else if (payload.type === "done") {
          bodyEl.innerHTML = formatBasicMarkdown(fullText || "(No response)");
          const badge = document.createElement("div");
          badge.className = "mt-2 text-[10px] uppercase tracking-wider text-slate-500";
          badge.textContent = `intent: ${payload.intent}`;
          assistantBubble.appendChild(badge);

          renderSidebar(payload);
          if (payload.requires_hitl) {
            hitlBanner.classList.remove("hidden");
          }
        } else if (payload.type === "error") {
          bodyEl.innerHTML = `<span class="text-rose-400">Error: ${escapeHtml(payload.content)}</span>`;
        }
      }
    }
  } catch (err) {
    bodyEl.innerHTML = `<span class="text-rose-400">Could not reach backend at ${API_BASE}. Is Uvicorn running?</span>`;
  } finally {
    sendBtn.disabled = false;
    messageInput.focus();
  }
});

loadInitialData();