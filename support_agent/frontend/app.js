const $ = (id) => document.getElementById(id);
const paths = {
  headset: '<path d="M3 14v-2a9 9 0 0 1 18 0v4a4 4 0 0 1-4 4h-3"/><rect x="3" y="12" width="4" height="6" rx="2"/><rect x="17" y="12" width="4" height="6" rx="2"/><path d="M11 20h3"/>',
  chat: '<path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5H4l1.5-3.5A8.5 8.5 0 1 1 21 11.5Z"/><path d="M8 11h8m-8 4h5"/>',
  chart: '<path d="M4 4v16h16M9 15v-3m5 3V8m5 7V5"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  history: '<path d="M3 12a9 9 0 1 1 2.7 6.4M3 6v6h6m3-5v5l3 2"/>',
  box: '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Zm-8 4.5 8 4.5 8-4.5M12 12v9M8 5.25l8 4.5"/>',
  swap: '<path d="M4 7h15m-4-4 4 4-4 4M20 17H5m4-4-4 4 4 4"/>',
  wallet: '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M21 10h-6a2 2 0 0 0 0 4h6m-5-2h.01"/>',
  tag: '<path d="M3 4h9l8 8a2 2 0 0 1 0 3l-5 5a2 2 0 0 1-3 0l-9-9V4Zm5 4h.01"/>',
  arrow: '<path d="m9 6 6 6-6 6"/>',
  send: '<path d="m22 2-7 20-4-9-9-4 20-7ZM11 13 22 2"/>',
  activity: '<path d="M2 12h5l3-7 4 14 3-7h5"/>',
  shield: '<path d="m12 22 4-2.5a9 9 0 0 0 4-7.5V6l-8-3-8 3v6a9 9 0 0 0 4 7.5L12 22Z"/><path d="m9 12 2 2 4-4"/>',
  refresh: '<path d="M20 9a8 8 0 1 0 .5 5M20 4v5h-5"/>'
};

function icon(name) {
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + paths[name] + '</svg>';
}

for (const item of document.querySelectorAll("[data-icon]")) item.innerHTML = icon(item.dataset.icon);

let current = null;
let sessions = [];
let busy = false;
let draftModel = "dpo";
const modeNames = { guide: "流程指引", clarify: "澄清条件", unavailable: "自助查询指引" };
const dateFormat = new Intl.DateTimeFormat("zh-CN", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  };
  const response = await fetch("/api" + path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "请求失败，请稍后重试。");
  }
  return response.json();
}

function showError(message = "") {
  $("send-error").textContent = message;
  $("send-error").hidden = !message;
}

function renderSessions() {
  const list = $("sessions");
  list.replaceChildren();
  if (!sessions.length) list.append(element("p", "暂无历史会话", "empty-history"));
  for (const item of sessions) {
    const button = element("button", undefined, "session");
    button.type = "button";
    button.disabled = busy;
    button.title = item.title;
    button.setAttribute("aria-current", String(item.id === current?.id));
    button.append(element("strong", item.title),
      element("small", item.variant.toUpperCase() + " · " + dateFormat.format(new Date(item.updated_at))));
    button.addEventListener("click", () => openSession(item.id));
    list.append(button);
  }
}

function appendMessage(role, message, loading = false) {
  const row = element("div", undefined, "message-row " + role + (loading ? " loading" : ""));
  const avatar = element("span", role === "user" ? "您" : undefined, "message-avatar");
  if (role === "assistant") avatar.innerHTML = icon("headset");
  avatar.setAttribute("aria-hidden", "true");
  row.setAttribute("aria-label", role === "user" ? "您" : "客服");
  row.append(avatar, element("div", message, "bubble"));
  $("messages").append(row);
}

function render(pendingMessage = "") {
  const turns = current?.turns ?? [];
  $("session-title").textContent = current?.title ?? "新会话";
  $("variant").value = current?.variant ?? draftModel;
  $("variant").disabled = !!current || busy;
  $("new-chat").disabled = busy;
  $("send").disabled = busy;
  $("welcome").hidden = !!(turns.length || pendingMessage);
  $("messages").replaceChildren();
  for (const turn of turns) {
    appendMessage("user", turn.message);
    appendMessage("assistant", turn.answer);
  }
  if (pendingMessage) {
    appendMessage("user", pendingMessage);
    appendMessage("assistant", "正在生成回复…", true);
  }
  const last = turns.at(-1);
  $("intent").textContent = last ? (last.classified ? last.state.intent : "未识别") : "待识别";
  $("mode").textContent = last?.classified ? modeNames[last.state.mode] : "—";
  $("rounds").textContent = String(turns.length);
  $("pending-box").hidden = !last?.state.pending;
  $("pending").textContent = last?.state.pending ?? "";
  $("thread").scrollTop = $("thread").scrollHeight;
  renderSessions();
}

function setCurrent(session) {
  current = session;
  if (session) {
    localStorage.setItem("support-session", session.id);
    sessions = [session, ...sessions.filter((item) => item.id !== session.id)]
      .sort((a, b) => b.updated_at.localeCompare(a.updated_at));
  } else {
    localStorage.removeItem("support-session");
  }
}

async function openSession(id) {
  if (busy) return;
  busy = true;
  showError();
  render();
  try {
    setCurrent(await api("/sessions/" + id));
    $("message").value = "";
  } catch (error) {
    showError(error.message);
  } finally {
    busy = false;
    render();
  }
}

$("new-chat").addEventListener("click", () => {
  setCurrent(null);
  showError();
  $("message").value = "";
  render();
  $("message").focus();
});
$("variant").addEventListener("change", (event) => { draftModel = event.target.value; });
for (const button of document.querySelectorAll(".example")) {
  button.addEventListener("click", () => {
    $("message").value = button.dataset.query;
    $("message").focus();
  });
}
$("message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!busy) $("composer").requestSubmit();
  }
});
$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = $("message");
  const message = input.value.trim();
  if (!message || busy) return;
  busy = true;
  input.readOnly = true;
  input.value = "";
  showError();
  render(message);
  try {
    if (!current) setCurrent(await api("/sessions", { variant: draftModel }));
    setCurrent(await api("/sessions/" + current.id + "/messages", { message }));
  } catch (error) {
    input.value = message;
    showError(error.message);
  } finally {
    busy = false;
    input.readOnly = false;
    render();
  }
});

async function loadEvaluation() {
  const output = $("eval-results");
  output.textContent = "正在读取评测结果…";
  try {
    const report = await api("/evaluation");
    if (!report) {
      output.textContent = "暂无多轮评测结果。可运行下方命令生成报告。";
      return;
    }
    const table = element("table");
    const header = table.createTHead().insertRow();
    const columns = ["模型", "用例", "轮次", "意图 Macro-F1", "状态准确率", "回复检查通过率", "风险拦截"];
    for (const column of columns) header.append(element("th", column));
    const percent = (value) => (value * 100).toFixed(1) + "%";
    for (const [variant, metrics] of Object.entries(report.models)) {
      const row = table.insertRow();
      const values = [variant.toUpperCase(), metrics.cases, metrics.turns, percent(metrics.intent_macro_f1),
        percent(metrics.state_accuracy), percent(metrics.answer_check_pass_rate), metrics.blocked_reply_count ?? "—"];
      for (const value of values) row.insertCell().textContent = value;
    }
    output.replaceChildren(element("p", "评测时间 " + new Date(report.generated_at).toLocaleString("zh-CN")),
      table, element("p", "回复分数来自用例断言。风险拦截统计触发预设规则并改用通用指引的轮次。"));
  } catch (error) {
    output.textContent = error.message;
  }
}

function switchView(evaluation) {
  $("chat-view").hidden = evaluation;
  $("eval-view").hidden = !evaluation;
  $("crumb").textContent = evaluation ? "自动评测" : "客服问答";
  for (const [id, active] of [["chat-nav", !evaluation], ["eval-nav", evaluation]]) {
    $(id).classList.toggle("active", active);
    if (active) $(id).setAttribute("aria-current", "page");
    else $(id).removeAttribute("aria-current");
  }
  if (evaluation) loadEvaluation();
}

$("chat-nav").addEventListener("click", () => switchView(false));
$("eval-nav").addEventListener("click", () => switchView(true));
$("reload-eval").addEventListener("click", loadEvaluation);

busy = true;
render();
try {
  sessions = await api("/sessions");
  const saved = localStorage.getItem("support-session");
  if (sessions.some((item) => item.id === saved)) setCurrent(await api("/sessions/" + saved));
} catch (error) {
  showError(error.message);
} finally {
  busy = false;
  render();
}
