import { Research, api, outcome } from "./client.mjs";
import { count, number, searchView, references } from "./presentation.mjs";
import { el, showPlan, showSources, showAnswer, records, jobMessage } from "./result.mjs";

const $ = id => document.getElementById(id);
const question = $("question");
const form = $("form");
const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const panels = tabs.map(tab => $(tab.getAttribute("aria-controls")));
const [plan, answer, sources] = panels;
const stages = {
  queued: "Waiting for the local worker", setup: "Preparing local search",
  "query-validation": "Checking the question", "pubmed-download": "Retrieving records from PubMed",
  parsing: "Reading article records", windowing: "Preparing study passages",
  "passage-embeddings": "Encoding passages locally", "index-validation": "Checking the local index",
  retrieval: "Ranking articles", "retrieval-complete": "Selecting evidence",
  context: "Preparing citations", "context-complete": "Checking selected passages",
  reranking: "Preparing article order", "reranking-complete": "Preparing evidence",
  answer: "Selecting quotations", synthesis: "Drafting and checking the answer",
  complete: "Finishing the request", "runtime-cleanup": "Releasing local models"
};
let labels = {};
api("/assets/labels.json").then(data => { labels = data; }).catch(() => {});

function select(panel, focus = false) {
  tabs.forEach((tab, i) => {
    const active = panel === panels[i];
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    panels[i].hidden = !active;
    if (active && focus) tab.focus();
  });
}

tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => select(panels[i]));
  tab.addEventListener("keydown", event => {
    const next = { ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i + tabs.length - 1) % tabs.length,
      Home: 0, End: tabs.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    select(panels[next], true);
  });
});

let returnLink;
function follow({ details, card, back }, trigger) {
  if (returnLink) returnLink.hidden = true;
  returnLink = back;
  back.hidden = false;
  back.onclick = () => {
    select(answer);
    trigger.focus({ preventScroll: true });
    trigger.scrollIntoView({ block: "center" });
    back.hidden = true;
    returnLink = null;
  };
  select(sources);
  const group = details.parentElement.closest("details");
  if (group) group.open = true;
  details.open = true;
  card.focus({ preventScroll: true });
  card.scrollIntoView({ block: "center" });
}
sources.addEventListener("keydown", event => {
  if (event.key === "Escape" && returnLink) returnLink.click();
});

// A local vector illustration. Render the far strand first at each crossing.
function helix() {
  const shape = (name, attrs) => {
    const item = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [k,v] of Object.entries(attrs)) item.setAttribute(k, v);
    return item;
  };
  const svg = shape("svg", { viewBox: "0 0 500 286", class: "helix", "aria-hidden": true });
  const scene = shape("g", { transform: "translate(250 143)" });
  svg.append(scene);
  for (const [r, dash] of [[88,"0"],[109,"2 6"],[127,"1 9"]]) {
    scene.append(shape("circle", { r, fill:"none", stroke:"#47847e", opacity:.29, "stroke-dasharray":dash }));
  }
  for (let i=0; i<114; i++) {
    const t=i*2.4, r=80+(i*79)%124;
    const x=r*Math.cos(t), y=r*Math.sin(t)*.67;
    const bright = i % 11 === 0;
    scene.append(shape("circle", {cx:x, cy:y, r:bright ? 2.3 : 1.1,
      fill: i % 2 ? "#74e3c9" : "#94a9ff", opacity:bright ? .78 : .3}));
  }
  const spiral = shape("g", {transform:"rotate(-29)", "stroke-linecap":"round"});
  scene.append(spiral);
  const position = (i, sign) => {
    const t=(i/150*3.65-.33)*Math.PI;
    return { x: (i-75)*1.76, y:sign*43*Math.sin(t), z:sign*Math.cos(t) };
  };
  for (let i=3;i<150;i+=6) {
    const a=position(i,1);
    spiral.append(shape("line", { x1:a.x, x2:a.x, y1:a.y, y2:-a.y, stroke:"#70cccd",
      "stroke-width":1.55, opacity:.56 }));
    for (const side of [-1,1]) {
      spiral.append(shape("circle",{cx:a.x,cy:a.y*.69*side,r:1.8,fill:side>0?"#81f1d2":"#89b5fb"}));
    }
  }
  for (const layer of [-1,1]) {
    for (let i=0; i<150; i++) {
      const a=position(i,1);
      const side=a.z*layer>=0?1:-1;
      const b=position(i,side), c=position(i+1,side);
      const fade=Math.min(1,(i+2)/20,(151-i)/20);
      const color=side>0?"#65edc9":"#70acf8";
      for (let j=-2;j<=2;j++) {
        const shift=j*2.7;
        spiral.append(shape("line",{x1:b.x+shift,y1:b.y+shift,x2:c.x+shift,y2:c.y+shift,
          stroke:color,"stroke-width":j===0?2:1,opacity:fade*(.67+.31*b.z)*(1-Math.abs(j)*.25)}));
      }
    }
  }
  return svg;
}

const art = helix();
function empty(panel, title, caption, illustration = false) {
  const content = el("div", null, "empty");
  if (illustration) content.append(art);
  content.append(el("h2", title), el("p", caption));
  panel.replaceChildren(content);
}

function message(id, text) {
  const node = $(id);
  if (node.textContent !== text) node.textContent = text;
  node.hidden = !text;
}

let healthVersion = 0;
async function health() {
  const version = ++healthVersion;
  let status = "offline";
  try { status = (await api("/health")).status; } catch { /* local service unreachable */ }
  if (version !== healthVersion) return;
  $("health").dataset.status = status;
  $("health").textContent = { ready: "Local service online", busy: "Local service busy" }[status] || "Service unavailable";
}

function button(label, disabled) {
  $("primary").querySelector("span").textContent = label;
  $("primary").disabled = disabled;
}

let started;
function progressInfo(state, changed) {
  const { phase, job, cancelling } = state;
  const running = phase === "running";
  if (changed && phase === "submitting") started = performance.now();
  const stage = job?.stage === "answer" && !state.generate ? "Preparing source records" : stages[job?.stage];
  const progress = { preview: "Preparing your plan locally", submitting: "Submitting search",
    running: cancelling ? "Stopping the search and releasing resources" : stage || "Running search" }[phase];
  $("progress").hidden = !progress;
  message("stage", progress || "");
  const budget = job?.timing?.timeout_seconds;
  const limit = count(budget) ? " / " + budget + "s limit" : "";
  message("elapsed", running ? Math.floor((performance.now() - started) / 1000) + "s" + limit : "");
  const view = searchView(job, state.plan);
  const info = [view.searched && ("Searched " + view.searched + " UTC"),
    count(view.fetched) && (number(view.fetched) + " retrieved")];
  if (job?.result) {
    if (job.result.articles?.length) info.push(job.result.articles.length + " ranked");
    const seconds = job.timing?.terminal_after_cleanup_seconds;
    if (Number.isFinite(seconds)) info.push(seconds.toFixed(1) + "s");
  }
  message("search-info", info.filter(Boolean).join(" · "));
  const warnings = (job?.result?.answer?.warnings || [])
    .filter(w => !view.partial || w.code !== "incomplete_pubmed_search").map(w => w.message);
  if (view.partial) warnings.unshift("Incomplete PubMed search. Only the successful query supplied records. See Search plan.");
  const error = phase === "done" ? jobMessage(job) : state.message;
  message("error", [error, ...warnings].filter(Boolean).join(" "));
  $("retry").hidden = !(phase === "error" || (phase === "done" &&
    (["failed", "timeout", "interrupted"].includes(outcome(job)) || view.partial)));
}

let previous;
const research = new Research(state => {
  const { phase, job, cancelling } = state;
  const changed = phase !== previous?.phase;
  // The worker publishes one snapshot after fetching, then repeats it while encoding.
  const samePlan = !changed && job?.search_progress?.fetched_article_count ===
    previous?.job?.search_progress?.fetched_article_count;
  previous = state;
  const done = phase === "done";
  const running = phase === "running";
  const locked = research.locked;
  const ready = phase === "ready";
  question.readOnly = locked;
  $("limit").disabled = locked;
  form.querySelector("fieldset").disabled = locked;
  $("new").hidden = locked || !question.value;
  $("examples").hidden = locked || ready || done;
  $("primary").hidden = running;
  $("cancel").hidden = !running;
  $("cancel").disabled = Boolean(cancelling);
  $("cancel").textContent = cancelling ? "Cancelling…" : "Cancel search";
  const actions = { ready: "Search PubMed", preview: "Preparing plan…", submitting: "Starting search…",
    disconnected: "Reconnect", done: "Review search again" };
  button(actions[phase] || "Review search plan", ["preview", "submitting"].includes(phase));
  progressInfo(state, changed);
  if (changed && (running || done || ready || phase === "disconnected")) health();
  if (samePlan && running) {
    const action = plan.querySelector(".mobile-action");
    action.disabled = !!cancelling;
    action.textContent = $("cancel").textContent;
    return;
  }
  returnLink = null;
  $("announcement").textContent = "";
  $("count").hidden = true;
  if (phase === "idle") {
    empty(plan, "Start with a research question",
      "Enter a question or try an example to preview your PubMed search plan.", true);
    empty(answer, "No answer yet", "Run a search in Answer + sources mode to see a cited response.");
    empty(sources, "No sources yet", "Article records and study passages will appear here after a search.");
    select(plan);
  } else if (phase === "preview" || phase === "clarify" || phase === "error") {
    plan.replaceChildren();
    empty(answer, "No answer yet", "Review the question and search plan first.");
    empty(sources, "No sources yet", "Review the question and search plan first.");
    select(plan);
  } else if (state.plan) {
    const restoreAction = plan.querySelector(".mobile-action") === document.activeElement;
    showPlan(plan, state);
    if (ready || running || phase === "disconnected") {
      // On narrow layouts the form scrolls out of view above the reviewed plan.
      const action = el("button", running ? $("cancel").textContent : actions[phase], "primary mobile-action");
      action.type = "button";
      action.disabled = running && !!cancelling;
      action.addEventListener("click", () => running ? research.cancel() : form.requestSubmit());
      plan.append(action);
      if (restoreAction) action.focus({preventScroll: true});
    }
    if (!done) {
      if (ready) select(plan);
      empty(answer, "Waiting for results", "The search must finish before you can review an answer.");
      empty(sources, "Waiting for records", "The source list will appear when the request finishes.");
    } else {
      const result = job.result || {};
      const all = records(result);
      const refs = references(result, all);
      const targets = showSources(sources, result, all, labels, refs);
      showAnswer(answer, job, labels, refs, targets, follow);
      $("count").hidden = false;
      $("count").textContent = all.length;
      const view = outcome(job) === "sources" || (job.status === "failed" && all.length && !result.answer?.claims?.length)
        ? sources : answer;
      select(view, document.activeElement === document.body || $("workspace").contains(document.activeElement));
      $("announcement").textContent = view.querySelector("h2").textContent;
    }
  }
  if (ready && !state.message) $("announcement").textContent = "Search plan ready. Review the PubMed queries.";
  if (ready && document.activeElement === document.body) $("tab-plan").focus({preventScroll:true});
  if (changed && (ready || running || done || phase === "clarify" || phase === "error") && matchMedia("(max-width: 820px)").matches) {
    $("workspace").scrollIntoView({ block: "start" });
  }
});

function edited() {
  question.setCustomValidity("");
  $("counter").textContent = question.value.length.toLocaleString("en-US") + " / 8,000";
  if (research.state.phase !== "idle") research.reset();
  $("new").hidden = !question.value;
}

question.addEventListener("input", edited);
$("limit").addEventListener("change", edited);
question.addEventListener("keydown", event => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !research.locked) {
    event.preventDefault();
    if (research.state.phase !== "ready") form.requestSubmit();
  }
});
$("new").addEventListener("click", () => {
  question.value = "";
  edited();
  question.focus();
});
for (const example of $("examples").querySelectorAll("button")) {
  example.addEventListener("click", () => {
    question.value = example.querySelector("span").textContent;
    edited();
    question.focus();
  });
}
form.addEventListener("submit", event => {
  event.preventDefault();
  if (research.state.phase === "disconnected") return research.reconnect();
  if (research.locked) return;
  const value = question.value.trim().replace(/\s*[\r\n]+\s*/g, " ");
  if (!value) {
    question.setCustomValidity("Enter a research question in English.");
    question.reportValidity();
    return;
  }
  const limit = Number($("limit").value);
  if (research.state.phase === "ready" && value === research.state.question && limit === research.state.limit) {
    research.start(form.elements.mode.value === "answer");
  } else {
    question.value = value;
    edited();
    research.preview(value, limit);
  }
});
$("cancel").addEventListener("click", () => research.cancel());
$("retry").addEventListener("click", () => form.requestSubmit());
$("about").addEventListener("click", () => $("guide").showModal());
window.addEventListener("focus", health);
research.reset();
health();
