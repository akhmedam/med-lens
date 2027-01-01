import { outcome } from "./client.mjs";
import { canInspect, count, number, validPMID, queryReport, searchView } from "./presentation.mjs";

// Questions, model text, titles and quotes always enter the DOM as plain text.
export function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

const modes = { focused: "Focused question", overview: "Research overview", ranked_list: "Unranked list" };
const purposes = { topic: "Topic search", focused: "Focused search", explicit: "Custom search",
  systematic_reviews_and_meta_analyses: "Systematic reviews and meta-analyses" };
const heading = (title, label) => {
  const div = el("div");
  div.append(el("p", label, "overline"), el("h2", title));
  return div;
};
const human = code => String(code || "").replaceAll("_", " ");
const reason = (row, labels) => row.reasons.map(k => labels.reasons?.[k] || human(k)).join(" ");

export function showPlan(panel, state) {
  const { question, plan, job } = state;
  const {queries, fetched, searched} = searchView(job, plan);
  const search = job?.result?.search;
  const coverage = search?.coverage;
  panel.replaceChildren(heading(question, modes[plan.intent] || "Search plan"));
  if (!job) panel.append(el("p", "Review the exact queries before they go to PubMed.", "sub"));
  else {
    const stats = [searched && ("Searched " + searched + " UTC"),
      count(fetched) && (number(fetched) + " unique records retrieved"),
      coverage?.duplicate_hits > 0 && (number(coverage.duplicate_hits) + " duplicate hits"),
      count(coverage?.eligible_sources) && (number(coverage.eligible_sources) + " eligible for review")];
    panel.append(el("p", stats.filter(Boolean).join(" · ") || "Queries for this request", "sub"));
  }
  for (const [i, query] of queries.entries()) {
    const card = el("article", null, "card");
    const row = el("div", null, "row");
    row.append(el("h3", (i + 1) + ". " + (purposes[query.purpose] || "PubMed search")));
    if (count(query.candidate_limit)) row.append(el("span", "Up to " + query.candidate_limit + " articles", "meta"));
    card.append(row, el("code", query.term));
    const status = queryReport(query);
    if (status) card.append(el("p", status, query.status === "failed" ? "notice" : "query-count"));
    const local = query.local_only_constraints?.map(c => c.text);
    if (local?.length) card.append(el("p", "Considered locally · " + local.join(", "), "meta"));
    panel.append(card);
  }
  if (!job) {
    panel.append(el("p", "The search also sends article IDs to retrieve records. Your local model output stays on this device.", "sub"));
  }
}

export function records(result) {
  const inventory = result?.search?.sources || [];
  const sources = new Map(inventory.map(s => [s.pmid, s]));
  const ordered = new Map();
  for (const hit of result?.articles || []) {
    const source = sources.get(hit.pmid);
    const merged = {...source, ...hit};
    if (!hit.title && source?.title) merged.title = source.title;
    ordered.set(hit.pmid, merged);
  }
  for (const source of inventory) {
    if (!ordered.has(source.pmid)) ordered.set(source.pmid, source);
  }
  for (const claim of result?.answer?.claims || []) {
    if (!ordered.has(claim.source_article_id)) {
      ordered.set(claim.source_article_id, {pmid: claim.source_article_id, title: claim.source_title});
    }
  }
  return [...ordered.values()];
}

export function sourceLink(pmid) {
  const link = el("a", "PubMed · " + pmid + " ↗");
  link.href = "https://pubmed.ncbi.nlm.nih.gov/" + pmid + "/";
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

function sourceDetails(source, index, ranked, refs, labels) {
  const article = el("article", null, "card source");
  const cite = refs.numbers.get(source.pmid);
  const top = el("div", null, "row");
  const rank = index < ranked ? "Rank " + (index + 1) : "Additional record";
  top.append(el("span", cite ? "[" + cite.number + "] Cited article" : rank, cite ? "quote-id" : "meta"));
  if (validPMID(source.pmid)) top.append(sourceLink(source.pmid));
  article.append(top, el("h3", source.title || "Title unavailable"));
  const meta = [source.publication_date, ...(source.study_designs || [])].filter(Boolean);
  if (meta.length) article.append(el("p", meta.join(" · "), "meta"));
  sourceWarnings(article, source, labels);
  return article;
}

export function sourceWarnings(article, source, labels) {
  if (source.eligible_for_answer === false || source.flags?.length) {
    const flags = [...new Set([...(source.exclusion_reasons || []), ...(source.flags || [])])];
    const messages = flags.map(key => labels.flags?.[key] || human(key));
    if (source.eligible_for_answer === false) messages.unshift("Excluded from the answer");
    article.append(el("p", messages.join(" · "), "notice"));
  }
}

export function showSources(panel, job, sources, labels, refs, follow) {
  const result = job.result || {};
  const studies = new Map((result.study_evidence?.studies || []).map(s => [s.pmid, s]));
  const excluded = new Map((result.answer?.verification?.excluded || []).map(row => [row.quote_id, row]));
  const targets = new Map();
  panel.replaceChildren(heading("Source records", "PubMed"));
  const ranked = result.articles?.length || 0;
  const extra = el("details", null, "card");
  extra.append(el("summary", "Other retrieved records (" + (sources.length - ranked) + ")"));
  if (!sources.length) panel.append(el("p", "No article records are available for this request.", "sub"));
  else panel.append(el("p", ranked + " ranked · " + sources.length +
    " available. A retrieved record may not support the answer.", "sub"));
  for (const [index, source] of sources.entries()) {
    const article = sourceDetails(source, index, ranked, refs, labels);
    if (index < ranked) panel.append(article);
    else extra.append(article);
    if (!canInspect(job, source)) continue;
    const study = studies.get(source.pmid);
    const setup = study?.passages.find(row => refs.links.get(row.quote_id)?.scope);
    const target = {source, study, setup};
    const open = el("button", "View abstract →", "open-abstract");
    open.type = "button";
    open.setAttribute("aria-haspopup", "dialog");
    open.setAttribute("aria-label", "View abstract · PMID " + source.pmid);
    open.addEventListener("click", () => follow(target, open));
    article.append(open);
    const details = el("details");
    const rows = study?.passages || [];
    if (rows.length) {
      details.append(el("summary", "Study passages (" + rows.length + ")"));
      for (const row of rows) {
        const card = el("blockquote");
        const ref = refs.links.get(row.quote_id);
        const label = ref?.scope ? "Study context" : ref?.label;
        card.append(el("span", [label, row.section, row.quote_id].filter(Boolean).join(" · "), "quote-id"),
          el("p", row.quote));
        const withheld = excluded.get(row.quote_id);
        if (withheld) card.append(el("p", "Excluded from answer. " + reason(withheld, labels), "meta"));
        if (ref && ref.pmid === source.pmid) {
          targets.set(row.quote_id, {...target, row, label});
        }
        details.append(card);
      }
      article.append(details);
    } else {
      for (const item of result.evidence || []) {
        if (item.pmid === source.pmid && item.text) {
          if (!details.childElementCount) details.append(el("summary", "Retrieved excerpts"));
          details.append(el("blockquote", item.text));
        }
      }
      if (details.childElementCount) article.append(details);
    }
  }
  if (sources.length > ranked) panel.append(extra);
  return targets;
}

const issues = {
  local_model_unavailable: "The local answer model is unavailable. Try Sources only to search without Qwen.",
  local_inference_failed: "The local answer model could not run. Try Sources only, or check the local runtime.",
  answer_tokenizer_unavailable: "The local answer tokenizer is unavailable. Try Sources only.",
  pubmed_error: "PubMed could not be reached or did not return usable records. Check your connection and try again.",
  search_setup_failed: "The local search engine could not start. Check the BGE installation.",
  answer_validation_failed: "The answer failed validation. Inspect the retrieved sources."
};

export function jobMessage(job) {
  switch (outcome(job)) {
    case "timeout": return "Search timed out. Try a smaller article limit, then review the search plan again.";
    case "interrupted": return "Search stopped. The request was interrupted.";
    case "failed": return issues[job.error?.code] || job.error?.message || "The search failed.";
    default: return "";
  }
}

function citation(key, refs, targets, follow) {
  const item = refs.links.get(key);
  const label = item.scope ? "Study context" : item.label;
  const ref = el("button", label, "ref");
  ref.type = "button";
  ref.setAttribute("aria-haspopup", "dialog");
  ref.title = "View quotation " + key + " · PMID " + item.pmid;
  ref.setAttribute("aria-label", "View quotation " + label + " · PMID " + item.pmid);
  ref.addEventListener("click", () => follow(targets.get(key), ref));
  return ref;
}

function narrative(panel, packet, labels, refs, targets, follow) {
  function statement(row) {
    const line = el("p", row.text);
    for (const key of row.quote_ids) line.append(citation(key, refs, targets, follow));
    return line;
  }
  if (packet.summary) {
    const summary = statement(packet.summary);
    summary.className = "summary-text";
    panel.append(summary);
  } else panel.append(el("p", "Summary withheld. Only the findings that passed the checks are shown.", "notice"));

  const header = el("div", null, "row findings-header");
  header.append(el("h3", "Findings by theme"));
  if (packet.requested_count) {
    header.append(el("span", refs.groups.length + " of " + packet.requested_count + " themes · Unranked", "meta"));
  }
  panel.append(header);
  for (const {topic, rows, varies} of refs.groups) {
    const card = el("article", null, "card theme");
    const top = el("div", null, "row");
    top.append(el("h3", topic));
    if (varies) top.append(el("span", "Results vary", "badge"));
    card.append(top);
    for (const row of rows) {
      const entry = el("div", null, "finding");
      entry.append(statement(row), el("p", [labels.kinds?.[row.kind] || human(row.kind),
        labels.signals?.[row.signal] || human(row.signal)].join(" · "), "meta"));
      card.append(entry);
    }
    panel.append(card);
  }
}

export function showAnswer(panel, job, labels, refs, targets, follow) {
  const answer = job.result?.answer || {};
  const packet = answer.synthesis;
  const kind = outcome(job);
  const title = { insufficient: "Insufficient evidence", quotations: "Source quotations",
    sources: "Sources only", partial: "Research summary", interrupted: "Search stopped",
    timeout: "Search timed out", failed: "Search failed", unavailable: "Answer unavailable", empty: "No matches" };
  const broken = refs.invalid || (packet?.status === "partial" &&
    (!refs.supported || [...refs.links.keys()].some(key => !targets.has(key))));
  const prose = kind === "partial" && !broken;
  const header = heading(broken && kind === "partial" ? "Summary unavailable" :
    prose && !packet.summary ? "Research findings" : title[kind], prose ? "Generated · Partial answer" : "Research result");
  if (prose) header.className = "result-heading";
  panel.replaceChildren(header);
  if (kind === "sources") panel.append(el("p", "This search skipped Qwen. Open Sources to inspect the records."));
  if (kind === "empty") panel.append(el("p", "PubMed returned no records. Broaden the question and review the new search terms."));
  if (kind === "insufficient") panel.append(el("p", answer.reason === "no-eligible-sources" ?
    "None of the records were eligible for an answer. Open Sources to check the available details." :
    "The selected excerpts did not establish an answer to this question."));
  if (broken) panel.append(el("p", "Generated text withheld. A citation could not be matched to the displayed evidence.", "notice"));
  if (prose) narrative(panel, packet, labels, refs, targets, follow);
  else if (packet?.reason) {
    panel.append(el("p", labels.fallbacks?.[packet.reason] || "No generated summary is available.", "notice"));
  }
  if (prose || refs.links.size) {
    panel.append(el("p", "Scientific support and completeness have not been independently verified.", "meta"));
  }
  const limits = [...new Set([...(packet?.limitations || []), ...(answer.limitations || [])])];
  const list = el("ul");
  for (const row of answer.verification?.excluded || []) {
    list.append(el("li", row.quote_id + " excluded. " + reason(row, labels) + " See Sources."));
  }
  for (const row of packet?.withheld || []) {
    const note = el("li", (row.stage === "summary" ? "Summary" : "Finding") + " withheld. " + reason(row, labels));
    for (const key of row.quote_ids) {
      if (targets.has(key)) note.append(citation(key, refs, targets, follow));
    }
    list.append(note);
  }
  for (const key of limits) list.append(el("li", labels.limits?.[key] || human(key)));
  if (list.childElementCount) {
    const box = el("section", null, "limitations");
    box.append(el("h3", "Limitations"), list);
    panel.append(box);
  }
  for (const claim of answer.claims || []) {
    const article = refs.numbers.get(claim.source_article_id);
    if (!article) continue;
    const group = el("details", null, "card original");
    group.open = !prose;
    group.append(el("summary", "[" + article.number + "] Exact quotations · " +
      (claim.source_title || "PMID " + claim.source_article_id)));
    for (const caution of claim.scope_cautions || []) group.append(el("p", caution.message || human(caution.code), "meta"));
    for (const c of claim.citations) {
      if (!targets.has(c.quote_id)) continue;
      const text = el("blockquote");
      text.append(citation(c.quote_id, refs, targets, follow), " " + c.quote);
      group.append(text);
    }
    panel.append(group);
  }
}
