import { outcome } from "./client.mjs";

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
  const search = job?.result?.search;
  const queries = search?.search_plan?.queries || plan.search_plan.queries;
  panel.replaceChildren(heading(question, modes[plan.intent] || "Search plan"));
  const text = job ? "Queries for this request" : "Review the exact queries before they go to PubMed.";
  panel.append(el("p", text, "sub"));
  for (const [i, query] of queries.entries()) {
    const card = el("article", null, "card");
    const row = el("div", null, "row");
    row.append(el("h3", (i + 1) + ". " + (purposes[query.purpose] || "PubMed search")),
      el("span", "Up to " + query.candidate_limit + " articles", "meta"));
    card.append(row, el("code", query.term));
    if (query.status === "failed") card.append(el("p", "This search failed.", "notice"));
    else if (Number.isInteger(query.returned_count)) {
      card.append(el("p", query.returned_count + " records returned", "meta"));
    }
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
    ordered.set(hit.pmid, { ...sources.get(hit.pmid), ...hit });
  }
  for (const source of inventory) {
    if (!ordered.has(source.pmid)) ordered.set(source.pmid, source);
  }
  for (const claim of result?.answer?.claims || []) {
    if (!ordered.has(claim.source_article_id)) {
      ordered.set(claim.source_article_id, { pmid: claim.source_article_id, title: claim.source_title });
    }
  }
  return [...ordered.values()];
}

function sourceLink(pmid) {
  const link = el("a", "PubMed · " + pmid + " ↗");
  link.href = "https://pubmed.ncbi.nlm.nih.gov/" + pmid + "/";
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

export function showSources(panel, result, sources, labels) {
  const passages = new Map((result.study_evidence?.studies || []).map(s => [s.pmid, s.passages]));
  const excluded = new Map((result.answer?.verification?.excluded || []).map(row => [row.quote_id, row]));
  const cited = new Map();
  for (const claim of result.answer?.claims || []) {
    for (const c of claim.citations) {
      if (c.pmid === claim.source_article_id) cited.set(c.quote_id, c);
    }
  }
  const targets = new Map();
  panel.replaceChildren(heading("Source records", "PubMed"));
  const ranked = result.articles?.length || 0;
  const extra = el("details", null, "card");
  extra.append(el("summary", "Other retrieved records (" + (sources.length - ranked) + ")"));
  if (!sources.length) panel.append(el("p", "No article records are available for this request.", "sub"));
  else panel.append(el("p", ranked + " ranked · " + sources.length +
    " retrieved. A retrieved record may not support the answer.", "sub"));
  for (const [index, source] of sources.entries()) {
    const article = el("article", null, "card");
    article.append(el("h3", source.title || "Untitled record"));
    const meta = [source.publication_date, ...(source.study_designs || [])].filter(Boolean);
    if (meta.length) article.append(el("p", meta.join(" · "), "meta"));
    if (/^[1-9][0-9]*$/.test(source.pmid)) article.append(sourceLink(source.pmid));
    if (source.eligible_for_answer === false || source.flags?.length) {
      const flags = [...new Set([...(source.exclusion_reasons || []), ...(source.flags || [])])];
      article.append(el("p", (source.eligible_for_answer === false ? "Excluded from the answer. " : "") +
        flags.map(human).join(", "), "notice"));
    }
    const details = el("details");
    const rows = passages.get(source.pmid) || [];
    if (rows.length) {
      details.append(el("summary", "Study passages (" + rows.length + ")"));
      for (const row of rows) {
        const card = el("blockquote");
        const c = cited.get(row.quote_id);
        card.append(el("span", [row.quote_id, row.section].filter(Boolean).join(" · "), "quote-id"),
          el("p", row.quote));
        const withheld = excluded.get(row.quote_id);
        if (withheld) card.append(el("p", "Excluded from answer. " + reason(withheld, labels), "meta"));
        if (c && c.pmid === source.pmid && c.quote === row.quote && c.citation_id === row.citation_id &&
            c.text_version_id === source.text_version_id && c.section_index === row.section_index &&
            c.matches?.length === 1 && c.matches[0].char_start === row.char_start &&
            c.matches[0].char_end === row.char_end && !withheld) {
          card.tabIndex = -1;
          targets.set(row.quote_id, { card, details });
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
    if (index < ranked) panel.append(article);
    else extra.append(article);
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
    case "timeout": return "Search timed out. The request exceeded its time budget.";
    case "interrupted": return "Search stopped. The request was interrupted.";
    case "failed": return issues[job.error?.code] || job.error?.message || "The search failed.";
    default: return "";
  }
}

export function showAnswer(panel, job, labels, targets, follow) {
  const answer = job.result?.answer || {};
  const packet = answer.synthesis;
  const kind = outcome(job);
  const title = { insufficient: "Insufficient evidence", quotations: "Source quotations",
    sources: "Sources only", partial: "Partial answer", interrupted: "Search stopped",
    timeout: "Search timed out", failed: "Search failed", unavailable: "Answer unavailable" };
  panel.replaceChildren(heading(title[kind], "Research result"));
  if (kind === "sources") panel.append(el("p", "This search skipped Qwen. Open Sources to inspect the records."));
  if (kind === "insufficient") panel.append(el("p", "The selected excerpts did not establish an answer to this question."));
  if (kind === "partial" || answer.claims?.length) {
    panel.append(el("p", "Scientific support and completeness have not been independently verified.", "sub"));
  }
  for (const row of answer.verification?.excluded || []) {
    panel.append(el("p", row.quote_id + " excluded. " + reason(row, labels) + " See Sources.", "notice"));
  }
  for (const row of packet?.withheld || []) {
    panel.append(el("p", (row.stage === "summary" ? "Summary" : "Finding") + " withheld (" +
      row.quote_ids.join(", ") + "). " + reason(row, labels), "notice"));
  }
  function statement(row) {
    const line = el("p", row.text);
    for (const key of row.quote_ids) {
      const ref = el("button", key, "ref");
      ref.type = "button";
      ref.setAttribute("aria-label", "View quotation " + key);
      ref.addEventListener("click", () => follow(targets.get(key)));
      line.append(ref);
    }
    return line;
  }
  if (packet?.status === "partial") {
    const rows = [packet.summary, ...packet.findings].filter(Boolean);
    if (rows.some(row => !row.quote_ids?.length || row.quote_ids.some(id => !targets.has(id)))) {
      panel.append(el("p", "Generated text withheld. A citation could not be matched to the displayed evidence.", "notice"));
    } else {
      if (packet.summary) panel.append(statement(packet.summary));
      else panel.append(el("p", "The overall summary was withheld. Remaining findings are shown separately.", "sub"));
      let card, theme;
      for (const row of packet.findings) {
        const key = row.topic.toLowerCase().trim().replace(/\s+/g, " ");
        if (theme !== key) {
          card = el("article", null, "card");
          card.append(el("h3", row.topic));
          panel.append(card);
          theme = key;
        }
        card.append(statement(row), el("p", [labels.kinds?.[row.kind] || human(row.kind),
          labels.signals?.[row.signal] || human(row.signal)].join(" · "), "meta"));
      }
      if (packet.requested_count) {
        panel.append(el("p", "Covered " + packet.topic_count + " of " + packet.requested_count + " requested themes.", "sub"));
      }
    }
  } else if (packet?.reason) {
    panel.append(el("p", labels.fallbacks?.[packet.reason] || "No generated summary is available.", "notice"));
  }
  const limits = packet?.limitations || answer.limitations || [];
  if (limits.length) {
    const list = el("ul");
    for (const key of limits) list.append(el("li", labels.limits?.[key] || human(key)));
    panel.append(el("h3", "Limitations"), list);
  }
  for (const claim of answer.claims || []) {
    const group = el("details", null, "card");
    group.open = packet?.status !== "partial";
    group.append(el("summary", "Quotations · " + (claim.source_title || "PMID " + claim.source_article_id)));
    for (const caution of claim.scope_cautions || []) group.append(el("p", caution.message || human(caution.code), "meta"));
    for (const c of claim.citations) {
      if (targets.has(c.quote_id)) group.append(el("blockquote", c.quote_id + " · " + c.quote));
    }
    panel.append(group);
  }
}
