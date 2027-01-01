// Derive the browser view from public job fields only. Missing counts stay unknown.
export const count = n => Number.isSafeInteger(n) && n >= 0;
export const number = n => n.toLocaleString("en-US");
export const validPMID = value => typeof value === "string" && /^[1-9][0-9]*$/.test(value);

export function canInspect(job, source) {
  const context = job.result?.selection?.context_pmids;
  return job.request?.generate === true && job.result?.generate === true &&
    Array.isArray(context) && validPMID(source.pmid) && context.includes(source.pmid) &&
    source.eligible_for_answer === true && !!source.text_version_id;
}

export function searchView(job, plan) {
  const search = job?.result?.search;
  const snapshot = job?.search_progress;
  const saved = search?.search_plan?.queries;
  const planned = job?.search_plan?.queries ?? plan?.search_plan?.queries ?? [];
  const queries = saved?.length ? saved : planned.map((q, i) => ({...q, ...snapshot?.queries?.[i]}));
  const fetched = search?.fetched_article_count ?? snapshot?.fetched_article_count;
  const partial = search?.coverage?.status === "partial" ||
    (queries.some(q => q.status === "failed") && queries.some(q => q.status === "complete"));
  const when = search?.retrieved_finished_at;
  const date = typeof when === "string" && /^\d{4}-\d\d-\d\dT.*(?:Z|[+-]\d\d:\d\d)$/.test(when) ?
    new Date(when) : null;
  const searched = date && Number.isFinite(date.getTime()) ? date.toLocaleDateString("en-US",
    {month: "short", day: "numeric", year: "numeric", timeZone: "UTC"}) : null;
  return {queries, fetched, partial, searched};
}

export function queryReport(query) {
  if (query.status === "failed") return query.failure_kind === "invalid_response"
    ? "Failed · PubMed sent an unusable response." : "Failed · This query returned no usable response.";
  if (query.status === "not_attempted") return "This query did not run.";
  if (!count(query.returned_count)) return "";
  const total = count(query.total_count) ? " of " + number(query.total_count) +
    (query.total_count === 1 ? " match" : " matches") : query.returned_count === 1 ? " record" : " records";
  const limited = query.truncated || (count(query.total_count) && query.returned_count < query.total_count);
  return number(query.returned_count) + total + " returned" + (limited ? " · More matches available" : "");
}

export function themes(findings) {
  const groups = new Map();
  for (const row of findings) {
    const key = row.topic.toLowerCase().trim().replace(/\s+/g, " ");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  return [...groups.values()].map(rows => {
    // Match generation.synthesis. Different signals need context before comparison.
    const signals = new Set(rows.map(r => r.signal));
    const varies = signals.has("mixed") || (signals.has("higher") && signals.has("lower")) ||
      (signals.has("null") && signals.size > 1);
    return { topic: rows[0].topic, rows, varies };
  });
}

function matches(c, row, study, source) {
  const span = c.matches?.[0];
  return source && source.eligible_for_answer !== false &&
    c.pmid === study.pmid && study.text_version_id === c.text_version_id &&
    !!c.text_version_id && source.text_version_id === c.text_version_id &&
    !!c.quote && c.quote === row.quote && !!c.citation_id && c.citation_id === row.citation_id &&
    !!c.source_path && c.source_path === row.source_path && count(row.section_index) &&
    c.section_index === row.section_index && c.matches?.length === 1 && count(row.char_start) &&
    count(row.char_end) && row.char_end > row.char_start &&
    span?.char_start === row.char_start && span?.char_end === row.char_end;
}

export function references(result, sources) {
  const {answer = {}} = result;
  const sourceById = new Map(sources.map(s => [s.pmid, s]));
  const passages = new Map();
  const blocked = new Set((answer.verification?.excluded || []).map(r => r.quote_id));
  const studies = result.study_evidence?.studies || [];
  for (const study of studies) {
    for (const row of study.passages) {
      if (passages.has(row.quote_id)) blocked.add(row.quote_id);
      passages.set(row.quote_id, {study, row});
    }
  }

  const links = new Map();
  let invalid = answer.verification?.citation_status !== "exact" || answer.quote_identity_verified !== true ||
    new Set(studies.map(study => study.pmid)).size !== studies.length;
  for (const claim of answer.claims || []) {
    for (const c of claim.citations) {
      const key = c.quote_id;
      const item = passages.get(key);
      const scope = key === claim.scope_quote_id;
      if (!key || !item || !validPMID(c.pmid) || claim.source_article_id !== c.pmid ||
          blocked.has(key) || links.has(key) || (!scope && item.row.role === "study_context") ||
          !matches(c, item.row, item.study, sourceById.get(c.pmid))) {
        invalid = true;
        continue;
      }
      links.set(key, {pmid: c.pmid, scope});
    }
  }
  if (invalid) links.clear();

  const packet = answer.synthesis;
  const groups = packet?.status === "partial" ? themes(packet.findings || []) : [];
  const rows = [packet?.summary, ...groups.flatMap(g => g.rows)].filter(Boolean);
  const supported = !invalid && groups.length > 0 && rows.every(r => Array.isArray(r.quote_ids) && r.quote_ids.length &&
    new Set(r.quote_ids).size === r.quote_ids.length &&
    r.quote_ids.every(key => links.get(key)?.scope === false));

  // Number by first displayed use. A repeated button targets the same passage.
  // Setup is not a finding and never consumes a letter or a number of its own.
  const numbers = new Map();
  const order = new Set(supported ? rows.flatMap(row => row.quote_ids) : []);
  for (const key of links.keys()) order.add(key);
  for (const key of order) {
    const {pmid, scope} = links.get(key);
    if (scope) continue;
    if (!numbers.has(pmid)) numbers.set(pmid, {number: numbers.size + 1, keys: []});
    numbers.get(pmid).keys.push(key);
  }
  for (const [key, link] of links) {
    const article = numbers.get(link.pmid);
    if (!article) continue;
    const letter = !link.scope && article.keys.length > 1 ?
      String.fromCharCode(97 + article.keys.indexOf(key)) : "";
    link.label = "[" + article.number + letter + "]";
  }
  return {links, numbers, groups, supported, invalid: invalid && !!answer.claims?.length};
}
