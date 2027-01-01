import { api } from "./client.mjs";
import { canInspect, count } from "./presentation.mjs";
import { el, sourceLink, sourceWarnings } from "./result.mjs";

// The parser uses Python " ".join(raw.split()). Offsets count Unicode code
// points, not UTF-16 units. Map those exact boundaries back to the untouched
// section, including any runs of whitespace inside the quotation.
export function locateQuote(article, study, row) {
  if (!row || !study || !article.text_version_id || article.text_version_id !== study.text_version_id ||
      article.pmid !== study.pmid || !count(row.section_index) || !row.source_path ||
      !count(row.char_start) || !count(row.char_end) || row.char_end <= row.char_start) return null;
  const section = article.sections[row.section_index];
  if (!section || section.index !== row.section_index || section.source_path !== row.source_path) return null;
  const raw = Array.from(section.text);
  const normalized = [], offsets = [];
  let gap = null;
  for (const [i, point] of raw.entries()) {
    if (/[\p{White_Space}\u001c-\u001f]/u.test(point)) {
      if (normalized.length && gap === null) gap = i;
      continue;
    }
    if (gap !== null) {
      normalized.push(" ");
      offsets.push(gap);
      gap = null;
    }
    normalized.push(point);
    offsets.push(i);
  }
  offsets.push(gap ?? raw.length);
  const {char_start: start, char_end: end} = row;
  if (end > normalized.length || normalized.slice(start, end).join("") !== row.quote) return null;
  return {section, before: raw.slice(0, offsets[start]).join(""),
    exact: raw.slice(offsets[start], offsets[end]).join(""), after: raw.slice(offsets[end]).join("")};
}

const statuses = {ppublish: "Published in print", epublish: "Published online",
  aheadofprint: "Ahead of print", ecollection: "Electronic collection", retracted: "Retracted"};
const readable = key => key.replaceAll("_", " ");

function studyNotes(panel, article, {study, setup}, answer, labels) {
  if (!study || study.text_version_id !== article.text_version_id || study.pmid !== article.pmid) return;
  const claim = answer?.claims?.find(c => c.source_article_id === study.pmid);
  const context = setup && locateQuote(article, study, setup);
  if (context) {
    panel.append(el("h3", "Study context · Exact quotation"), el("blockquote", context.exact));
  }

  const notes = el("ul");
  if (study.missing_fields?.length) {
    const fields = study.missing_fields.map(key => key === "direction" ? "direction of change" : readable(key));
    notes.append(el("li", "Information missing from the extraction · " + fields.join(", ")));
  }
  for (const caution of claim?.scope_cautions || []) {
    notes.append(el("li", caution.message || readable(caution.code)));
  }
  for (const excluded of answer?.verification?.excluded || []) {
    if (excluded.pmid === study.pmid) notes.append(el("li", excluded.quote_id + " excluded. " +
      excluded.reasons.map(k => labels.reasons?.[k] || readable(k)).join(" ")));
  }
  if (notes.childElementCount) panel.append(el("h3", "Limitations of the selected passages"), notes);
}

function render(panel, article, target, answer, labels) {
  const {source, study, row} = target;
  const match = locateQuote(article, study, row);
  const status = statuses[source.publication_status] || source.publication_status || "Publication status unknown";
  panel.replaceChildren(el("h2", article.title || "Title unavailable"),
    el("p", [status, source.publication_date, ...(source.study_designs || [])].filter(Boolean).join(" · "), "meta"));
  if (article.doi) panel.append(el("p", "DOI " + article.doi, "meta"));
  sourceWarnings(panel, source, labels);
  studyNotes(panel, article, target, answer, labels);
  if (row && !match) {
    panel.append(el("p", "The citation could not be verified in this abstract. No text is highlighted.", "notice"));
  }
  panel.append(el("h3", "Original abstract", "abstract-heading"));
  if (!article.sections.some(section => section.text.trim())) {
    panel.append(el("p", "This record has no primary abstract."));
  }
  let mark;
  for (const section of article.sections) {
    if (section.label) panel.append(el("h4", section.label));
    const text = el("p", null, "section-text");
    if (section === match?.section) {
      mark = el("mark", match.exact);
      mark.tabIndex = -1;
      text.append(match.before, mark, match.after);
    } else text.textContent = section.text;
    panel.append(text);
  }
  if (article.copyright) panel.append(el("p", article.copyright, "meta"));
  return mark;
}

function action(label, run) {
  const button = el("button", label);
  button.type = "button";
  button.addEventListener("click", run);
  return button;
}

// Each opening owns a separate dialog. A late response cannot update a newer
// selection, even when two buttons refer to the same quotation.
export async function openArticle(job, target, trigger, labels) {
  const {source, row, label} = target;
  if (!canInspect(job, source)) return;
  const dialog = el("dialog", null, "explorer");
  const bar = el("div", null, "row explorer-bar");
  const title = el("span", "Saved abstract", "overline");
  const back = action(row ? "← Back to answer" : "← Back to sources", () => dialog.close());
  bar.append(title, back);
  const panel = el("div", null, "article-body");
  const loading = el("p", "Checking saved article…");
  loading.setAttribute("role", "status");
  panel.append(loading);
  const nav = el("div", null, "row explorer-nav");
  nav.append(sourceLink(source.pmid));
  dialog.setAttribute("aria-label", "Saved abstract · PMID " + source.pmid);
  dialog.append(bar, panel, nav);
  dialog.addEventListener("close", () => {
    dialog.remove();
    trigger.focus({preventScroll: true});
  }, {once: true});
  document.body.append(dialog);
  dialog.showModal();
  try {
    if (!/^[a-f0-9]{32}$/.test(job.request_id)) throw new Error();
    const article = await api("/v1/requests/" + job.request_id + "/articles/" + source.pmid);
    if (!dialog.open) return;
    if (article.pmid !== source.pmid || !source.text_version_id || article.text_version_id !== source.text_version_id ||
        !Array.isArray(article.sections)) throw new Error();
    const mark = render(panel, article, target, job.result.answer, labels);
    if (mark) {
      title.textContent = label === "Study context" ? "Study context · Exact quote" : "Exact quotation " + label;
      const focus = () => {
        mark.focus({preventScroll: true});
        const long = mark.getBoundingClientRect().height > panel.clientHeight;
        mark.scrollIntoView({block: long ? "start" : "center"});
      };
      nav.append(action("Article details ↑", () => { panel.scrollTop = 0; back.focus(); }),
        action("Quotation ↓", focus));
      if (document.activeElement === back) focus();
    }
  } catch {
    if (!dialog.open) return;
    const message = el("p", "The saved article is unavailable or its version could not be verified. " +
      "Use the PubMed link to check the current record.", "notice");
    message.setAttribute("role", "alert");
    panel.replaceChildren(el("h2", source.title || "Title unavailable"), message);
    sourceWarnings(panel, source, labels);
  }
}
