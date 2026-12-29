"""Render a local, script-free report with explicit source and draft boundaries."""

from html import escape
import json
import re

from medlens.evidence_ranking import OMISSION_REASONS, SELECTION_REASONS
from medlens.source_integrity import STATUS_LABELS
from medlens.synthesis_contract import FALLBACKS, KINDS, LIMITS, SIGNALS, grouped_findings
from medlens.verification import verification_notes


def pubmed_link(pmid, label):
    if not isinstance(pmid, str) or re.fullmatch(r'[0-9]+', pmid) is None:
        raise ValueError("Invalid PubMed ID")
    return f'<a href="https://pubmed.ncbi.nlm.nih.gov/{pmid}/">{escape(label)}</a>'


def source_link(source, label):
    if source.get('source_kind') == 'fulltext':
        pmcid = source.get('pmcid')
        if not isinstance(pmcid, str) or re.fullmatch(r'PMC[1-9][0-9]*', pmcid) is None:
            raise ValueError("Invalid PMC ID")
        return '<a href="https://pmc.ncbi.nlm.nih.gov/articles/' + pmcid + '/">' + escape(label) + '</a>'
    return pubmed_link(source['pmid'], label)


def _source_records(live):
    if not live.get('sources'):
        return []
    parts = ['<details><summary>PubMed records and original ranks · '
             + escape(str(live['coverage']['duplicate_hits'])) + ' duplicate hits · '
             + escape(str(live['coverage']['excluded_sources'])) + ' excluded from answers</summary><ul>']
    for row in live['sources']:
        label = 'PMID ' + row['pmid'] + ' · ' + (row.get('title') or 'Untitled')
        parts.append('<li>' + pubmed_link(row['pmid'], label))
        metadata = [*row.get('study_designs', []), row.get('publication_date'), row.get('publication_status')]
        parts.extend(' · ' + escape(value) for value in metadata if value)
        for hit in row['occurrences']:
            parts.append(' · query ' + escape(str(hit['query_index'])) + ' rank ' + escape(str(hit['rank'])))
        if row['flags']:
            parts.append('<br>' + ', '.join(STATUS_LABELS[flag] for flag in row['flags']))
        if not row['eligible_for_answer']:
            parts.append(' · excluded from answers')
        for target in row['related']:
            parts.append(' · ' + pubmed_link(target['pmid'], STATUS_LABELS[target['status']] + ' ' + target['pmid']))
        parts.append('<br><code>' + escape(row['source_version_id']) + '</code></li>')
    return parts + ['</ul></details>']


def _selection_summary(selection):
    if not selection:
        return []
    def labels(name):
        return escape(', '.join(selection.get(name, [])))
    parts = ['<h2>Evidence selection</h2><p>Selected PMIDs in order · '
             + (labels('selected_pmids') or 'none') + '</p>']
    if 'context_pmids' in selection:
        parts.append('<p>PMIDs with excerpts · ' + (labels('context_pmids') or 'none') + '</p>')
    if selection.get('omitted_pmids'):
        parts.append('<p>Selected without excerpts · ' + labels('omitted_pmids') + '</p>')
        for row in selection['candidates']:
            if 'omission_reason' in row:
                parts.append('<p>PMID ' + escape(row['pmid']) + ' · ' + OMISSION_REASONS[row['omission_reason']] + '</p>')
    if selection['topic_origin'] == 'suggested':
        words = [escape(row['topic']) + ' (' + escape(str(row['article_count'])) + ')'
                 for row in selection['keywords']]
        parts.append('<p>System-suggested keywords · completeness unknown · article counts in parentheses</p>'
                     + '<p>' + ', '.join(words) + '</p>')
    elif selection['topic_origin'] == 'unavailable':
        parts.append('<p>No topic labels available. Completeness unknown.</p>')
    else:
        parts.append('<p>Question topics mentioned · ' + (labels('covered_topics') or 'none') + '</p>')
    if selection['coverage_status'] == 'insufficient':
        parts.append('<aside>Insufficient topic coverage · '
                     + (labels('unmatched_topics') or 'no eligible sources') + '</aside>')
    parts.append('<p class="muted">Topic mentions and BGE similarity do not establish an effect.</p>')
    return parts


def _study_details(packet, sources):
    """Keep automatic tags separate from any model-selected answer."""
    titles = {s['pmid']: s.get('title') for s in sources}
    parts = ['<h2>Study passages</h2>',
             '<p>Automatic labels point to wording in these excerpts. They can miss details or '
             'misclassify them. Read the full sentence and check the paper before interpreting it.</p>']
    if 'quote_tokens' in packet:
        parts.append('<p class="muted">Quote catalog · ' + escape(str(packet['quote_tokens']))
                     + ' / ' + escape(str(packet['token_limit'])) + ' tokens</p>')
    for study in packet['studies']:
        pmid = study['pmid']
        parts.append('<article><h3>' + pubmed_link(pmid, titles.get(pmid) or 'Untitled article') + '</h3>'
                     + '<p class="muted">PMID ' + escape(pmid) + ' · text version <code>'
                     + escape(study['text_version_id']) + '</code></p>')
        if not study['has_result']:
            parts.append('<p>No result detected in these excerpts.</p>')
        if study['missing_fields']:
            parts.append('<p><strong>Not identified in these excerpts</strong> · '
                         + escape(', '.join(study['missing_fields']).replace('_', ' ')) + '</p>')
        for row in study['passages']:
            tags = [row['role'], *row['fields']]
            if row['exclusion']:
                tags.append('exclusion mentioned')
            if row['null_language']:
                tags.append('possible null or nonsignificant result')
            parts.append('<p><strong>' + escape(row['quote_id']) + '</strong> · '
                + escape(row['section'] or 'Unstructured abstract') + ' #' + escape(str(row['section_index']))
                + ' · characters [' + escape(str(row['char_start'])) + ', ' + escape(str(row['char_end'])) + ')'
                + '<br><span class="muted">' + escape(' · '.join(tags).replace('_', ' ')) + '</span></p>'
                + '<blockquote>' + escape(row['quote']) + '</blockquote>')
        parts.append('</article>')
    return parts


def _summary_html(packet):
    if packet.get("status") != "partial":
        message = FALLBACKS.get(packet.get("reason"), FALLBACKS["invalid_output"])
        return ["<aside>" + message + " The original quotations are available below.</aside>"]

    def statement(row):
        links = [f'<a href="#quote-{escape(q)}">{escape(q)}</a>' for q in row["quote_ids"]]
        return escape(row["text"]) + " [" + ", ".join(links) + "]"

    parts = ["<h3>Research summary · partial</h3>"]
    if packet["summary"]:
        parts.append("<p>" + statement(packet["summary"]) + "</p>")
    for group in grouped_findings(packet["findings"]):
        parts.append("<h3>" + escape(group[0]["topic"]) + "</h3><ul>")
        for row in group:
            label = KINDS[row["kind"]] + " · " + SIGNALS[row["signal"]]
            parts.append('<li>' + statement(row) + ' <span class="muted">(' + label + ')</span></li>')
        parts.append("</ul>")
    if "fewer_topics" in packet["limitations"]:
        parts.append("<p>Covered " + escape(str(packet['topic_count'])) + " of "
                     + escape(str(packet['requested_count'])) + " requested themes.</p>")
    parts.append("<h3>Limitations</h3><ul>")
    parts.extend("<li>" + LIMITS[key] + "</li>" for key in packet["limitations"])
    return [*parts, "</ul>"]


def public_summary_page(result, transcript):
    """Render a public CLI export with local citation links and a complete transcript."""
    answer = result["answer"]
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>MedLens · Research summary</title><style>',
             'body{max-width:52rem;margin:3rem auto;padding:0 1.25rem;font:17px/1.6 system-ui;'
             'color:#17363c;overflow-wrap:anywhere}h1{font-size:clamp(1.6rem,4vw,2.4rem);line-height:1.2}'
             'h3{margin:1.7rem 0 .45rem}a,summary{color:#00675e}a{text-underline-offset:.18em}'
             'li{margin:.4em 0}article{border-top:1px solid #c9dcd9;padding:1em 0}'
             'aside{background:#fff4d8;padding:1em}blockquote{margin:.4em 0;border-left:3px solid #4f918d;'
             'padding:.35em 1em;white-space:pre-wrap}:target{background:#dcf4ee;scroll-margin-top:2em}'
             '.muted{color:#526a70;font-size:.92em}summary{cursor:pointer}pre{white-space:pre-wrap}',
             '</style><body><strong>MedLens</strong><h1>' + escape(result.get("question", "")) + '</h1>',
             '<aside>AI-generated research summary. Scientific support and completeness require review.</aside>']
    for warning in answer.get("warnings", []):
        parts.append('<aside>' + escape(warning["message"]) + '</aside>')
    parts.extend('<aside>' + escape(note) + '</aside>' for note in verification_notes(answer))
    parts.extend(_summary_html(answer["synthesis"]))
    parts.append('<h2>Source quotations</h2>')
    for claim in answer["claims"]:
        pmid = claim["source_article_id"]
        parts.append('<article><strong>' + pubmed_link(pmid, claim.get("source_title") or "PMID " + pmid)
                     + '</strong> · PMID ' + escape(pmid))
        for caution in claim.get("scope_cautions", []):
            parts.append('<p>' + escape(caution.get("message") or caution.get("code", "")) + '</p>')
        for citation in claim["citations"]:
            qid = escape(citation["quote_id"])
            parts.append(f'<blockquote id="quote-{qid}"><strong>{qid}</strong> '
                         + escape(citation["quote"]) + '</blockquote>')
        parts.append('</article>')
    parts.append('<details><summary>Full CLI output and study passages</summary><pre lang="ru">'
                 + escape(transcript) + '</pre></details></body></html>')
    return '\n'.join(parts)


def render_report(report):
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<title>MedLens search report</title><style>body{max-width:900px;margin:40px auto;padding:0 24px;font:16px/1.6 system-ui;color:#222}h1,h2{line-height:1.25}article{border-top:1px solid #ddd;padding:16px 0}blockquote{border-left:3px solid #bbb;margin-left:0;padding-left:16px;white-space:pre-wrap}aside{background:#fff3cf;padding:16px}.muted{color:#555}a{color:#175e9b}code{overflow-wrap:anywhere}</style>',
        '<h1>MedLens</h1><p>' + escape(report.get('question', '')) + '</p>']
    scope = report.get('scope', {})
    live = report.get('live')
    if live:
        if live.get('research_plan'):
            parts.append('<details><summary>Research plan</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
                + escape(json.dumps(live['research_plan'], ensure_ascii=False, indent=2)) + '</pre></details>')
        matches = live.get('total_pubmed_matches')
        parts.append('<p class="muted">Fresh PubMed candidate search · '
            + escape(str(live.get('fetched_article_count', '?'))) + ' fetched'
            + (' of ' + escape(str(matches)) + ' reported matches' if matches is not None else '')
            + ' · limit ' + escape(str(live['candidate_limit']))
            + '. English biomedical questions; relevance and answer quality require separate human evaluation.</p>')
        if live.get('search_plan'):
            parts.append('<h2>PubMed search plan</h2><ol>')
            for row in live['search_plan']['queries']:
                parts.append('<li>' + escape(row['purpose'].replace('_', ' ')) + ' · limit '
                    + escape(str(row['candidate_limit'])) + ' · <code>' + escape(row['term']) + '</code>')
                if 'total_count' in row:
                    parts.append(' · ' + escape(str(row['returned_count'])) + ' of '
                        + escape(str(row['total_count'])) + ' matches')
                if row.get('status') == 'failed':
                    parts.append(' · <strong>Search failed</strong>')
                elif row.get('status') == 'not_attempted':
                    parts.append(' · not attempted')
                if row.get('limit_reached'):
                    parts.append(' · limit reached')
                if row.get('truncated'):
                    parts.append(' · more matches outside this sample')
                parts.append('</li>')
            parts.append('</ol><details><summary>Constraints and shared budget</summary>'
                + '<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
                + escape(json.dumps(live['search_plan'], ensure_ascii=False, indent=2)) + '</pre></details>')
        else:
            parts.append('<p>PubMed query: <code>' + escape(live['query_plan']['submitted_query']) + '</code></p>')
        parts.extend(_source_records(live))
        if live.get('coverage', {}).get('status') == 'partial':
            parts.append('<aside>Incomplete PubMed search. Only the successful query supplied records.</aside>')
        elif not live.get('fresh_search_complete'):
            parts.append('<p>Fresh source download has not completed successfully.</p>')
    else:
        parts.append('<p class="muted">Search scope: provided local collection · '
            + escape(str(scope.get('candidate_count', '?'))) + ' articles. '
            'These results do not cover all of PubMed. Questions work best in English.</p>')
    dates = scope.get('date_selection') or {}
    if dates.get('published_from') or dates.get('published_until'):
        parts.append('<p class="muted">Publication interval: ' + escape(dates.get('published_from') or 'unbounded')
            + ' to ' + escape(dates.get('published_until') or 'unbounded')
            + '. Partial dates match by interval overlap; unknown dates are excluded. Recency does not establish evidence quality.</p>')
    if report.get('status') in {'failed', 'interrupted'}:
        error = report.get('error', {})
        parts.append('<aside>Run ' + escape(report['status']) + ' at ' + escape(error.get('stage', 'setup'))
            + '. Completed search results remain available. ' + escape(error.get('message', '')) + '</aside>')
    selection = report.get('selection', {})
    parts.extend(_selection_summary(selection))
    parts.append('<h2>Answer</h2>')
    answer = report.get('answer', {})
    parts.extend('<aside>' + escape(note) + '</aside>' for note in verification_notes(answer))
    for warning in answer.get('warnings', []):
        if warning['code'] != 'incomplete_pubmed_search' or not live:
            parts.append('<aside>' + escape(warning['message']) + '</aside>')
    if answer.get('reason') == 'no-eligible-sources':
        parts.append('<p>No eligible sources remained after checking publication status and abstracts.</p>')
    if answer.get('reason') == 'context-budget-exhausted':
        parts.append('<aside>No article fit the generation limits. The model was not started.</aside>')
    status = answer.get('status', 'not_completed')
    messages = {'not_requested': 'Generation was not requested. Inspect the articles and source excerpts below.',
        'not_completed': 'Generation did not complete. Inspect any available source excerpts below.',
        'validation_failed': 'The generated draft failed validation; no answer is shown.',
        'insufficient_evidence': 'The supplied excerpts did not support an answer in this run.'}
    if status in messages:
        parts.append('<p>' + messages[status] + '</p>')
    elif status in {'answered', 'partial'}:
        findings = answer.get('answer_style') == 'source-findings'
        if findings:
            parts.append('<aside>Source findings — model-selected quotations with study context. '
                'The program checks quotation identity and applies limited scope exclusions. '
                'Scientific support and completeness have not been independently verified.</aside>')
        else:
            parts.append('<aside>' + ('Partial research draft' if status == 'partial' else 'Research draft')
                + ' — requires independent review. Exact quotations do not guarantee that a claim follows from them. '
                'The same model generated and reviewed these claims.</aside>')
        packet = answer.get('synthesis')
        if packet:
            parts.extend(_summary_html(packet))
            parts.append('<h3>Source quotations</h3>')
        source_titles = {source['pmid']: source.get('title') for source in report.get('context', {}).get('sources', [])}
        for claim in answer['claims']:
            if findings:
                first = claim['citations'][0]
                title = source_titles.get(first['pmid']) or claim.get('source_title') or 'Source study'
                parts.append('<article><p>' + source_link(first, title) + '</p>')
                if any(caution.get('code') == 'adult_eligibility_not_explicit'
                       for caution in claim.get('scope_cautions', [])):
                    parts.append('<p>Adult eligibility is not explicit in this abstract; applicability to adults is uncertain.</p>')
            else:
                parts.append('<article><p>' + escape(claim['text']) + '</p>')
            for citation in claim['citations']:
                qid = citation.get('quote_id')
                anchor = ' id="quote-' + escape(qid) + '"' if packet and qid else ''
                parts.append('<div' + anchor + '>' + source_link(citation, qid if anchor else citation['citation_id'])
                    + '<blockquote>' + escape(citation['quote']) + '</blockquote></div>')
            parts.append('</article>')
        if answer.get('limitations') and (not packet or packet.get('status') != 'partial'):
            parts.append('<p>Limitations: ' + escape(', '.join(answer['limitations']).replace('_', ' ')) + '.</p>')
    sources = report.get('context', {}).get('sources', [])
    packet = report.get('study_evidence', {})
    if packet.get('studies') and not answer.get('verification', {}).get('excluded'):
        parts.extend(_study_details(packet, sources))
    parts.append('<h2>Articles</h2>')
    hits = report.get('retrieval', {}).get('results', [])
    ranking = report.get('reranking', {}).get('ranking', [h['pmid'] for h in hits])
    by_id = {h['pmid']: h for h in hits}
    if not hits:
        parts.append('<p>No searchable articles were returned.</p>')
    if report.get('reranking', {}).get('status') == 'fallback':
        parts.append('<p>Reranking failed validation; the dense search order was retained.</p>')
    decisions = {row['pmid']: row for row in selection.get('candidates', [])}
    for n, pmid in enumerate(ranking, 1):
        hit = by_id[pmid]
        note = ''
        if pmid in decisions:
            row = decisions[pmid]
            note = ' · BGE #' + escape(str(row['dense_rank'])) + ' · ' + SELECTION_REASONS[row['reason']]
            if 'selection_rank' in row:
                note += ' · selection #' + escape(str(row['selection_rank']))
        parts.append('<article>' + pubmed_link(pmid, f'{n}. {hit.get("title") or "Untitled article"}')
            + '<p class="muted">PMID ' + escape(pmid) + ' · cosine similarity '
            + format(hit['score'], '.3f') + note + '</p></article>')
    if not packet.get('studies'):
        parts.append('<h2>Selected source excerpts</h2><p>These are retrieved source passages, '
            'not a judgment of relevance or a verified answer.</p>')
    if not sources:
        parts.append('<p>No source excerpts are available.</p>')
    elif not packet.get('studies'):
        for source in sources:
            parts.append('<article><p>' + source_link(source, source['citation_id'] + ' · ' + (source.get('title') or 'Untitled article'))
                + '</p><p class="muted">' + escape(source.get('section') or 'Unstructured abstract')
                + ' · source characters ' + str(source['char_start']) + '–' + str(source['char_end'])
                + '</p><blockquote>' + escape(source['text']) + '</blockquote></article>')
    parts.append('<p class="muted">Execution status: ' + escape(report.get('status', 'running')) + '</p></html>')
    return '\n'.join(parts)
