"""Strict, dependency-free API inputs and an allowlisted public report view.

Private run artifacts retain prompts and diagnostic details locally. This module
never imports the ML pipeline and never turns quotation identity or same-model
review into independent scientific verification.
"""

from dataclasses import dataclass
import math
import re
from typing import Optional

from .pubmed_query import plan_query
from .evidence_ranking import OMISSION_REASONS, SELECTION_REASONS
from .source_integrity import DESIGN_LABEL, STATUS_LABELS, answer_warnings
from .synthesis_contract import public_synthesis
from .verification import REASONS, selected_results
from .mvp import VERIFICATION_POLICY as POLICY
from .mvp import (ANSWER_STYLE, DEFAULT_CANDIDATE_LIMIT, DEFAULT_TOP_K, SELECTION_POLICY, STUDY_FIELDS,
                  MIN_CANDIDATE_LIMIT, MAX_CANDIDATE_LIMIT, MIN_TOP_K, MAX_TOP_K)


class RequestValidationError(ValueError):
    """The public request does not match the supported API contract."""


@dataclass(frozen=True)
class SearchRequest:
    question: str
    pubmed_query: Optional[str] = None
    limit: int = DEFAULT_CANDIDATE_LIMIT
    top_k: int = DEFAULT_TOP_K
    generate: bool = True
    answer_style: str = ANSWER_STYLE

    def __post_init__(self):
        if type(self.limit) is not int or not MIN_CANDIDATE_LIMIT <= self.limit <= MAX_CANDIDATE_LIMIT:
            raise RequestValidationError(f'limit must be an integer between {MIN_CANDIDATE_LIMIT} and {MAX_CANDIDATE_LIMIT}')
        if type(self.top_k) is not int or not MIN_TOP_K <= self.top_k <= MAX_TOP_K:
            raise RequestValidationError(f'top_k must be an integer between {MIN_TOP_K} and {MAX_TOP_K}')
        if type(self.generate) is not bool:
            raise RequestValidationError('generate must be a boolean')
        if not isinstance(self.answer_style, str) or self.answer_style != ANSWER_STYLE:
            raise RequestValidationError(f'answer_style must be {ANSWER_STYLE} for the MVP; draft is research-only')
        try:
            # Reuse the real limits and lexical validation. Do not replace the
            # caller's question with the transformed PubMed candidate query.
            plan_query(self.question, self.pubmed_query)
        except ValueError as exc:
            raise RequestValidationError(str(exc)) from exc

    @classmethod
    def from_payload(cls, payload):
        if not isinstance(payload, dict):
            raise RequestValidationError('Request body must be a JSON object')
        allowed = {'question', 'pubmed_query', 'limit', 'top_k', 'generate', 'answer_style'}
        unknown = set(payload) - allowed
        if unknown:
            names = ', '.join(sorted(str(key) for key in unknown))
            raise RequestValidationError('Unknown request fields: ' + names)
        if 'question' not in payload:
            raise RequestValidationError('question is required')
        return cls(**payload)


# XML paths produced by the PubMed/JATS parsers are public source locations,
# unlike filesystem paths contained elsewhere in private provenance objects.
_XML_PATH = re.compile(
    r'^(?:\./|/)(?:PubmedArticleSet|PubmedArticle|PubmedBookArticle|MedlineCitation|'
    r'BookDocument|article|front|body|Abstract|AbstractText)'
    r'(?:\[[0-9]+\])?(?:/[A-Za-z_][A-Za-z0-9_.:-]*(?:\[[0-9]+\])?)*$')
_LOCAL_PATH = re.compile(r'(?:^file:|^[~]|^[A-Za-z]:[\\/]|/(?:Users|private|tmp|home|var)/)')
_LICENSE_URI = re.compile(
    r'https?://creativecommons\.org/(?:licenses/by/(?:1\.0|2\.0|2\.5|3\.0|4\.0)|'
    r'publicdomain/zero/1\.0)/?$', re.I)
_TIMINGS = {
    'query_encoder_constructor_seconds', 'query_encode_seconds', 'dense_search_seconds',
    'retrieval_seconds', 'context_seconds', 'reranking_seconds', 'answer_seconds',
    'pipeline_seconds', 'synthesis_seconds',
}
# These are fixed program branch codes, never exception messages or model text.
_SAFE_ANSWER_REASONS = frozenset({
    'empty-context', 'context-budget-exhausted', 'model-abstained', 'support-review-complete',
    'no-claims-passed-support-review', 'no-bounded-source-quotes',
    'explicit-source-scope-blocks-all-articles',
    'requested-scope-unconfirmed',
    'scoped-source-findings-selected-not-scientifically-verified',
    'no-direct-scoped-source-findings', 'empty-pubmed-result', 'no-eligible-sources', 'generation-disabled',
})
_PREPARATION_TIMINGS = {
    'bge_tokenizer_load_seconds', 'pubmed_download_seconds', 'parsing_seconds',
    'windowing_seconds', 'passage_embeddings_seconds', 'index_validation_seconds',
    'answer_tokenizer_load_seconds',
}


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _dicts(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _texts(source, target, names, *, metadata=False, nullable=False):
    for name in names:
        value = source.get(name)
        if isinstance(value, str) and (not metadata or not _LOCAL_PATH.search(value)):
            target[name] = value
        elif nullable and name in source and value is None:
            target[name] = None


def _booleans(source, target, names):
    for name in names:
        if type(source.get(name)) is bool:
            target[name] = source[name]


def _numbers(source, target, names, *, integer=False, nonnegative=False):
    for name in names:
        value = source.get(name)
        valid = type(value) is int or (not integer and type(value) is float and math.isfinite(value))
        if valid and (not nonnegative or value >= 0):
            target[name] = value


def _string_list(value):
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _span(value):
    value = _mapping(value)
    start, end = value.get('char_start'), value.get('char_end')
    if type(start) is int and type(end) is int and 0 <= start <= end:
        return {'char_start': start, 'char_end': end}
    return {}


def _source_path(source, target):
    value = source.get('source_path')
    if isinstance(value, str) and _XML_PATH.fullmatch(value):
        target['source_path'] = value


def _source_url(source):
    pmcid, pmid = source.get('pmcid'), source.get('pmid')
    if source.get('source_kind') == 'fulltext' and isinstance(pmcid, str) and re.fullmatch(r'PMC[1-9][0-9]*', pmcid):
        return 'https://pmc.ncbi.nlm.nih.gov/articles/' + pmcid + '/'
    if isinstance(pmid, str) and re.fullmatch(r'[1-9][0-9]*', pmid):
        return 'https://pubmed.ncbi.nlm.nih.gov/' + pmid + '/'
    return None


def _source_reference(source):
    public = {}
    _texts(source, public, ('citation_id', 'quote_id', 'pmid', 'pmcid', 'window_id',
                            'text_version_id', 'source_kind'), metadata=True)
    _numbers(source, public, ('section_index',), integer=True, nonnegative=True)
    _source_path(source, public)
    public.update(_span(source))
    uri = source.get('license_uri')
    if isinstance(uri, str) and _LICENSE_URI.fullmatch(uri):
        public['license_uri'] = uri
    url = _source_url(source)
    if url is not None:
        public['url'] = url
    return public


def _citation(source):
    public = _source_reference(source)
    _texts(source, public, ('quote',))  # Preserve quotation bytes as text, no rewrite.
    _booleans(source, public, ('ambiguous',))
    if isinstance(source.get('matches'), list):
        public['matches'] = [span for row in source['matches'] if (span := _span(row))]
    return public


def _proof(source):
    public = {}
    field = source.get('field')
    if isinstance(field, str) and re.fullmatch(r'(?:title|question|(?:abstract|fulltext):[0-9]+)', field):
        public['field'] = field
    _source_path(source, public)
    public.update(_span(source))
    _numbers(source, public, ('section_index',), integer=True, nonnegative=True)
    _texts(source, public, ('pmid',), metadata=True)
    # A proof must identify source/question content, not just carry an opaque
    # provenance object with a local path. Its text remains verbatim.
    if 'field' in public or 'source_path' in public:
        _texts(source, public, ('text',))
    return public


def _caution(source):
    public = {}
    _texts(source, public, ('code', 'message'), metadata=True)
    if isinstance(source.get('source_proofs'), list):
        public['source_proofs'] = [proof for row in _dicts(source['source_proofs']) if (proof := _proof(row))]
    if isinstance(source.get('question_proof'), dict):
        proof = _proof(source['question_proof'])
        if proof:
            public['question_proof'] = proof
    return public


def _claim(source):
    public = {}
    _texts(source, public, ('claim_id', 'source_article_id', 'scope_quote_id'), metadata=True, nullable=True)
    _texts(source, public, ('text', 'source_title'), nullable=True)
    public['citations'] = [_citation(row) for row in _dicts(source.get('citations'))]
    if isinstance(source.get('scope_cautions'), list):
        public['scope_cautions'] = [_caution(row) for row in _dicts(source['scope_cautions'])]
    return public


def _checked_selection(source, evidence):
    check = source["verification"]
    status = check["citation_status"]
    if check["policy"] != POLICY or status not in ("exact", "not_checked", "invalid"):
        raise ValueError("Unknown verification policy")
    selected = selected_results(source["claims"], evidence)
    if selected and (status != "exact" or source.get("quote_identity_verified") is not True):
        raise ValueError("Unverified selection")
    catalog = {p["quote_id"]: s["pmid"] for s in evidence["studies"] for p in s["passages"]}
    excluded = []
    for row in check["excluded"]:
        key, reasons = row["quote_id"], row["reasons"]
        if (key in selected or catalog[key] != row["pmid"] or not isinstance(reasons, list)
                or not reasons or any(code not in REASONS for code in reasons)):
            raise ValueError("Invalid exclusion")
        excluded.append({"quote_id": key, "pmid": catalog[key], "reasons": list(reasons)})
    return {"policy": POLICY, "citation_status": status, "independent_validation": False, "excluded": excluded}


def _answer(source, evidence=None):
    public = {'status': source.get('status') if isinstance(source.get('status'), str) else None,
              'claims': [_claim(row) for row in _dicts(source.get('claims'))]}
    _texts(source, public, ('answer_style', 'support_check', 'verification_status'), metadata=True)
    _booleans(source, public, ('quote_identity_verified', 'semantic_support_verified',
                              'generated_factual_prose', 'answer_completeness_established'))
    if 'verification' in source:
        try:
            public['verification'] = _checked_selection(source, evidence)
        except (ValueError, KeyError, TypeError, IndexError):
            return {'status': 'validation_failed', 'claims': [], 'quote_identity_verified': False,
                    'verification': {'policy': POLICY, 'citation_status': 'invalid',
                                     'excluded': [], 'independent_validation': False}}
        public['semantic_support_verified'] = public['answer_completeness_established'] = False
        public['generated_factual_prose'] = False
    if isinstance(source.get('limitations'), list):
        public['limitations'] = _string_list(source['limitations'])
    warnings = _dicts(source.get('warnings'))
    safe = answer_warnings(any(row.get('code') == 'incomplete_pubmed_search' for row in warnings),
        (row['pmid'] for row in warnings if row.get('code') == 'linked_correction'
         and _source_url({'pmid': row.get('pmid')})))
    if safe:
        public['warnings'] = safe
    reason = source.get('reason')
    if (source.get('status') != 'validation_failed' and isinstance(reason, str)
            and reason in _SAFE_ANSWER_REASONS):
        public['reason'] = reason
    if (source.get('answer_style') == 'source-findings' and source.get('status') == 'partial'
            and source.get('quote_identity_verified') is True and public['claims']
            and isinstance(source.get('synthesis'), dict)):
        public['synthesis'] = public_synthesis(source['synthesis'], public['claims'])
        public['generated_factual_prose'] = public['synthesis']['status'] == 'partial'
        public['semantic_support_verified'] = public['answer_completeness_established'] = False
    # No draft, model calls, prompt payload, review internals or raw error reason.
    return public


def _evidence(source):
    public = _source_reference(source)
    _texts(source, public, ('title', 'journal', 'publication_date', 'section', 'text'), nullable=True)
    _numbers(source, public, ('article_rank', 'source_section_length'), integer=True, nonnegative=True)
    _numbers(source, public, ('window_cosine',))
    _texts(source, public, ('source_section_sha256', 'quote_sentence_policy'), metadata=True)
    if isinstance(source.get('quote_sentence_spans'), list):
        public['quote_sentence_spans'] = [span for row in source['quote_sentence_spans'] if (span := _span(row))]
    return public


def _articles(source):
    result = []
    for index, row in enumerate(_dicts(source.get('results')), 1):
        item = {}
        _texts(row, item, ('pmid', 'text_version_id'), metadata=True)
        _texts(row, item, ('title',), nullable=True)
        _numbers(row, item, ('rank', 'dense_rank'), integer=True, nonnegative=True)
        if 'rank' not in item:
            item['rank'] = index
        _numbers(row, item, ('score', 'cosine_distance'))
        url = _source_url(row)
        if url is not None:
            item['url'] = url
        result.append(item)
    return result


def _query_plan(source):
    public = {}
    _texts(source, public, ('method', 'sort', 'supported_scope', 'language_detection', 'topic_detection'), metadata=True)
    _texts(source, public, ('question', 'submitted_query', 'override', 'limitations'), nullable=True)
    _booleans(source, public, ('automatic_translation',))
    for name in ('conditions', 'interventions'):
        if isinstance(source.get(name), list):
            public[name] = _string_list(source[name])
    if isinstance(source.get('query_transformations'), list):
        transformations = []
        for row in _dicts(source['query_transformations']):
            item = {}
            _texts(row, item, ('rule',), metadata=True)
            _texts(row, item, ('removed_text', 'before', 'after'))
            item.update(_span(row))
            transformations.append(item)
        public['query_transformations'] = transformations
    return public


def _search_plan(source):
    """Project only planned terms, literal constraints and public budget counters."""
    budget = {}
    source_budget = _mapping(source.get('budget'))
    _numbers(source_budget, budget, ('candidate_limit', 'max_search_requests', 'max_fetch_requests',
             'max_http_attempts', 'http_attempts'), integer=True, nonnegative=True)
    _numbers(source_budget, budget, ('timeout_seconds', 'work_seconds', 'work_seconds_before_search',
             'work_seconds_after_search'), nonnegative=True)
    public = {'queries': [], 'budget': budget}
    _numbers(source, public, ('schema_version',), integer=True, nonnegative=True)
    for row in _dicts(source.get('queries')):
        item = {}
        _texts(row, item, ('purpose',), metadata=True)
        _texts(row, item, ('term', 'query_translation'), nullable=True)
        _numbers(row, item, ('query_index', 'candidate_limit', 'total_count', 'returned_count'),
                 integer=True, nonnegative=True)
        _booleans(row, item, ('limit_reached', 'truncated'))
        if row.get('status') in ('not_attempted', 'complete', 'failed'):
            item['status'] = row['status']
        if row.get('failure_kind') in ('request_failed', 'invalid_response'):
            item['failure_kind'] = row['failure_kind']
        for key in ('preserved_constraints', 'local_only_constraints'):
            item[key] = []
            for cue in _dicts(row.get(key)):
                span = _span(cue)
                _texts(cue, span, ('kind',), metadata=True)
                _texts(cue, span, ('text',))
                item[key].append(span)
        public['queries'].append(item)
    return public


def _pubmed_sources(rows):
    """Rebuild links from numeric identifiers. Never copy raw XML or diagnostics."""
    records = []
    for row in _dicts(rows):
        url = _source_url({'pmid': row.get('pmid')})
        if not url:
            continue
        item = {'pmid': row['pmid'], 'url': url, 'related': [], 'occurrences': []}
        _texts(row, item, ('title',), nullable=True)
        if 'study_designs' in row:
            item['study_designs'] = [label for label in _string_list(row['study_designs'])
                                     if DESIGN_LABEL.fullmatch(label)]
        if row.get('publication_date_source') in ('journal_issue', 'article_electronic', 'book:PubDate'):
            date = row.get('publication_date')
            if isinstance(date, str) and re.fullmatch(r'[0-9]{4}(?:-[0-9]{2}){0,2}', date):
                item.update(publication_date=date, publication_date_source=row['publication_date_source'])
        if row.get('publication_status') in ('ppublish', 'epublish', 'aheadofprint', 'ecollection', 'retracted'):
            item['publication_status'] = row['publication_status']
        _booleans(row, item, ('eligible_for_answer',))
        if row.get('abstract_status') in ('present', 'empty', 'missing'):
            item['abstract_status'] = row['abstract_status']
        for key in ('flags', 'exclusion_reasons'):
            item[key] = [flag for flag in _string_list(row.get(key)) if flag in STATUS_LABELS]
        for key, pattern in (('pmid_version', r'[0-9]+'), ('text_version_id', r'pubmed:[0-9]+:[a-f0-9]{64}'),
                             ('source_version_id', r'pubmed-record-v1:[a-f0-9]{64}')):
            if isinstance(row.get(key), str) and re.fullmatch(pattern, row[key]):
                item[key] = row[key]
        for link in _dicts(row.get('related')):
            target = _source_url({'pmid': link.get('pmid')})
            status = link.get('status')
            if target and isinstance(status, str) and status in STATUS_LABELS:
                item['related'].append({'pmid': link['pmid'], 'status': status, 'url': target})
        for hit in _dicts(row.get('occurrences')):
            position = {}
            _numbers(hit, position, ('query_index', 'rank'), integer=True, nonnegative=True)
            if (position.get('query_index') and position.get('rank') and 'source_version_id' in item
                    and hit.get('source_version_id') == item['source_version_id']):
                item['occurrences'].append({**position, 'source_version_id': item['source_version_id']})
        records.append(item)
    return records


def _search(source):
    public = {}
    _texts(source, public, ('source', 'snapshot_id', 'dataset_id', 'retrieved_started_at',
                            'retrieved_finished_at'), metadata=True)
    _texts(source, public, ('query_translation',))
    _booleans(source, public, ('fresh_search_complete',))
    _numbers(source, public, ('candidate_limit', 'total_pubmed_matches', 'fetched_article_count'), integer=True, nonnegative=True)
    if isinstance(source.get('query_plan'), dict):
        public['query_plan'] = _query_plan(source['query_plan'])
    if isinstance(source.get('search_plan'), dict):
        public['search_plan'] = _search_plan(source['search_plan'])
    coverage = _mapping(source.get('coverage'))
    if coverage.get('status') in ('pending', 'failed', 'partial', 'complete'):
        public['coverage'] = {'status': coverage['status']}
        _numbers(coverage, public['coverage'], ('failed_queries', 'limited_queries', 'truncated_queries',
                 'duplicate_hits', 'eligible_sources', 'excluded_sources', 'missing_abstracts'),
                 integer=True, nonnegative=True)
    if isinstance(source.get('sources'), list):
        public['sources'] = _pubmed_sources(source['sources'])
    return public


def _selection(source):
    """Only public decision codes, literal topics and article references."""
    public = {'policy': SELECTION_POLICY, 'candidates': []}
    _numbers(source, public, ('source_limit',), integer=True, nonnegative=True)
    if source.get('coverage_status') in ('mentions_found', 'insufficient', 'unknown'):
        public['coverage_status'] = source['coverage_status']
    if source.get('topic_origin') in ('question', 'suggested', 'unavailable'):
        public['topic_origin'] = source['topic_origin']
    for key in ('selected_pmids', 'context_pmids', 'omitted_pmids'):
        if key in source:
            public[key] = [p for p in _string_list(source[key]) if re.fullmatch('[1-9][0-9]*', p)]
    for key in ('planned_topics', 'covered_topics', 'unmatched_topics'):
        public[key] = [s for s in _string_list(source.get(key)) if not _LOCAL_PATH.search(s)]
    public['keywords'] = []
    for row in _dicts(source.get('keywords')):
        count = row.get('article_count')
        if (row.get('topic') in public['covered_topics'] and type(count) is int
                and 0 < count <= len(public.get('selected_pmids', []))):
            public['keywords'].append({'topic': row['topic'], 'article_count': count})
    for row in _dicts(source.get('candidates')):
        if not _source_url({'pmid': row.get('pmid')}):
            continue
        item = {'pmid': row['pmid'], 'matches': []}
        _numbers(row, item, ('dense_rank', 'selection_rank'), integer=True, nonnegative=True)
        _numbers(row, item, ('score',))
        if isinstance(row.get('reason'), str) and row['reason'] in SELECTION_REASONS:
            item['reason'] = row['reason']
        if isinstance(row.get('omission_reason'), str) and row['omission_reason'] in OMISSION_REASONS:
            item['omission_reason'] = row['omission_reason']
        for match in _dicts(row.get('matches')):
            label = match.get('topic')
            if (match.get('field') in ('title', 'abstract', 'keyword', 'mesh')
                    and isinstance(label, str) and not _LOCAL_PATH.search(label)):
                item['matches'].append({'topic': label, 'field': match['field']})
        item['added_topics'] = [s for s in _string_list(row.get('added_topics')) if s in public['covered_topics']]
        public['candidates'].append(item)
    return public


def _scope(source):
    public = {}
    _texts(source, public, ('source',), metadata=True)
    _numbers(source, public, ('candidate_count', 'searchable_count', 'window_count'), integer=True, nonnegative=True)
    if isinstance(source.get('missing_vector_pmids'), list):
        public['missing_vector_pmids'] = [pmid for pmid in source['missing_vector_pmids']
                                          if isinstance(pmid, str) and re.fullmatch(r'[1-9][0-9]*', pmid)]
    return public


def _timings(source, names):
    public = {}
    _numbers(source, public, names, nonnegative=True)
    return public


def _study_evidence(packet, selection):
    """Expose literal source sentences, never prompts or unrecognized labels."""
    public = {'studies': []}
    _numbers(packet, public, ('token_limit', 'quote_tokens'), integer=True, nonnegative=True)
    for study in _dicts(packet.get('studies')):
        if study.get('pmid') not in selection.get('context_pmids', []):
            continue
        item = _source_reference(study)
        _booleans(study, item, ('has_result',))
        item['missing_fields'] = [k for k in _string_list(study.get('missing_fields')) if k in STUDY_FIELDS]
        item['passages'] = []
        for row in _dicts(study.get('passages')):
            passage = _citation(row)
            _texts(row, passage, ('section',), nullable=True, metadata=True)
            _booleans(row, passage, ('null_language', 'primary_language', 'exclusion'))
            if row.get('role') in ('result', 'study_context', 'qualification', 'other'):
                passage['role'] = row['role']
            passage['fields'] = [k for k in _string_list(row.get('fields')) if k in STUDY_FIELDS]
            item['passages'].append(passage)
        public['studies'].append(item)
    return public


def public_report(report):
    """Project completed or partial pipeline artifacts into a JSON-safe API view.

    Pipeline execution status and answer status are separate. Opaque provenance,
    runtime diagnostics and error messages are deliberately not traversed.
    Explicit source quotations remain unchanged. Independent verification is
    false even if an upstream object contains a contrary metadata field.
    """
    if not isinstance(report, dict):
        raise ValueError('A pipeline report must be a mapping')
    answer, context = _mapping(report.get('answer')), _mapping(report.get('context'))
    result = {'schema_version': 1,
              'status': report.get('status') if isinstance(report.get('status'), str) else None,
              'answer': _answer(answer, report.get('study_evidence')),
              'articles': _articles(_mapping(report.get('retrieval'))),
              'evidence': [_evidence(row) for row in _dicts(context.get('sources'))],
              'search': _search(_mapping(report.get('live'))),
              'scope': _scope(_mapping(report.get('scope'))),
              'timings': _timings(_mapping(report.get('timings')), _TIMINGS),
              'preparation_timings': _timings(_mapping(report.get('preparation_timings')), _PREPARATION_TIMINGS),
              'independent_validation': False}
    _texts(report, result, ('request_id', 'stage', 'answer_style', 'created_at', 'finished_at'), metadata=True)
    _texts(report, result, ('question',))
    selection = _mapping(report.get('selection'))
    if selection.get('policy') == SELECTION_POLICY:
        result['selection'] = _selection(selection)
        if isinstance(report.get('study_evidence'), dict):
            result['study_evidence'] = _study_evidence(report['study_evidence'], result['selection'])
    _numbers(report, result, ('request_seconds',), nonnegative=True)
    _booleans(report, result, ('generate', 'runtime_closed', 'worker_reaped', 'deadline_exceeded'))
    native = _mapping(report.get('native_worker_cleanup'))
    if native:
        result['native_worker_cleanup'] = {}
        _booleans(native, result['native_worker_cleanup'],
            ('confirmed', 'worker_reaped', 'group_absent', 'forced'))
        _numbers(native, result['native_worker_cleanup'], ('cleanup_seconds',), nonnegative=True)
    return result
