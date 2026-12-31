"""One fresh PubMed request through verified artifacts and the selected answer pipeline."""

from datetime import datetime, timezone
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter

from medlens.evidence_ranking import select_evidence
from medlens.generation.context import digest, source_section
from medlens.inference.memory import peak_rss_bytes
from medlens.ingestion.pubmed import PubMedClient
from medlens.ingestion.snapshots import download_searches
from medlens.parsing.dataset import build_dataset, load_dataset
from medlens.pipeline import run_question, validate_answer_style
from medlens.question_plan import require_plan
from medlens.request_progress import publish, search_counts
from medlens.search_plan import BATCH_SIZE, WORK_SECONDS, plan_search, primary_query_plan
from medlens.reporting import render_report
from medlens.retrieval.bge_tokenizer import MODEL_ID, REVISION
from medlens.retrieval.embeddings import QUERY_INSTRUCTION, query_input
from medlens.retrieval.dense import DenseIndex
from medlens.retrieval.vector_cache import VectorCache, build_cached_embeddings
from medlens.retrieval.windows import build_windows
from medlens.source_integrity import answer_warnings, source_records


def local_encoder_policy(model_dir, *, device='mps', batch_size=16):
    """Declare the pinned policy without loading weights; the runtime checks it again."""
    source = json.loads((Path(model_dir)/'model-source.json').read_bytes())
    if source['model_id'] != MODEL_ID or source['revision'] != REVISION:
        raise ValueError('Live search requires the pinned BGE assets')
    return {'model': source, 'device': device, 'dtype': 'float32',
        'pooling': 'last_hidden_state[:,0,:]', 'normalization': 'L2', 'dimension': 768,
        'attention': 'eager', 'batch_size': batch_size, 'pad_token_id': 0, 'padding_side': 'right',
        'query_instruction': QUERY_INSTRUCTION, 'passage_instruction': None,
        'torch_version': version('torch'), 'transformers_version': version('transformers'),
        'numpy_version': version('numpy')}


def sample_memory(stage):
    row = {'stage': stage, 'process_peak_rss_bytes': peak_rss_bytes()}
    torch = sys.modules.get('torch')
    if torch is not None and torch.backends.mps.is_available():
        row.update(mps_tensor_bytes=torch.mps.current_allocated_memory(),
                   mps_driver_bytes=torch.mps.driver_allocated_memory())
    return row


def run_live_question(question, output, cache_root, *, tokenizer_loader, encoder_info,
                      encoder_factory, answer_tokenizer_loader, runtime_factory,
                      client=None, limit=100, pubmed_query=None, generate=True, top_k=10, answer_style='draft',
                      progress=None, release_accelerator=None):
    work_deadline = float(os.environ.get("MEDLENS_REQUEST_WORK_DEADLINE", monotonic() + WORK_SECONDS))
    validate_answer_style(answer_style)
    research_plan = require_plan(question)
    search_plan = plan_search(research_plan, limit=limit, override=pubmed_query)
    plan = primary_query_plan(question, pubmed_query, search_plan)
    if type(top_k) is not int or not 1 <= top_k <= 10 or type(generate) is not bool:
        raise ValueError('Invalid top-k or generation flag')
    output, cache_root = Path(output), Path(cache_root)
    if output.resolve().is_relative_to(cache_root.resolve()) or cache_root.resolve().is_relative_to(output.resolve()):
        raise ValueError('Request output and embedding cache must be disjoint')
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    coverage = {'status': 'pending', 'failed_queries': 0, 'limited_queries': 0, 'truncated_queries': 0}
    for index, row in enumerate(search_plan['queries'], 1):
        row.update(query_index=index, status='not_attempted')
    live = {'research_plan': research_plan, 'query_plan': plan, 'search_plan': search_plan,
            'coverage': coverage,
            'candidate_limit': limit, 'fresh_search_complete': False,
            'source': 'PubMed ESearch/EFetch', 'snapshot_directory': str((output/'snapshot').resolve())}
    prep, samples = {}, []
    paths = {key: str((output/key).resolve()) for key in ('dataset', 'windows', 'embeddings')}
    report = {'schema_version': 1, 'question': question, 'status': 'running', 'stage': 'setup',
              'runtime_load_count': 0, 'answer_style': answer_style, 'created_at': datetime.now(timezone.utc).isoformat()}

    counts = None

    def save(value):
        nonlocal report
        report = value
        value.update(live=live, preparation_timings=prep, input_paths=paths,
                     request_seconds=perf_counter()-started, memory_samples=samples)
        if value.get('scope') is not None:
            value['scope']['source'] = 'live-pubmed-candidate-subset'
        for name, payload in [('run.json', json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'),
                              ('report.html', render_report(value))]:
            temporary = output/(name+'.tmp')
            temporary.write_text(payload, encoding='utf-8');temporary.replace(output/name)
        publish(progress, value['stage'], value['status'], counts)

    def stage(name):
        report['stage'] = name
        samples.append(sample_memory(name));save(report)

    def measure(name, call):
        tick = perf_counter()
        try:return call()
        finally:prep[name+'_seconds'] = perf_counter()-tick

    def note_search(index, result):
        row = search_plan['queries'][index]
        if 'failure' in result:
            row.update(status='failed', failure_kind=result['failure']['kind'])
            coverage['failed_queries'] += 1
            return
        count = len(result['pmids'])
        row.update(status='complete', total_count=result['total_count'], returned_count=count,
                   query_translation=result['query_translation'], limit_reached=count == result['limit'],
                   truncated=count < result['total_count'])
        coverage['limited_queries'] += int(row['limit_reached'])
        coverage['truncated_queries'] += int(row['truncated'])

    def download():
        transport = client if client is not None else PubMedClient()
        budget = search_plan['budget']
        windows = [(row['term'], row['candidate_limit']) for row in search_plan['queries']]
        remaining = max(0.0, work_deadline - monotonic())
        budget['work_seconds_before_search'] = remaining
        try:
            with transport.request_window(seconds=remaining, max_attempts=budget['max_http_attempts']):
                return download_searches(transport, windows, output/'snapshot', limit=limit, batch_size=BATCH_SIZE,
                                         allow_partial=True, on_search=note_search)
        finally:
            budget['work_seconds_after_search'] = max(0.0, work_deadline - monotonic())

    def release():
        gc.collect()
        if release_accelerator:release_accelerator()

    def measured_runtime():
        instance = runtime_factory()
        samples.append(sample_memory('qwen-loaded'))
        class Runtime:
            tokenizer = instance.tokenizer
            metadata = instance.metadata
            def __getattr__(self, name):
                return getattr(instance, name)
            def close(self):
                close = getattr(instance, "close", None)
                if callable(close):close()
            def generate(self, *args, **kwargs):
                try:return instance.generate(*args, **kwargs)
                finally:samples.append(sample_memory('qwen-call-complete'))
        return Runtime()

    measured_runtime.identity = ({"engine": "disabled"} if runtime_factory is None
        else getattr(runtime_factory, "identity", {"engine": "custom"}))
    save(report)
    try:
        stage('query-validation')
        tokenizer, info = measure('bge_tokenizer_load', tokenizer_loader)
        query_input(tokenizer, question)  # Reject oversized query before network I/O.
        stage('pubmed-download')
        sm = measure('pubmed_download', download)
        searches = sm.get('searches', [sm])
        partial = sm['status'] == 'partial'
        coverage.update(status=sm['status'],
                        duplicate_hits=sum(len(row.get('pmids', [])) for row in searches) - len(sm['pmids']))
        # A failed transport has no saved response. Malformed responses are already counted.
        attempts = [r['attempts'] for r in sm['responses']]
        failed_attempts = sum(row['failure']['attempts'] for row in searches
                              if row.get('failure', {}).get('kind') == 'request_failed')
        search_plan['budget']['http_attempts'] = sum(attempts) + failed_attempts
        live.update(fresh_search_complete=not partial, snapshot_id=sm['snapshot_id'],
            query_translation=sm['query_translation'], total_pubmed_matches=sm['total_count'],
            fetched_article_count=len(sm['pmids']), retrieved_started_at=sm['started_at'],
            retrieved_finished_at=sm['finished_at'],
            request_attempts=attempts)
        counts = search_counts({'fetched_article_count': len(sm['pmids']),
                                'queries': search_plan['queries']}, search_plan)
        stage('parsing')
        dm = measure('parsing', lambda: build_dataset(output/'snapshot', output/'dataset', allow_partial=partial))
        live['dataset_id'] = dm['dataset_id']
        sources = source_records(load_dataset(output/'dataset').articles, searches)
        live['sources'] = sources
        eligible = sum(row['eligible_for_answer'] for row in sources)
        coverage.update(eligible_sources=eligible, excluded_sources=len(sources)-eligible,
                        missing_abstracts=sum(row['abstract_status'] != 'present' for row in sources))
        # Search-only callers may still inspect title matches without a primary abstract.
        title_only = any(row['exclusion_reasons'] in (['missing_abstract'], ['empty_abstract']) for row in sources)
        if not eligible and (generate or not title_only):
            report.update(status='complete', stage='complete',
                request_id=digest({'plan':plan, 'snapshot_id':sm['snapshot_id'], 'generate':generate, 'answer_style':answer_style}),
                scope={'source':'live-pubmed-candidate-subset','candidate_count':len(sources),'searchable_count':0,
                       'window_count':0,'missing_vector_pmids':[]},
                selection={**select_evidence(research_plan, [], {}), 'context_pmids': [], 'omitted_pmids': []},
                retrieval={'results':[]}, context={'sources':[],'status':'no-source-excerpts'},
                answer={'status':'insufficient_evidence' if generate else 'not_requested',
                        'reason':'no-eligible-sources' if sources else 'empty-pubmed-result',
                        'claims':[], 'model_calls':[]})
            if answer_style == 'source-findings':
                report['study_evidence'] = {'studies': []}
            if partial:
                report['answer']['warnings'] = answer_warnings(True, ())
        else:
            stage('windowing')
            wm = measure('windowing', lambda: build_windows(output/'dataset', tokenizer, info, output/'windows'))
            stage('passage-embeddings')
            cache = VectorCache(cache_root, encoder_info, info)
            try:
                em = measure('passage_embeddings', lambda: build_cached_embeddings(output/'windows',
                    cache, encoder_factory, output/'embeddings'))
                live['passage_cache'] = em['measurements']
                live['cache_policy_sha256'] = cache.policy_sha256
            finally:release()
            stage('index-validation')
            index = measure('index_validation', lambda: DenseIndex(output/'dataset', output/'windows', output/'embeddings'))
            for row in index.windows:source_section(index.articles[row['pmid']], row)
            live.update(window_artifact_id=wm['artifact_id'], embedding_artifact_id=em['artifact_id'])
            search_info = None
            if not generate and answer_tokenizer_loader is None:
                # The search-only application needs excerpt offsets, with no
                # generator vocabulary. Research callers may supply a tokenizer.
                answer_tokenizer = tokenizer
                search_info = {**info, 'special_tokens': False, 'payload_format': 'canonical-json-sources-v1',
                               'purpose': 'search-only'}
            else:
                answer_tokenizer = measure('answer_tokenizer_load', answer_tokenizer_loader)
            report = run_question(index, question, encoder_factory=encoder_factory,
                tokenizer=answer_tokenizer, runtime_factory=measured_runtime,
                generate=generate, rerank=False, top_k=top_k, answer_style=answer_style, checkpoint=save,
                release_accelerator=release, search_tokenizer_info=search_info, research_plan=research_plan)
    except (Exception, KeyboardInterrupt) as exc:
        if report['stage'] == 'pubmed-download':
            coverage['status'] = 'failed'
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
            error={'type':type(exc).__name__, 'message':str(exc), 'stage':report['stage']})
    finally:
        release()
    samples.append(sample_memory('finished'))
    report['finished_at'] = datetime.now(timezone.utc).isoformat()
    report['memory_scope'] = ('Peak RSS covers the pipeline process. Local inference children and accelerator '
                              'allocations are separate, potentially overlapping measurements.')
    save(report)
    return report
