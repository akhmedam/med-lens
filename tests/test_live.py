"""Fresh source membership, cache reuse and failure isolation across complete requests."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs

from medlens.api_contract import public_report
from medlens.cli_output import render_result
from medlens.live import run_live_question
from medlens.pubmed_query import plan_query
from medlens.question_plan import QuestionScopeError, require_plan
from medlens.request_progress import Progress, search_counts
from medlens.ingestion.pubmed import PubMedError
from pubmed_helpers import make_client, search_json
from test_shared_corpus import Encoder as PassageEncoder, INFO
from test_windows import Tokenizer
from test_pipeline import Tokenizer as AnswerTokenizer
from test_answers import FakeRuntime, draft
from test_source_integrity import record, xml as records

QUESTION='Does cognitive behavioral therapy help adults with depression?'


def xml(pmid='1', body='alpha beta gamma'):
    return ('<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>'+pmid+
        '</PMID><Article><ArticleTitle>Depression evidence</ArticleTitle><Abstract>'+
        '<AbstractText Label="RESULTS">'+body+'</AbstractText></Abstract></Article>'+
        '</MedlineCitation></PubmedArticle></PubmedArticleSet>').encode()


class Encoder(PassageEncoder):
    def encode_queries(self, texts):return self.encode([[101,1000,102] for _ in texts])


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.tokenizer=Tokenizer();self.loads=[]
        self.runtime=FakeRuntime([draft(),[{'claim_id':'C1','verdict':'supported',
            'population_match':'match','comparison_match':'not_requested','outcome_match':'match',
            'reason':'supported_by_excerpt'}]])
        self.runtime.tokenizer=AnswerTokenizer();self.runtime.metadata={'fixture':True}
        self.runtime.close=Mock()
        def factory():self.loads.append('bge');return Encoder()
        self.factory=factory
        def runtime():self.loads.append('qwen');return self.runtime
        self.runtime_factory=runtime
    def run_request(self,name,events,**kwargs):
        client,_,transport=make_client(events)
        self.transport=transport
        return run_live_question(kwargs.pop('question', QUESTION),self.root/name,self.root/'cache',client=client,
            tokenizer_loader=lambda:(self.tokenizer,INFO),encoder_info=Encoder().info,
            encoder_factory=self.factory,answer_tokenizer_loader=AnswerTokenizer,
            runtime_factory=self.runtime_factory,release_accelerator=lambda:self.loads.append('release'),**kwargs)

    def test_progress_reports_only_retrieved_counts_before_encoding(self):
        events = []
        report = self.run_request('progress', [search_json(['1'], 1), PubMedError("PRIVATE"), xml()],
            question="Top 5 habits for sleep", limit=10, generate=False,
            progress=Progress(lambda stage, status, counts: events.append((stage, counts))))
        self.assertEqual(report["status"], "complete")
        observed = dict(events)
        self.assertIsNone(observed["pubmed-download"])
        self.assertEqual(observed["parsing"], {"fetched_article_count": 1, "queries": [
            {"status": "complete", "total_count": 1, "returned_count": 1}, {"status": "failed"}]})
        self.assertEqual(observed["passage-embeddings"], observed["parsing"])
        self.assertNotIn("PRIVATE", json.dumps(events))

    def test_progress_rejects_impossible_totals_and_counts_over_budget(self):
        plan = {"queries": [{"candidate_limit": 7}, {"candidate_limit": 3}]}
        def snapshot(fetched, count):
            return search_counts({"fetched_article_count": fetched, "queries": [
                {"status": "complete", "total_count": 2, "returned_count": 2},
                {"status": "complete", "total_count": 8, "returned_count": count}]}, plan)
        self.assertEqual(snapshot(3, 2)["fetched_article_count"], 3)
        for fetched, count in [(5, 2), (1, 2), (5, 4), (True, 1), (2, False), (2, -1)]:
            self.assertIsNone(snapshot(fetched, count))

    def test_only_search_terms_reach_pubmed_and_original_question_reaches_local_ranking(self):
        question = '  What are the top 5 lifestyle habits for improving symptoms of depression?  '
        encoded = []
        class RecordingEncoder(Encoder):
            def encode_queries(self, texts):
                encoded.extend(texts)
                return super().encode_queries(texts)
        self.factory = RecordingEncoder
        no_generation = Mock(side_effect=AssertionError('no language model'))
        no_generation.identity = {'engine': 'disabled'}
        self.runtime_factory = no_generation
        with patch('socket.socket', side_effect=AssertionError('unexpected network')):
            result = self.run_request('broad', [search_json(['1'], 1), search_json(['1'], 1), xml()],
                                      question=question, limit=10, generate=False)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(encoded, [question])
        no_generation.assert_not_called()
        calls = [parse_qs(request.data.decode()) for _, request, _ in self.transport.calls]
        self.assertEqual(len(calls), 3)
        self.assertEqual([row['term'][0] for row in calls[:2]], [
            'lifestyle habits symptoms of depression',
            '(lifestyle habits symptoms of depression) AND (systematic[sb] OR meta-analysis[pt])'])
        self.assertEqual([row['retmax'][0] for row in calls[:2]], ['7', '3'])
        self.assertEqual(calls[2]['id'], ['1'])
        live = result['live']
        self.assertEqual(live['fetched_article_count'], 1)
        self.assertIsNone(live['total_pubmed_matches'])
        plan = live['search_plan']
        self.assertEqual([q['returned_count'] for q in plan['queries']], [1, 1])
        self.assertEqual([q['query_translation'] for q in plan['queries']], ['translated query'] * 2)
        self.assertEqual(plan['budget']['http_attempts'], 3)
        search = public_report(result)['search']
        self.assertEqual(search['coverage']['duplicate_hits'], 1)
        source, = search['sources']
        self.assertEqual([(h['query_index'], h['rank']) for h in source['occurrences']], [(1, 1), (2, 1)])
        self.assertEqual({h['source_version_id'] for h in source['occurrences']}, {source['source_version_id']})
        self.assertLessEqual(plan['budget']['work_seconds_after_search'], plan['budget']['work_seconds_before_search'])
        self.assertIn('meta-analysis[pt]', (self.root/'broad/report.html').read_text(encoding='utf-8'))

    def test_expired_worker_deadline_prevents_any_pubmed_request(self):
        with patch.dict(os.environ, {'MEDLENS_REQUEST_WORK_DEADLINE': '0'}):
            report = self.run_request('late', [], question='Overview of sleep', generate=False)
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(report['stage'], 'pubmed-download')
        self.assertFalse(report['live']['fresh_search_complete'])
        self.assertEqual(self.transport.calls, [])

    def test_partial_search_allows_answer_with_a_visible_warning(self):
        report = self.run_request('partial', [search_json(['1'], 1), PubMedError('private failure'), xml()],
                                  question='Top 5 habits for sleep')
        result = public_report(report)
        self.assertEqual(result['status'], 'complete')
        self.assertFalse(result['search']['fresh_search_complete'])
        self.assertEqual(result['search']['coverage']['status'], 'partial')
        self.assertEqual(result['search']['coverage']['failed_queries'], 1)
        first, second = result['search']['search_plan']['queries']
        self.assertEqual(first['status'], 'complete')
        self.assertEqual(second['status'], 'failed')
        self.assertEqual(second['failure_kind'], 'request_failed')
        self.assertNotIn('returned_count', second)
        self.assertEqual(len(self.transport.calls), 3)
        self.assertEqual(result['answer']['claims'][0]['citations'][0]['pmid'], '1')
        self.assertEqual(result['answer']['warnings'][0]['code'], 'incomplete_pubmed_search')
        self.assertNotIn('private failure', json.dumps(result))
        page = (self.root/'partial/report.html').read_text(encoding='utf-8')
        self.assertIn('Incomplete PubMed search', page)
        self.assertIn('Search failed', page)
        view = render_result({'result': result})
        self.assertIn('Неполный поиск PubMed', view)
        self.assertIn('Ошибка поиска PubMed', view)

    def test_first_window_invalid_second_exactly_at_limit_preserves_query_index(self):
        result = public_report(self.run_request('secondary', [b'bad', search_json(['2'], 1), xml('2')],
                               question='Top 5 habits for sleep', limit=2, generate=False))
        search = result['search']
        first, second = search['search_plan']['queries']
        self.assertEqual(first['failure_kind'], 'invalid_response')
        self.assertEqual(search['search_plan']['budget']['http_attempts'], 3)
        self.assertTrue(second['limit_reached'])
        self.assertFalse(second['truncated'])
        self.assertEqual(search['coverage']['limited_queries'], 1)
        self.assertEqual(search['coverage']['truncated_queries'], 0)
        self.assertEqual(search['sources'][0]['occurrences'][0]['query_index'], 2)
        self.assertIn('достигнут лимит', render_result({'result': result}))
        self.assertNotIn('qwen', self.loads)

    def test_truncation_is_visible_even_when_all_searches_succeed(self):
        result = public_report(self.run_request('limited', [search_json(['1'], 20), xml()], limit=1, generate=False))
        search = result['search']
        self.assertTrue(search['fresh_search_complete'])
        self.assertEqual(search['coverage']['truncated_queries'], 1)
        self.assertEqual(search['coverage']['failed_queries'], 0)
        self.assertTrue(search['search_plan']['queries'][0]['truncated'])
        self.assertIn('за пределами выборки', render_result({'result': result}))

    def test_incomplete_search_without_usable_data_fails_visibly(self):
        for i, events in enumerate(([b'bad', b'bad'], [search_json([], 0), b'bad'],
                                    [b'bad', search_json(['1'], 1), xml('2')])):
            result = public_report(self.run_request(f'failed{i}', events, question='Top 5 habits for sleep'))
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(result['search']['coverage']['status'], 'failed')
            self.assertGreater(result['search']['coverage']['failed_queries'], 0)
            self.assertEqual(result['answer']['claims'], [])
        self.assertNotIn('qwen', self.loads)

    def test_no_eligible_sources_preserves_inspection_links_without_inference(self):
        body = records(record('1'), record('2', links=[('RetractionOf', '1')]), record('3', abstract=None),
                       record('4', links=[('ExpressionOfConcernIn', '5')]))
        result = public_report(self.run_request('blocked', [search_json(['1', '2', '3', '4'], 4), body]))
        self.assertEqual(result['answer']['reason'], 'no-eligible-sources')
        self.assertEqual(result['search']['coverage']['excluded_sources'], 4)
        self.assertEqual(result['search']['coverage']['missing_abstracts'], 1)
        self.assertEqual(result['articles'], [])
        self.assertEqual(result['evidence'], [])
        view = render_result({'result': result})
        page = (self.root/'blocked/report.html').read_text(encoding='utf-8')
        for label in ('Retracted publication', 'Retraction notice', 'Article with an expression of concern',
                      'No primary abstract', 'https://pubmed.ncbi.nlm.nih.gov/5/'):
            self.assertIn(label, view)
            self.assertIn(label, page)
        self.assertNotIn('bge', self.loads)
        self.assertNotIn('qwen', self.loads)

    def test_only_notices_skip_search_weights_but_remain_visible(self):
        body = records(record('1', types=['Published Erratum']))
        result = public_report(self.run_request('notices', [search_json(['1'], 1), body], generate=False))
        self.assertEqual(result['answer']['status'], 'not_requested')
        self.assertEqual(result['articles'], [])
        self.assertEqual(result['search']['sources'][0]['flags'], ['correction_notice'])
        self.assertNotIn('bge', self.loads)

    def test_retraction_overrides_cached_text_and_refills_top_k_with_corrected_article(self):
        ids = ['1', '2', '3', '4', '5']
        def events(links):
            return [search_json(ids, 5), records(record('1', links=links), record('2', abstract=None),
                record('3', links=[('ExpressionOfConcernIn', '8')]), record('4', links=[('ErratumFor', '5')]),
                record('5', title='Corrected &lt;script&gt;'))]
        before = self.run_request('before', events([]), generate=False)
        with patch('medlens.generation.source_findings.generate_source_findings_answer',
                   return_value={'status': 'partial', 'claims': []}) as generator:
            after = self.run_request('after', events([('RetractionIn', '7')]), top_k=1, answer_style='source-findings')
        self.assertEqual(after['status'], 'complete')
        self.assertEqual(after['live']['passage_cache']['encoded_inputs'], 0)
        old = before['live']['sources'][0]
        result = public_report(after)
        new = result['search']['sources'][0]
        self.assertEqual(old['text_version_id'], new['text_version_id'])
        self.assertNotEqual(old['source_version_id'], new['source_version_id'])
        self.assertEqual(new['flags'], ['retracted'])
        self.assertEqual([a['pmid'] for a in result['articles']], ['5'])
        self.assertEqual({s['pmid'] for s in result['evidence']}, {'5'})
        self.assertEqual(set(generator.call_args.kwargs['source_articles']), {'5'})
        warning, = result['answer']['warnings']
        self.assertEqual((warning['code'], warning['pmid']), ('linked_correction', '5'))
        self.assertIn('опубликовано исправление', render_result({'result': result}))
        page = (self.root/'after/report.html').read_text(encoding='utf-8')
        self.assertIn('PMID 5 has a linked correction', page)
        self.assertIn('Corrected &lt;script&gt;', page)
        self.assertNotIn('<script>', page)

    def test_scope_problem_stops_before_files_network_tokenizers_or_weights(self):
        client, _, transport = make_client([])
        loader = Mock(side_effect=AssertionError("unexpected loader"))
        for question in ("Is it effective for depression?", "Should I take aspirin?"):
            with self.assertRaises(QuestionScopeError):
                run_live_question(question, self.root/'blocked', self.root/'cache', client=client,
                    pubmed_query='exercise[Title]', tokenizer_loader=loader, encoder_info={},
                    encoder_factory=loader, answer_tokenizer_loader=loader, runtime_factory=loader)
        loader.assert_not_called()
        self.assertEqual(len(transport.calls), 0)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_empty_search_keeps_original_scope_and_exact_override_separate(self):
        override = '  "CBT"[Title] OR exercise[Title]  '
        result = self.run_request('planned', [search_json([], 0)], pubmed_query=override, generate=False)
        live = result['live']
        self.assertEqual(live['research_plan'], require_plan(QUESTION))
        self.assertEqual(live['query_plan']['submitted_query'], override)
        self.assertEqual(parse_qs(self.transport.calls[0][1].data.decode())['term'], [override])
        saved = json.loads((self.root/'planned/run.json').read_bytes())
        self.assertEqual(saved['live']['research_plan'], live['research_plan'])
        self.assertIn('Research plan', (self.root/'planned/report.html').read_text(encoding="utf-8"))
        self.assertEqual(len(self.transport.calls), 1)

    def test_fresh_query_generates_and_reviews_exact_citation_without_reranker(self):
        r=self.run_request('one',[search_json(['1'],1),xml()])
        self.assertEqual(r['status'],'complete');self.assertTrue(r['live']['fresh_search_complete'])
        self.assertEqual(r['answer']['claims'][0]['citations'][0]['pmid'],'1')
        self.assertEqual(r['answer']['claims'][0]['citations'][0]['quote'],'alpha beta gamma')
        self.assertEqual(r['runtime_load_count'],1);self.assertEqual(r['reranking']['status'],'skipped')
        self.assertEqual([limit for _,limit in self.runtime.calls],[768,512])
        self.assertLess(self.loads.index('release'),self.loads.index('qwen'))
        self.assertTrue(r['runtime_closed']);self.runtime.close.assert_called_once_with()
        self.assertEqual(len(self.transport.calls),2)
        page=(self.root/'one/report.html').read_text();self.assertIn('Fresh PubMed',page)
        self.assertNotIn('provided local collection',page)

    def test_every_request_refetches_but_unchanged_vectors_reuse_cache(self):
        a=self.run_request('a',[search_json(['1'],1),xml()],generate=False)
        before=self.loads.count('bge')
        b=self.run_request('b',[search_json(['1'],1),xml()],generate=False)
        self.assertNotEqual(a['live']['snapshot_id'],b['live']['snapshot_id'])
        self.assertNotEqual(a['live']['dataset_id'],b['live']['dataset_id'])
        self.assertEqual(b['live']['passage_cache']['encoded_inputs'],0)
        self.assertEqual(self.loads.count('bge')-before,1) # fresh query embedding only
        self.assertNotEqual(a['context']['sources'][0]['provenance'],b['context']['sources'][0]['provenance'])
        self.assertNotIn('qwen',self.loads);self.assertEqual(len(self.transport.calls),2)

    def test_membership_changes_do_not_leave_previous_articles_in_results(self):
        self.run_request('a',[search_json(['1'],1),xml()],generate=False)
        b=self.run_request('b',[search_json(['2'],1),xml('2')],generate=False)
        self.assertEqual([h['pmid'] for h in b['retrieval']['results']],['2'])
        self.assertEqual(b['live']['passage_cache']['encoded_inputs'],0)

    def test_changed_text_reencodes_and_keeps_exact_new_evidence(self):
        self.run_request('a',[search_json(['1'],1),xml()],generate=False)
        b=self.run_request('b',[search_json(['1'],1),xml(body='new source finding')],generate=False)
        self.assertEqual(b['live']['passage_cache']['encoded_inputs'],1)
        self.assertEqual(b['context']['sources'][0]['text'],'new source finding')

    def test_empty_live_result_abstains_before_encoder_or_qwen_weights(self):
        r=self.run_request('empty',[search_json([],0)])
        self.assertEqual(r['status'],'complete');self.assertEqual(r['answer']['status'],'insufficient_evidence')
        self.assertNotIn('bge',self.loads);self.assertNotIn('qwen',self.loads)
        self.assertEqual(len(self.transport.calls),1)
        self.assertTrue((self.root/'empty/dataset/manifest.json').exists())

    def test_upstream_error_never_falls_back_to_earlier_success(self):
        self.run_request('prior',[search_json(['1'],1),xml()],generate=False)
        r=self.run_request('failure',[PubMedError('fixture upstream failure')])
        self.assertEqual(r['status'],'failed');self.assertFalse(r['live']['fresh_search_complete'])
        self.assertNotIn('retrieval',r);self.assertNotIn('qwen',self.loads)
        self.assertEqual(json.loads((self.root/'failure/snapshot/manifest.json').read_text())['status'],'failed')

    def test_corrupt_cache_stops_fresh_request_without_inference_or_overwrite(self):
        self.run_request('a',[search_json(['1'],1),xml()],generate=False)
        p=next((self.root/'cache').glob('*/*.bin'));data=p.read_bytes();p.write_bytes(data[:-1]+bytes([data[-1]^1]))
        r=self.run_request('corrupt',[search_json(['1'],1),xml()])
        self.assertEqual(r['status'],'failed');self.assertEqual(r['error']['type'],'CacheError')
        self.assertTrue(r['live']['fresh_search_complete']);self.assertNotIn('qwen',self.loads)

    def test_existing_output_and_overlapping_cache_rejected_without_network(self):
        self.run_request('a',[search_json([],0)])
        with self.assertRaises(FileExistsError):self.run_request('a',[])
        with self.assertRaises(ValueError):
            run_live_question(QUESTION,self.root/'other',self.root/'other/cache',
                tokenizer_loader=Mock(),encoder_info={},encoder_factory=Mock(),
                answer_tokenizer_loader=Mock(),runtime_factory=Mock())
        self.assertFalse((self.root/'other').exists())

    def test_generation_failure_preserves_fresh_search_and_evidence(self):
        self.runtime.generate=Mock(side_effect=RuntimeError('fixture model failed'))
        r=self.run_request('model',[search_json(['1'],1),xml()])
        self.assertEqual(r['status'],'failed');self.assertEqual(r['error']['stage'],'answer')
        self.assertEqual(r['context']['sources'][0]['pmid'],'1')
        self.assertTrue(r['live']['fresh_search_complete'])
        self.runtime.close.assert_called_once_with()


class QueryTests(unittest.TestCase):
    def test_original_question_and_every_lexical_transformation_are_recorded(self):
        question='Compare CBT and SSRIs for adolescent depression at 12 weeks?'
        result=plan_query(question)
        self.assertEqual(result['question'],question)
        self.assertEqual(result['submitted_query'],'CBT and SSRIs for adolescent depression at 12 weeks')
        self.assertEqual(result['method'],'lexical-question-scaffold-pubmed-atm-v2')
        self.assertEqual(result['conditions'],[])
        self.assertEqual(result['interventions'],[])
        removals=[change for change in result['query_transformations'] if 'char_start' in change]
        self.assertEqual([change['removed_text'] for change in removals],['Compare','?'])
        cursor=0;pieces=[]
        for change in removals:
            start,end=change['char_start'],change['char_end']
            self.assertEqual(question[start:end],change['removed_text'])
            pieces.extend((question[cursor:start],' '));cursor=end
        pieces.append(question[cursor:])
        self.assertEqual(' '.join(''.join(pieces).split()),result['submitted_query'])
        self.assertIn('query_translation',result['limitations'])

    def test_varied_biomedical_questions_do_not_need_a_disease_allowlist(self):
        questions=(
            'Does aspirin reduce myocardial infarction risk in older adults?',
            'Does metformin reduce HbA1c in adults with type 2 diabetes?',
            'Does remdesivir reduce hospitalization in adults with COVID-19?',
            'Does exercise reduce migraine frequency in adolescents?',
            'Does oral rehydration reduce diarrhea duration in children under 5?',
            'How does TNF-α regulate NF-κB signaling in macrophages?',
            'Is β-amyloid associated with cognitive decline in APOE ε4 carriers?',
        )
        for question in questions:
            with self.subTest(question=question):
                result=plan_query(question)
                self.assertEqual(result['question'],question)
                self.assertTrue(result['submitted_query'])
                self.assertNotIn('Depressive Disorder',result['submitted_query'])
        self.assertEqual(plan_query('How does TNF-α regulate NF-κB signaling?')['submitted_query'],
            'TNF-α regulate NF-κB signaling')

    def test_question_operators_are_not_required_pubmed_content_terms(self):
        question='In adults, how does treatment X compare with treatment Y for outcome Z?'
        result=plan_query(question)
        self.assertEqual(result['submitted_query'],'In adults, treatment X with treatment Y for outcome Z')
        self.assertEqual(result['question'],question)
        self.assertIn('compare',[change.get('removed_text') for change in result['query_transformations']])

    def test_reference_role_scaffolding_does_not_remove_the_named_reference(self):
        result=plan_query('What is the accuracy of sensor X using assay Y as a gold standard?')
        self.assertEqual(result['submitted_query'],'the accuracy of sensor X assay Y')
        self.assertIn('assay Y',result['submitted_query'])
        self.assertIn('as a gold standard',[change.get('removed_text') for change in result['query_transformations']])

    def test_quotes_biomarkers_and_directly_negated_predicates_are_protected(self):
        question='Does REDUCE-IT improve HER2+ and BRCA1/2 outcomes involving TNF‑associated signaling?'
        term=plan_query(question)['submitted_query']
        for token in ('REDUCE-IT','HER2+','BRCA1/2','TNF‑associated'):
            self.assertIn(token,term)
        self.assertEqual(plan_query('Does "compare" affect β-amyloid?')['submitted_query'],'"compare" β-amyloid')
        self.assertEqual(plan_query('Does X not reduce Y?')['submitted_query'],'X not reduce Y')
        self.assertEqual(plan_query('IS expression and DO concentration')['submitted_query'],'IS expression and DO concentration')

    def test_explicit_override_is_exact_without_scaffold_or_boolean_injection(self):
        expression='  (metformin[Title/Abstract] OR GLP-1[Title/Abstract]) AND HbA1c  '
        result=plan_query(QUESTION,expression)
        self.assertEqual(result['override'],expression)
        self.assertEqual(result['submitted_query'],expression)
        self.assertEqual(result['method'],'explicit-pubmed-query-v2')
        self.assertEqual(result['query_transformations'],[])
        self.assertEqual(plan_query(QUESTION,'"compare"[Journal]')['submitted_query'],'"compare"[Journal]')
        self.assertEqual(plan_query(QUESTION,QUESTION)['submitted_query'],QUESTION)

    def test_transport_validation_does_not_claim_language_or_topic_detection(self):
        for question in ('What is the weather?', 'Лечение диабета', '  HER2+ breast cancer  '):
            result=plan_query(question)
            self.assertEqual(result['question'],question)
            self.assertEqual(result['language_detection'],'not-performed')
            self.assertEqual(result['topic_detection'],'not-performed')
            self.assertFalse(result['automatic_translation'])
            self.assertEqual(result['supported_scope'],'English biomedical research questions')

    def test_question_and_override_boundaries_and_no_searchable_terms(self):
        self.assertEqual(plan_query('a'*8000)['submitted_query'],'a'*8000)
        self.assertEqual(plan_query(QUESTION,'β'*4000)['submitted_query'],'β'*4000)
        for question in (None,True,42,'','   ','a'*8001,'Does compare reduce?'):
            with self.subTest(question_type=type(question).__name__),self.assertRaises(ValueError):
                plan_query(question)
        for expression in (True,42,'','   ','a'*4001):
            with self.subTest(override_type=type(expression).__name__),self.assertRaises(ValueError):
                plan_query(QUESTION,expression)

    def test_control_characters_are_rejected_without_changing_valid_unicode(self):
        for character in ('\x00','\t','\n','\r','\x1f','\x7f','\x85','\u200b','\u202e','\u2028','\u2029','\ud800'):
            with self.subTest(control=ascii(character)):
                with self.assertRaises(ValueError):plan_query('IL-6'+character+' diabetes')
                with self.assertRaises(ValueError):plan_query(QUESTION,'HER2'+character+' cancer')
        expression='TNF-α[Title/Abstract] AND β-blockers AND HER2+'
        self.assertEqual(plan_query('BRCA1/2 and HER2+ breast cancer',expression)['submitted_query'],expression)
