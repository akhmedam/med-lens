"""Run a question against one verified local collection, preserving every stage."""

import gc
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from medlens.evidence_ranking import select_evidence
from medlens.mvp import CONTEXT_LIMIT
from medlens.generation.answers import AnswerError, generate_answer
from medlens.generation.context import ContextConfig, build_context, digest
from medlens.inference.qwen import MODEL_ID, REVISION
from medlens.reranking.listwise import apply_response, build_prompt
from medlens.source_integrity import answer_warnings, editorial_policy


ANSWER_STYLES = ("draft", "source-findings")


def validate_answer_style(answer_style):
    if not isinstance(answer_style, str) or answer_style not in ANSWER_STYLES:
        raise ValueError("answer_style must be draft or source-findings")


def tokenizer_identity(tokenizer):
    source = getattr(tokenizer, "_medlens_tokenizer_source", {})
    return {"model_id": source.get("model_id", MODEL_ID), "revision": source.get("revision", REVISION),
        "backend_sha256": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "chat_template_sha256": hashlib.sha256(
            str(getattr(tokenizer, "chat_template", None)).encode()).hexdigest(),
        "special_tokens": False, "payload_format": "canonical-json-sources-v1"}


def _retrieve(index, question, top_k, encoder_factory, release_accelerator, report, excluded):
    """Keep the encoder local to retrieval and publish hits before cleanup."""
    timings = report["timings"]
    started = perf_counter()
    encoder = encoder_factory()
    timings["query_encoder_constructor_seconds"] = perf_counter() - started
    try:
        index.verify_encoder(encoder)
        vectors, encoding = encoder.encode_queries([question])
        if vectors.shape != (1, 768):
            raise ValueError("Expected exactly one BGE query vector")
        query = vectors[0]
        timings["query_encode_seconds"] = encoding["encode_seconds"]
        search_started = perf_counter()
        hits, scores = index.search_with_scores(query, top_k + len(excluded))
        if excluded:
            hits = [hit for hit in hits if hit["pmid"] not in excluded][:top_k]
            for rank, hit in enumerate(hits, 1):
                hit["dense_rank"], hit["rank"] = hit["rank"], rank
        timings["dense_search_seconds"] = perf_counter() - search_started
        report["retrieval"] = {
            "method": "dense-cosine-max-window",
            "results": hits,
            "query_vector_sha256": hashlib.sha256(query.astype(np.float32).tobytes()).hexdigest(),
            "encoder": encoder.info,
            "encoding": encoding,
        }
    finally:
        del encoder
        gc.collect()
        if release_accelerator:
            release_accelerator()
    timings["retrieval_seconds"] = perf_counter() - started
    return [hit["pmid"] for hit in hits], scores


def run_question(index, question, *, encoder_factory, tokenizer, runtime_factory,
                 generate=False, rerank=False, top_k=10, answer_style="draft", checkpoint=None,
                 release_accelerator=None, search_tokenizer_info=None, research_plan=None):
    """Factories keep BGE and Qwen lifetimes sequential; Qwen is loaded at most once."""
    validate_answer_style(answer_style)
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty research question is required")
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("top_k must be between one and ten")
    if type(generate) is not bool or type(rerank) is not bool:
        raise ValueError("generate and rerank must be booleans")
    if search_tokenizer_info is not None and (generate or rerank):
        raise ValueError("Generator calls require the pinned answer tokenizer")
    if research_plan is not None and research_plan["question"] != question:
        raise ValueError("The evidence plan must describe the original question")
    info = tokenizer_identity(tokenizer) if search_tokenizer_info is None else search_tokenizer_info
    implementation = {name: hashlib.sha256(Path(__file__).parent.joinpath(name).read_bytes()).hexdigest()
        for name in ("pipeline.py", "reporting.py", "corpus.py", "pmc.py", "dates.py", "live.py", "pubmed_query.py", "retrieval/dense.py", "retrieval/embeddings.py",
            "question_plan.py", "search_plan.py", "source_integrity.py",
            "ingestion/pubmed.py", "ingestion/snapshots.py",
            "reranking/listwise.py", "inference/qwen.py", "inference/metal.py", "inference/backends.py",
            "inference/mlx.py", "inference/mlx_worker.py", "inference/profiles.py", "inference/structured.py",
            "inference/llama.py", "inference/llama_server.py",
            "generation/compact.py", "generation/context.py", "generation/study_fields.py",
            "generation/study_evidence.py", "generation/synthesis.py", "synthesis_contract.py",
            "generation/claim_scope.py", "generation/verification.py", "verification.py",
            "generation/answers.py", "generation/reviews.py", "generation/contracts.py", "generation/quotes.py")}
    for name in ("generation/source_scope.py", "generation/source_findings.py"):
        path = Path(__file__).parent / name
        implementation[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if research_plan is not None:
        for name in ("evidence_ranking.py", "mvp.py"):
            implementation[name] = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    # Keep frozen offline experiments on the original one-article policy.
    # The current quotation selector supports at most three article slots.
    context_config = (ContextConfig(selection_mode="study-passages" if research_plan else "results-methods",
                                   max_articles=CONTEXT_LIMIT if research_plan else 1)
        if answer_style == "source-findings" else None)
    identity = {"question": question, "dataset_id": index.dataset.manifest["dataset_id"],
        "window_artifact_id": index.window_manifest["artifact_id"],
        "embedding_artifact_id": index.embedding_manifest["artifact_id"],
        "top_k": top_k, "generate": generate, "rerank": rerank, "answer_style": answer_style, "tokenizer": info,
        "runtime_policy": getattr(runtime_factory, "identity", {"engine": "custom"}),
        "date_selection": getattr(index, "date_selection", None),
        "implementation_sha256": implementation}
    report = {"schema_version": 1, "request_id": digest(identity), **identity,
        "status": "running", "stage": "retrieval", "timings": {},
        "scope": {"source": "provided-local-collection", "candidate_count": len(index.articles),
            "searchable_count": len(index.articles) - len(index.missing_pmids),
            "window_count": len(index.windows), "missing_vector_pmids": index.missing_pmids,
            "date_selection": getattr(index, "date_selection", None)},
        "runtime_load_count": 0}
    started = perf_counter()
    runtime = None

    def save(stage):
        report["stage"] = stage
        if checkpoint:
            checkpoint(report)

    dropped = {}

    def pack_evidence(ranking, scores):
        started = perf_counter()
        save("context")
        selection = report.get("selection")
        shortlist = None
        if selection is not None:
            chosen = set(selection["selected_pmids"])
            shortlist = ([p for p in ranking if p in chosen] if rerank else selection["selected_pmids"])
            if context_config:
                shortlist = shortlist[:context_config.max_articles]
            shortlist = [p for p in shortlist if p not in dropped]
        context = build_context(
            index.dataset, index.window_manifest, index.windows,
            ranking, scores, tokenizer, info, config=context_config, selected_pmids=shortlist,
        )
        if selection is not None and context_config:
            from medlens.generation.study_evidence import study_evidence
            report["study_evidence"] = study_evidence(context, index, tokenizer)
        report["context"] = context
        if selection is not None:
            used = list(dict.fromkeys(row["pmid"] for row in context["sources"]))
            selection["context_pmids"] = used
            omitted = [p for p in selection["selected_pmids"] if p not in used]
            selection["omitted_pmids"] = omitted
            for row in selection["candidates"]:
                pmid = row["pmid"]
                row.pop("omission_reason", None)
                if pmid in omitted:
                    row["omission_reason"] = dropped.get(pmid, "no_excerpt" if pmid in shortlist else "article_limit")
        timings = report["timings"]
        elapsed = perf_counter() - started
        timings["context_seconds"] = timings.get("context_seconds", 0.0) + elapsed
        save("context-complete")

    def model():
        nonlocal runtime
        if runtime is None:
            runtime = runtime_factory()
            report["runtime_load_count"] += 1
            if tokenizer_identity(runtime.tokenizer) != info:
                raise ValueError("Runtime and evidence tokenizers differ")
            report["runtime"] = runtime.metadata
        return runtime

    def planned_findings(ranking, scores):
        from medlens.generation.source_findings import generate_source_findings_answer
        from medlens.inference.structured import SchemaBudgetError, check_schema_budget

        def generate_checked(prompt, **kwargs):
            # Prompt length has already been checked by chat_prompt. Keep the
            # runtime cold until the exact decoding schema fits as well.
            try:
                check_schema_budget(prompt["decoding_schema"])
            except SchemaBudgetError as exc:
                raise AnswerError(str(exc), code="schema_limit") from exc
            return model().generate(prompt, **kwargs)

        selector = SimpleNamespace(tokenizer=tokenizer, generate=generate_checked)
        while True:
            used = report["selection"]["context_pmids"]
            # Repacking can reassign quote IDs. Keep setup in the catalog and
            # scope choices, but never offer it as a finding, even in RESULTS.
            context_only_ids = {row["quote_id"] for study in report["study_evidence"]["studies"]
                                for row in study["passages"] if row["role"] == "study_context"}
            answer = generate_source_findings_answer(question, report["context"], selector,
                source_articles={p: index.articles[p] for p in used}, context_only_ids=context_only_ids)
            code = answer.get("validation_error", {}).get("code")
            if (runtime is not None or not used or answer.get("status") != "validation_failed"
                    or code not in ("schema_limit", "input_limit")):
                if dropped and not used and answer.get("reason") == "empty-context":
                    answer["reason"] = "context-budget-exhausted"
                return answer
            dropped[used[-1]] = code
            pack_evidence(ranking, scores)
            save("answer")

    try:
        save("retrieval")
        excluded, corrected = editorial_policy(index.dataset.articles)
        title_only = {p for p, a in index.articles.items()
                      if a.get("abstract_status") in ("missing", "empty") and not a.get("full_text")}
        # Keep title-only search results inspectable when no abstracts exist.
        if generate or rerank or (research_plan and index.articles.keys() - excluded - title_only):
            excluded.update(title_only)
        ranking, scores = _retrieve(
            index, question, top_k, encoder_factory, release_accelerator, report, excluded,
        )
        if research_plan is not None:
            report["selection"] = select_evidence(research_plan, report["retrieval"]["results"], index.articles)
        save("retrieval-complete")

        # Preserve evidence even when a later model load or rerank fails.
        pack_evidence(ranking, scores)

        tick = perf_counter()
        save("reranking")
        if rerank and len(ranking) > 1:
            instance = model()
            prompt = build_prompt(question, [index.articles[p] for p in ranking], instance.tokenizer)
            generated = instance.generate(prompt, max_new_tokens=128)
            result = apply_response(generated["text"], prompt["mapping"],
                hit_output_limit=generated["hit_output_limit"])
            report["reranking"] = {"status": "fallback" if result["fallback"] else "applied",
                "before_ranking": ranking, **result, "prompt": prompt, "generation": generated}
            ranking = result["ranking"]
        else:
            report["reranking"] = {"status": "skipped", "reason": "not-requested" if not rerank else "fewer-than-two-hits",
                "ranking": ranking}
        report["timings"]["reranking_seconds"] = perf_counter() - tick
        save("reranking-complete")

        if ranking != report["context"]["article_ranking"]:
            pack_evidence(ranking, scores)

        tick = perf_counter()
        save("answer")
        if generate and research_plan is not None and answer_style == "source-findings":
            from medlens.generation.verification import verify_selection
            report["answer"] = planned_findings(ranking, scores)
            verify_selection(report["answer"], research_plan, report["context"], report["study_evidence"],
                             index, tokenizer)
        elif generate:
            # An empty context can abstain without constructing a language model.
            instance = model() if report["context"]["sources"] else SimpleNamespace(tokenizer=tokenizer,
                answer_policy=getattr(runtime_factory, "identity", {}).get("answer_policy", "legacy-v6"))
            if answer_style == "source-findings":
                from medlens.generation.source_findings import generate_source_findings_answer
                allowed_articles = ({p: row for p, row in index.articles.items() if p not in excluded}
                                    if excluded else index.articles)
                report["answer"] = generate_source_findings_answer(question, report["context"], instance,
                    source_articles=allowed_articles)
            else:
                report["answer"] = generate_answer(question, report["context"], instance)
        else:
            report["answer"] = {"status": "not_requested", "claims": [], "reason": "generation-disabled"}
        context_pmids = {row["pmid"] for row in report["context"]["sources"]}
        warnings = answer_warnings(index.dataset.manifest.get("partial_search"), corrected & context_pmids)
        if warnings:
            report["answer"]["warnings"] = warnings
        answer = report["answer"]
        if (generate and research_plan is not None and answer_style == "source-findings"
                and answer["status"] == "partial" and answer["claims"]):
            from medlens.generation.synthesis import synthesize
            from medlens.synthesis_contract import fallback
            # Publish the accepted quotations before calling the same runtime.
            save("synthesis")
            synthesis_start = perf_counter()
            try:
                packet = synthesize(research_plan, answer, report["study_evidence"],
                                    report["selection"], index.articles, runtime)
            except (Exception, KeyboardInterrupt):
                answer["synthesis"] = fallback("generation_failed")
                raise
            answer["synthesis"] = packet
            answer["generated_factual_prose"] = packet["status"] == "partial"
            report["timings"]["synthesis_seconds"] = perf_counter() - synthesis_start
        report["timings"]["answer_seconds"] = perf_counter() - tick
        report["status"] = "complete"
        save("complete")
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "stage": report["stage"]}
        # Preserve completed retrieval/context even when loading or running Qwen fails.
    finally:
        # A native subprocess must be reaped on success, validation failure and error.
        # Keep the primary failure when cleanup also fails.
        if runtime is not None and callable(getattr(runtime, "close", None)):
            try:
                runtime.close()
                report["runtime_closed"] = True
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc), "stage": "runtime-cleanup"}
                report["runtime_closed"] = False
                if report["status"] in ("failed", "interrupted"):
                    report["cleanup_error"] = error
                else:
                    report.update(status="failed", error=error)
        report["timings"]["pipeline_seconds"] = perf_counter() - started
        if checkpoint:
            checkpoint(report)
    return report
