"""Plain terminal views of the public research-job envelope."""

import math

from .source_integrity import STATUS_LABELS
from .synthesis_contract import FALLBACKS, KINDS, LIMITS, SIGNALS, grouped_findings
from .verification import verification_notes


_JOB_STATUSES = {
    "queued": "ожидает запуска", "running": "выполняется", "succeeded": "завершено",
    "failed": "ошибка", "interrupted": "прервано",
}
_ANSWER_STATUSES = {
    "answered": "исследовательский черновик", "partial": "частичный исследовательский черновик",
    "insufficient_evidence": "недостаточно доказательств; ответ не сформирован",
    "validation_failed": "проверка ответа не пройдена; ответ скрыт",
    "not_requested": "генерация не запрашивалась (только поиск)",
    "not_completed": "не сформирован",
}
_ABSTENTION_REASONS = {
    "empty-pubmed-result": "PubMed не вернул статей.",
    "no-eligible-sources": "Среди загруженных записей нет подходящих источников для ответа.",
    "empty-context": "Фрагменты для ответа отсутствуют.",
    "context-budget-exhausted": "Ни одна статья не поместилась в лимиты генерации. Модель не запускалась.",
    "model-abstained": "Модель отказалась формировать ответ.",
    "no-claims-passed-support-review": "Утверждения отклонены проверкой поддержки источниками.",
    "no-bounded-source-quotes": "Подходящие цитаты не найдены.",
    "explicit-source-scope-blocks-all-articles": "Найденные статьи не соответствуют ограничениям вопроса.",
    "no-direct-scoped-source-findings": "Прямые находки по вопросу не найдены.",
}


def safe_text(value):
    """Escape terminal controls without dropping or truncating source text."""
    if value is None:
        return ""
    result = []
    for char in str(value):
        code = ord(char)
        if code < 32 or 127 <= code <= 159:
            result.append("\\x" + format(code, "02x"))
        elif 0xD800 <= code <= 0xDFFF or 0x202A <= code <= 0x202E or 0x2066 <= code <= 0x2069:
            result.append("\\u" + format(code, "04x"))
        else:
            result.append(char)
    return "".join(result)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _rows(value):
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _label(table, value, fallback):
    return table.get(value, safe_text(value) or fallback) if isinstance(value, str) else fallback


def _reference(source):
    parts = []
    for key, label in (("citation_id", ""), ("pmid", "PMID "), ("pmcid", "PMCID ")):
        if source.get(key):
            parts.append(label + safe_text(source[key]))
    return " · ".join(parts) or "источник"


def _source_lines(source):
    lines = ["  [" + _reference(source) + "]"]
    if source.get("url"):
        lines.append("  " + safe_text(source["url"]))
    return lines


def _synthesis_lines(packet):
    if packet.get("status") != "partial":
        message = FALLBACKS.get(packet.get("reason"), FALLBACKS["invalid_output"])
        return ["", message + " The original quotations are available below."]

    def statement(row):
        return safe_text(row["text"]) + " [" + ", ".join(map(safe_text, row["quote_ids"])) + "]"

    lines = ["", "Research summary · partial"]
    if packet["summary"]:
        lines.append(statement(packet["summary"]))
    for group in grouped_findings(packet["findings"]):
        lines.append("\n" + safe_text(group[0]["topic"]))
        for row in group:
            label = KINDS[row["kind"]] + " · " + SIGNALS[row["signal"]]
            lines.append("  • " + statement(row) + " (" + label + ")")
    if "fewer_topics" in packet["limitations"]:
        lines.append(f"\nCovered {packet['topic_count']} of {packet['requested_count']} requested themes.")
    lines.append("\nLimitations")
    lines.extend("  • " + LIMITS[code] for code in packet["limitations"])
    return lines


def _answer_lines(answer):
    status = answer.get("status")
    findings = answer.get("answer_style") == "source-findings"
    label = _label(_ANSWER_STATUSES, status, "не сформирован")
    if findings and status in {"answered", "partial"}:
        label = "частичная подборка цитат" if status == "partial" else "подборка цитат"
        if _mapping(answer.get("synthesis")).get("status") == "partial":
            label = "частичный ответ по отобранным цитатам"
    lines = ["Ответ: " + label]
    lines.extend(safe_text(note) for note in verification_notes(answer))
    for warning in _rows(answer.get("warnings")):
        if warning.get("code") == "incomplete_pubmed_search":
            lines.append("Внимание! Неполный поиск PubMed. Учтены только статьи из успешного запроса.")
        elif warning.get("code") == "linked_correction":
            lines.append("Внимание! К статье PMID " + safe_text(warning.get("pmid"))
                         + " опубликовано исправление. Проверьте его перед использованием выводов.")
    if status in {"answered", "partial"}:
        lines.append("Научная корректность и полнота ответа независимо не проверены.")
        if answer.get("quote_identity_verified") is True:
            lines.append("Программа подтвердила точное совпадение цитат с источниками.")
        elif answer.get("quote_identity_verified") is False:
            lines.append("Точное совпадение цитат не подтверждено.")
        if answer.get("semantic_support_verified") is False:
            lines.append("Семантическая поддержка утверждений не подтверждена.")
        if answer.get("answer_completeness_established") is False:
            lines.append("Полнота ответа не установлена.")
        packet = _mapping(answer.get("synthesis"))
        if packet:
            lines.extend(_synthesis_lines(packet))
            lines.append("\nSource quotations")
        claims = _rows(answer.get("claims"))
        for index, claim in enumerate(claims, 1):
            title = claim.get("source_title") if findings else claim.get("text")
            lines.extend(["", str(index) + ". " + safe_text(title or "Находка из источника")])
            for caution in _rows(claim.get("scope_cautions")):
                message = caution.get("message") or caution.get("code")
                if message:
                    lines.append("Ограничение применимости: " + safe_text(message))
            for citation in _rows(claim.get("citations")):
                lines.extend(_source_lines(citation))
                if "quote" in citation:
                    ref = safe_text(citation.get("quote_id")) if packet else ""
                    lines.append("  " + (f"[{ref}] " if ref else "Цитата: ") + safe_text(citation["quote"]))
        if not claims:
            lines.append("Утверждения отсутствуют.")
    elif status == "insufficient_evidence":
        lines.append("Доступные фрагменты не позволили сформировать ответ на этот вопрос.")
        reason = answer.get("reason")
        if isinstance(reason, str) and reason in _ABSTENTION_REASONS:
            lines.append(_ABSTENTION_REASONS[reason])
    if (isinstance(answer.get("limitations"), list) and answer["limitations"]
            and _mapping(answer.get("synthesis")).get("status") != "partial"):
        lines.append("Ограничения: " + "; ".join(safe_text(item) for item in answer["limitations"]))
    return lines


def _selection_lines(selection):
    if not selection:
        return []
    def labels(key):
        values = selection.get(key)
        return ", ".join(safe_text(v) for v in values) if isinstance(values, list) else ""
    lines = ["Источники для разбора по порядку отбора — " + (labels("selected_pmids") or "нет") + "."]
    if "context_pmids" in selection:
        lines.append("Фрагменты взяты из PMID — " + (labels("context_pmids") or "нет") + ".")
    if labels("omitted_pmids"):
        lines.append("За пределами контекста — " + labels("omitted_pmids") + ".")
        reasons = {"input_limit": "лимит токенов запроса", "schema_limit": "лимит схемы цитат",
                   "article_limit": "лимит статей для выбора цитат", "no_excerpt": "нет подходящего цельного фрагмента"}
        for row in _rows(selection.get("candidates")):
            if row.get("omission_reason"):
                lines.append("  PMID " + safe_text(row.get("pmid")) + " · "
                             + _label(reasons, row["omission_reason"], "пропущено"))
    if selection.get("topic_origin") == "suggested":
        words = [safe_text(row.get("topic")) + " (" + safe_text(row.get("article_count")) + ")"
                 for row in _rows(selection.get("keywords"))]
        lines.append("Ключевые слова предложены системой, полнота неизвестна. В скобках число статей.")
        lines.append("  " + ", ".join(words))
    elif selection.get("topic_origin") == "unavailable":
        lines.append("Темы не определены, полнота неизвестна.")
    elif labels("covered_topics"):
        lines.append("В выбранных статьях упоминаются " + labels("covered_topics") + ".")
    if selection.get("coverage_status") == "insufficient":
        lines.append("Охват тем недостаточен. Нет совпадений по темам — "
                     + (labels("unmatched_topics") or "нет подходящих статей") + ".")
    return lines


def _article_lines(articles, search, selection):
    lines = ["Статьи (порядок Dense)"]
    sources = {safe_text(row.get("pmid")): row for row in _rows(search.get("sources"))}
    decisions = {safe_text(row.get("pmid")): row for row in _rows(selection.get("candidates"))}
    if not articles:
        return lines + ["Статьи отсутствуют."]
    for index, article in enumerate(articles, 1):
        rank = article.get("rank", index)
        lines.append(safe_text(rank) + ". " + safe_text(article.get("title") or "Без названия"))
        details = []
        if article.get("pmid"):
            details.append("PMID " + safe_text(article["pmid"]))
        pmid = safe_text(article.get("pmid"))
        row, choice = sources.get(pmid, {}), decisions.get(pmid, {})
        if choice.get("dense_rank"):
            details.append("BGE #" + safe_text(choice["dense_rank"]))
        if choice.get("selection_rank"):
            details.append("отбор #" + safe_text(choice["selection_rank"]))
        elif choice.get("reason") == "score_gap":
            details.append("вне диапазона сходства")
        elif choice.get("reason") == "source_limit":
            details.append("достигнут лимит источников")
        if isinstance(row.get("study_designs"), list):
            details.extend(safe_text(label) for label in row["study_designs"])
        for key in ("publication_date", "publication_status"):
            if row.get(key):
                details.append(safe_text(row[key]))
        if details:
            lines.append("  " + " · ".join(details))
        if article.get("url"):
            lines.append("  " + safe_text(article["url"]))
    return lines


def _source_status_lines(search):
    coverage = _mapping(search.get("coverage"))
    lines = []
    if "duplicate_hits" in coverage:
        lines.append("Совпадений между выдачами — " + safe_text(coverage["duplicate_hits"])
                     + ". Исключено из ответа — " + safe_text(coverage.get("excluded_sources", "—")) + ".")
    for source in _rows(search.get("sources")):
        flags = source.get("flags")
        if not isinstance(flags, list) or not flags:
            continue
        labels = ", ".join(_label(STATUS_LABELS, flag, "—") for flag in flags)
        outcome = "исключено из ответа" if source.get("eligible_for_answer") is False else "учесть при проверке"
        lines.append(f"  {labels} · {outcome} · " + safe_text(source.get("url")))
        for link in _rows(source.get("related")):
            lines.append("    " + _label(STATUS_LABELS, link.get("status"), "—") + " · " + safe_text(link.get("url")))
    return lines


_FIELD_NAMES = {"population": "участники", "comparison": "сравнение", "measured_outcome": "показатель",
                "direction": "направление", "time_frame": "срок", "uncertainty": "неопределённость"}
_ROLES = {"result": "результат", "study_context": "условия исследования",
          "qualification": "оговорка", "other": "другое"}


def _study_lines(studies, *, evidence=None):
    lines = ["", "Фрагменты аннотаций. Метки расставлены автоматически и могут быть неточными."]
    titles = {row.get("pmid"): row.get("title") for row in evidence or []}
    for study in studies:
        title = titles.get(study.get("pmid"))
        lines.extend(["", "PMID " + safe_text(study.get("pmid")) + (" · " + safe_text(title) if title else "")])
        if not study.get("has_result"):
            lines.append("  В выбранных фрагментах результат не распознан.")
        missing = [_FIELD_NAMES[k] for k in study.get("missing_fields", []) if k in _FIELD_NAMES]
        if missing:
            lines.append("  Не распознано в этих фрагментах — " + ", ".join(missing) + ".")
        if evidence is None:
            continue
        lines.extend(["  " + safe_text(study.get("url")), "  Версия " + safe_text(study.get("text_version_id"))])
        for row in _rows(study.get("passages")):
            labels = [_label(_ROLES, row.get("role"), "фрагмент")]
            labels.extend(_FIELD_NAMES[k] for k in row.get("fields", []) if k in _FIELD_NAMES)
            if row.get("exclusion"):
                labels.append("упомянуты исключения")
            if row.get("null_language"):
                labels.append("возможен нулевой или статистически незначимый результат")
            lines.append("  " + safe_text(row.get("quote_id")) + " · " + safe_text(row.get("section") or "Аннотация")
                         + " #" + safe_text(row.get("section_index")) + " [" + safe_text(row.get("char_start"))
                         + ", " + safe_text(row.get("char_end")) + ")")
            lines.extend(["  " + " · ".join(labels), "  " + safe_text(row.get("quote"))])
    return lines


def render_result(job):
    """Render execution, answer/citations and articles; never private artifacts."""
    job = _mapping(job)
    result, request = _mapping(job.get("result")), _mapping(job.get("request"))
    lines = ["Задание: " + safe_text(job.get("request_id") or "неизвестно"),
             "Выполнение: " + _label(_JOB_STATUSES, job.get("status"), "неизвестно")]
    question = result.get("question", request.get("question"))
    if question:
        lines.append("Вопрос: " + safe_text(question))
    error = _mapping(job.get("error"))
    if error:
        lines.append("Ошибка [" + safe_text(error.get("code") or "search_failed")
                     + "] на этапе " + safe_text(error.get("stage") or job.get("stage") or "неизвестно")
                     + ": " + safe_text(error.get("message") or "Не удалось выполнить запрос."))
    if not result:
        lines.append("Результат пока недоступен.")
        return "\n".join(lines)
    seconds = result.get("request_seconds")
    if type(seconds) in {int, float} and math.isfinite(seconds) and seconds >= 0:
        lines.append("Время обработки: " + format(seconds, ".2f") + " с")
    search = _mapping(result.get("search"))
    counts = []
    for key, label in (("fetched_article_count", "загружено "), ("total_pubmed_matches", "совпадений ")):
        count = search.get(key)
        if type(count) is int and count >= 0:
            counts.append(label + str(count))
    if counts:
        lines.append("PubMed: " + ", ".join(counts))
    plan = _mapping(search.get("search_plan"))
    budget = _mapping(plan.get("budget"))
    if type(budget.get("work_seconds")) in {int, float} and type(budget.get("candidate_limit")) is int:
        lines.append(f"Общий бюджет работы — {budget['work_seconds']:g} с, "
                     f"до {budget['candidate_limit']} статей.")
    for index, query in enumerate(_rows(plan.get("queries")), 1):
        term = safe_text(query.get("term") or "")
        purpose = safe_text(query.get("purpose") or "").replace("_", " ")
        limit = query.get("candidate_limit")
        if term and type(limit) is int:
            lines.append(f"  {index}. {purpose} (до {limit}) — {term}")
        if query.get("status") == "failed":
            lines.append("     Ошибка поиска PubMed.")
        elif query.get("status") == "not_attempted":
            lines.append("     Запрос не выполнен.")
        elif query.get("status") == "complete":
            details = ["получено " + safe_text(query.get("returned_count")) + " из " + safe_text(query.get("total_count"))]
            if query.get("limit_reached"):
                details.append("достигнут лимит")
            if query.get("truncated"):
                details.append("часть совпадений за пределами выборки")
            lines.append("     " + " · ".join(details))
    coverage = _mapping(search.get("coverage"))
    warnings = _rows(_mapping(result.get("answer")).get("warnings"))
    if coverage.get("status") == "partial" and not any(w.get("code") == "incomplete_pubmed_search" for w in warnings):
        lines.append("Внимание! Неполный поиск PubMed. Учтены только статьи из успешного запроса.")
    elif coverage.get("status") == "failed":
        lines.append("Поиск и загрузка из PubMed не завершены.")
    selection = _mapping(result.get("selection"))
    lines.extend([*_selection_lines(selection), "", *_answer_lines(_mapping(result.get("answer"))), "",
                  *_source_status_lines(search),
                  *_article_lines(_rows(result.get("articles")), search, selection)])
    evidence = _rows(result.get("evidence"))
    studies = _rows(_mapping(result.get("study_evidence")).get("studies"))
    if studies:
        lines.extend(_study_lines(studies))
    lines.append("\nОтобранных фрагментов: " + str(len(evidence)) + ". Показать: /evidence")
    return "\n".join(lines)


def render_evidence(job):
    """Render every public evidence passage with a simple source reference."""
    result = _mapping(_mapping(job).get("result"))
    evidence = _rows(result.get("evidence"))
    lines = ["Отобранные фрагменты источников",
             "Это результат поиска; релевантность и поддержка ответа независимо не проверены."]
    if not evidence:
        return "\n".join(lines + ["Фрагменты отсутствуют."])
    studies = _rows(_mapping(result.get("study_evidence")).get("studies"))
    if studies:
        return "\n".join(lines + _study_lines(studies, evidence=evidence))
    for index, source in enumerate(evidence, 1):
        lines.extend(["", str(index) + ". " + safe_text(source.get("title") or "Без названия")])
        lines.extend(_source_lines(source))
        if source.get("section"):
            lines.append("  Раздел: " + safe_text(source["section"]))
        if "text" in source:
            lines.append("  Текст: " + safe_text(source["text"]))
    return "\n".join(lines)
