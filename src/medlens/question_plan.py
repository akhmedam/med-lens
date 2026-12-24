"""Local, extractive question planning. No retrieval, model imports or clinical inference."""

import re

from .pubmed_query import MAX_QUESTION_CHARS, _validate_text


# Capture exact spans in the unmodified question, including whitespace and Unicode.
def _span(question, start, end):
    while start < end and (question[start].isspace() or question[start] in ",;:"):
        start += 1
    while end > start and (question[end - 1].isspace() or question[end - 1] in ",;:"):
        end -= 1
    if start < end:
        return {"text": question[start:end], "char_start": start, "char_end": end}
    return None


_REASONS = {
    "missing_subject": "Name the intervention or topic you want to research.",
    "missing_comparison": "Name both sides of the comparison.",
    "multiple_questions": "Please submit one research question at a time.",
    "unclear_count": "Give a single positive whole number of items, or omit the count.",
    "personal_decision": "Ask about published evidence for a population instead of a personal diagnosis or prescription.",
    "outside_scope": "Ask an English biomedical research question.",
}
_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"|“[^“”]*”')
_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
_NUMBERS = {word: i for i, word in enumerate(_WORDS.split())}
_NUMBER = r"(?:[0-9]+|" + "|".join(_NUMBERS) + r")"
_RANGE = rf"{_NUMBER}(?:\s*(?:to|[-–—])\s*{_NUMBER})?"
_PEOPLE = (r"(?:(?:older|younger|young|elderly|pregnant|postmenopausal|healthy|adult|pediatric)\s+){0,4}"
           r"(?:adults?|adolescents?|children|child|infants?|teenagers?|teens?|patients?|people|persons?|"
           r"participants?|individuals?|women|men|seniors?|youth|newborns?|volunteers?|mice|rats|humans?|"
           r"macrophages?|(?:[A-Za-z0-9α-ω+‐‑-]+\s+){0,3}(?:carriers|cells))\b")
_AGE = re.compile(
    rf"\b(?:ages?|aged|under|over|above|below|younger than|older than|at least)\s+{_RANGE}"
    rf"(?:\s+(?:years?|months?|weeks?)(?:\s+old)?)?(?:\s+(?:and|or)\s+(?:older|younger|above|below)|\+)?"
    rf"|\b{_RANGE}[- ](?:years?|months?|weeks?)[- ](?:olds?|or (?:older|younger)|of age)\b|\b[0-9]+\+(?!\w)", re.I)
_TIME = re.compile(
    rf"(?<![\w-])(?:(?:after|at|within|before|during|over|under|for|in|(?:in the )?(?:past|last)|up to)\s+)?"
    rf"(?:{_NUMBER},\s*){{0,8}}(?:{_NUMBER}\s+(?:and|or)\s+)?{_RANGE}"
    r"(?:\s+|[-‐‑–—])(?:minutes?|hours?|days?|weeks?|months?|years?)\b", re.I)
_CUES = (
    ("age", _AGE),
    ("time_window", _TIME),
    ("negation", re.compile(r"\b(?:not|never|no|without|excluding|except|avoid)\b|\b\w+n['’]t\b", re.I)),
    ("date", re.compile(r"\b(?:since|before|after|from|through|until|in)\s+(?:19|20)[0-9]{2}"
                        r"(?:\s*(?:to|through|[-–])\s*(?:19|20)[0-9]{2})?\b", re.I)),
    ("study_design", re.compile(r"\b(?:randomi[sz]ed (?:controlled )?trials?|RCTs?|systematic reviews?|"
                                r"meta[- ]analys(?:is|es)|cohort studies|observational studies)\b(?:\s+only)?", re.I)),
    ("dose", re.compile(r"(?<!\w)[0-9]+(?:\.[0-9]+)?\s*(?:mg|mcg|μg|µg|g|mL|IU)(?:/(?:day|kg))?\b", re.I)),
    ("exclusion", re.compile(r"\b(?:without|excluding|except for|but not)\s+[^,;?.]+?"
                             r"(?=\s+(?:among|in|after|at|over)\b|[,;?.]|$)", re.I)),
)


def _is_age(match, text):
    """Prefer explicit ages to durations, including an infant's age in months."""
    if re.match(r"\s+(?:minutes?|hours?|days?|mg|mcg|g|mL|IU)\b", text[match.end():], re.I):
        return False
    phrase = match.group().casefold()
    if re.fullmatch(r"(?:over|under|at least)\s+.+\s+(?:weeks?|months?|years?)", phrase):
        # "over two years" is follow-up. "children under five years" is age.
        return phrase.startswith("under ") and bool(re.search(
            r"\b(?:adults?|children|patients?|people|infants?)\s+$", text[:match.start()], re.I))
    return True


def _constraints(question, text):
    constraints = []
    ages = set()
    for kind, pattern in _CUES:
        for match in pattern.finditer(text):
            start, end = match.span()
            if kind == "age":
                if not _is_age(match, text):
                    continue
                ages.update(range(start, end))
            if kind == "time_window" and not ages.isdisjoint(range(start, end)):
                continue
            constraints.append({"kind": kind, **_span(question, start, end)})
    return sorted(constraints, key=lambda x: (x["char_start"], x["char_end"]))


# Only a presentation cue can introduce a count. Never consume a dose, age,
# percentage, trial identifier or a number appearing inside the actual topic.
_OPENER = re.compile(
    r"\s*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:(?:what|which)\s+(?:are\s+|is\s+)?|"
    r"(?:give|show|tell)\s+(?:me\s+)?|"
    r"(?P<list>list|name|suggest|identify|provide)\s+)?(?:some of\s+)?"
    r"(?:(?:a\s+)?(?P<ranked>ranked\s+)?list\s+of\s+)?(?:the\s+)?"
    r"(?:(?:some|a)\s+(?=top\b))?", re.I)
_LIST = re.compile(
    rf"(?:(?P<rank>top|best|ranked)\b(?:\s+|[-‐‑–])?|(?P<limit>up to|at most)\s+)?"
    rf"(?P<count>-?{_NUMBER})?(?P<range>\s*(?:-|–|to|or|and|\.)\s*{_NUMBER})?"
    rf"(?P<quality>\s+(?:best|most effective|most important|highest ranked|leading))?"
    r"(?=\s|$)", re.I)
_OVERVIEW = re.compile(
    r"(?:(?:give|provide|show)(?:\s+me)?\s+)?(?:an?\s+)?(?:broad\s+)?(?:overview|review|summary)\s+(?:of|on)\s+"
    r"|(?:what\s+is\s+known\s+about|summari[sz]e|tell me about|explain|what evidence is there for|"
    r"are there (?:any )?studies on)\s+", re.I)
_ASK = re.compile(r"(?:(?:how|why|when|where)\s+)?(?:does|do|did|can|will|could|would|should|is|are|was|were)\s+"
                  r"(?:it true that\s+)?", re.I)
_EFFICACY = re.compile(r"how (?:effective|safe) (?:is|are)\s+", re.I)
_ACTION = re.compile(
    r"(?<!\s)\s+(?:(?:can|may|might|could|that|to|for|does|do|did|is|are)\s+){0,4}"
    r"(?:(?:not|never|significantly)\s+){0,2}(?:help\s+(?=reduce|improve|prevent))?"
    r"(?P<verb>reduc(?:es?|ing)|improv(?:es?|ing)|increas(?:es?|ing)|decreas(?:es?|ing)|"
    r"prevent(?:s|ing)?|affect(?:s|ing)?|lower(?:s|ing)?|regulate(?:s|d)?|promote(?:s)?|"
    r"reliev(?:es?|ing)|alleviat(?:es?|ing)|treat(?:s|ing)?|manag(?:es?|ing)|impacts?|influences?|"
    r"contribute to|associated with|correlated with|"
    r"correlate with|linked to|(?:most )?effective (?:for|against)|work best for|help(?:s)?(?: with)?)\s+", re.I)
_VERSUS = re.compile(r"(?<!\s)\s+(?:compar(?:e|ed)\s+(?:with|to)|versus|vs\.?|rather than|better than|worse than|"
                     r"as effective as|(?:more|less) effective than)\s+", re.I)
_POPULATION = re.compile(rf"\b(?:in|among)\s+(?P<group>{_PEOPLE}|(?:those|adults)\s+(?:with|aged)\b)", re.I)
_PREFIX = re.compile(r"\s*(?:in|among|for)\s+(?P<group>[^,;?]+),\s*", re.I)
_EFFECT = re.compile(r"(?:what (?:is|are) )?(?:the )?(?:effects?|impact|influence) of\s+", re.I)


def _presentation(text, start, end):
    """Return intent, content start, requested maximum and an optional problem."""
    overview = _OVERVIEW.match(text, start, end)
    rank = re.compile(r"(?:rank|order)\s+(?:the\s+)?", re.I).match(text, start, end)
    preamble = overview or rank
    if preamble:
        start = preamble.end()
    opener = _OPENER.match(text, start, end)
    cursor = opener.end()
    marker = _LIST.match(text, cursor, end)
    if marker and marker.end() > cursor:
        ranked = bool(rank or marker["rank"] or marker["quality"] or opener["ranked"])
        raw = marker["count"]
        remainder = text[marker.end():end].lstrip()
        if not ranked and re.match(r"(?:mg|mcg|g|ml|iu|weeks?|years?|months?|days?)\b", remainder, re.I):
            return None, start, None, None
        if ranked or marker["limit"] or (raw and opener.end() > start):
            intent = "ranked_list" if ranked else "overview"
            if (marker["range"] or (raw and (raw.startswith("-") or len(raw) > 9))
                    or re.match(r"(?:and|or)\s+(?:the\s+)?top\b|(?:hundred|thousand)\b", remainder, re.I)
                    or (not raw and re.match(r"[-0-9]", remainder))):
                return intent, marker.end(), None, "unclear_count"
            count = _NUMBERS[raw.lower()] if raw and raw.isalpha() else int(raw) if raw else None
            if count == 0:
                return intent, marker.end(), None, "unclear_count"
            list_of = re.compile(r"\s+list\s+of\s+", re.I).match(text, marker.end(), end)
            return intent, list_of.end() if list_of else marker.end(), count, None
    if preamble:
        return "ranked_list" if rank else "overview", start, None, None
    if opener["ranked"]:
        return "ranked_list", cursor, None, None
    if opener["list"]:
        return "overview", cursor, None, None
    return None, start, None, None


def _trim_qualifiers(text, start, end, constraints):
    """Keep timing and study restrictions out of individual field values."""
    for cue in reversed(constraints):
        left, right = cue["char_start"], cue["char_end"]
        if (left > start and right <= end and not text[right:end].strip(" ,;")
                and cue["kind"] in {"time_window", "date", "study_design", "exclusion"}):
            end = left
            tail = re.search(r"(?:[,;]|(?<!\s)\s+(?:in|from|using|only|based on))\s*$", text[:end], re.I)
            if tail and tail.start() >= start:
                end = tail.start()
            end = len(text[:end].rstrip(" ,;"))
    return end


def _fields(question, text, constraints):
    start = len(text) - len(text.lstrip())
    end = len(text.rstrip(" ?.!\u00a0"))
    population = comparison = outcome = None
    prefix = _PREFIX.match(text, start, end)
    if prefix:
        population = _span(question, *prefix.span("group"))
        start = prefix.end()
    if start >= end:
        return "overview", None, population, None, None, None, "missing_subject"
    intent, start, count, reason = _presentation(text, start, end)

    end = _trim_qualifiers(text, start, end, constraints)

    group = _POPULATION.search(text, start, end)
    if group and not population:
        # A leading group can also precede a verb without a comma.
        following = [_ACTION.search(text, group.end(), end), _VERSUS.search(text, group.end(), end)]
        stop = min((m.start() for m in following if m), default=end)
        left = group.start("group")
        population = _span(question, left, _trim_qualifiers(text, left, stop, constraints))
        if stop < end:
            text = text[:group.start()] + " " * (stop - group.start()) + text[stop:]
        else:
            end = len(text[:group.start()].rstrip(" ,;"))

    broad = re.match(r"(?:which|what)\s+", text[start:end], re.I)
    efficacy = _EFFICACY.match(text, start, end)
    ask = efficacy or _ASK.match(text, start, end)
    effect = _EFFECT.match(text, start, end)
    compare = re.match(r"compare\s+", text[start:end], re.I)
    if effect:
        start = effect.end()
    elif ask:
        start = ask.end()
    elif compare:
        start += compare.end()
    elif not intent and start < end:
        start = _OPENER.match(text, start, end).end()
    action = _ACTION.search(text, start, end)
    versus = _VERSUS.search(text, start, end)
    if compare and not versus:
        versus = re.compile(r"(?<!\s)\s+(?:and|with|to)\s+", re.I).search(text, start, end)
    if effect and not action:
        action = re.compile(r"(?<!\s)\s+on\s+", re.I).search(text, start, end)
    if (versus or efficacy) and not action:
        action = re.compile(r"(?<!\s)\s+(?:for|against|on|in terms of)\s+", re.I).search(
            text, versus.end() if versus else start, end)
    if broad and action and action.group().lower().strip().endswith(("most effective for", "work best for")):
        intent = "ranked_list"
    if not intent:
        intent = "focused" if ask or versus or effect or compare or (action and not broad) else "overview"
    topic_end = end
    for role, marker in sorted(((role, m) for role, m in (("comparison", versus), ("outcome", action)) if m),
                               key=lambda pair: pair[1].start(), reverse=True):
        field = _span(question, marker.end(), _trim_qualifiers(text, marker.end(), topic_end, constraints))
        if role == "comparison":
            comparison = field
        elif field and re.fullmatch(_PEOPLE + r"(?:\s+with\s+.+)?", field["text"], re.I) and not population:
            population = field
        else:
            outcome = field
        topic_end = marker.start()
    topic = _span(question, start, _trim_qualifiers(text, start, topic_end, constraints))
    if (compare and not comparison) or re.search(r"\b(?:versus|vs\.?|compared (?:to|with))\s*$", text[:end], re.I):
        reason = "missing_comparison"
    return intent, topic, population, comparison, outcome, count, reason


def _scope_problem(text):
    if re.search(r"\?\s*[^?\s]|\b(?:and|or)\s+(?:how|why|what|which|does|did|can|is)\s+", text, re.I):
        return "ambiguous", "multiple_questions"
    if re.search(r"\b(?:diagnose me|my diagnosis|what dose should I|should I (?:take|stop|start|switch)|"
                 r"what should I take|what can I do for|prescribe (?:me|a)|do I have)\b", text, re.I):
        return "unsupported", "personal_decision"
    if (not re.search("[a-zA-Z]", text) and "█" not in text) or re.match(
            r"\s*(?:what(?:'s| is) the weather|write (?:me )?a (?:poem|song)|tell me a joke)\b", text, re.I):
        return "unsupported", "outside_scope"
    if re.search(r"\b(?:does|do|did|is|are|can|will|should|would)\s+(?:it|they)\b(?!\s+true that\b)|"
                 r"\b(?:does|do|did|is|are|can|will|should|would)\s+(?:this|that|these|those)\b"
                 r"(?:\s+(?:treatments?|interventions?|drugs?|medications?|methods?|approaches?))?"
                 r"(?=\s+(?:work|help|affect|improve|reduce|increase|treat|cause|effective|safe|better|be)\b|[?!.]|\s*$)"
                 r"|\b(?:compare|versus|vs\.?|take|using)\s+(?:it|this|that|them)\b", text, re.I):
        return "ambiguous", "missing_subject"
    return None, None


def plan_question(question):
    """Build a JSON-safe, locally grounded plan, retaining unknowns as null."""
    _validate_text(question, maximum=MAX_QUESTION_CHARS, label="Research question")
    text = _QUOTED.sub(lambda match: "█" * len(match.group()), question)
    status, reason = _scope_problem(text)
    constraints = _constraints(question, text)
    intent, topic, population, comparison, outcome, count, issue = _fields(question, text, constraints)
    if not status and (issue or not topic or re.fullmatch(
            r"(?:it|this|that|they|them|which|what|why|how|works best|best|better|things|options|"
            r"(?:how )?(?:effective|safe) (?:is|are) (?:it|they|this|that))", topic["text"], re.I)):
        status, reason = "ambiguous", issue or "missing_subject"
    return {"schema_version": 1, "question": question, "intent": intent,
            "status": status or "ready", "reason": reason, "message": _REASONS.get(reason),
            "topic": None if reason == "missing_subject" else topic,
            "population": population, "comparison": comparison, "outcome": outcome,
            "constraints": constraints, "requested_count": count,
            "count_policy": "upper_bound" if count is not None else None}


class QuestionScopeError(ValueError):
    """Return a static clarification without echoing any private question text."""

    def __init__(self, plan):
        self.status = plan["status"]
        self.reason = plan["reason"]
        super().__init__(plan["message"])


def require_plan(question):
    """Enforce scope, provenance and list semantics before starting any work."""
    plan = plan_question(question)
    if plan["status"] != "ready":
        raise QuestionScopeError(plan)
    if (plan["question"] != question or not plan["topic"]
            or plan["intent"] not in {"focused", "overview", "ranked_list"}):
        raise ValueError("Invalid research question plan.")
    count = plan["requested_count"]
    if ((count is None and plan["count_policy"] is not None)
            or (count is not None and (type(count) is not int or count < 1 or plan["count_policy"] != "upper_bound"))):
        raise ValueError("Invalid item limit.")
    fields = [plan[key] for key in ("topic", "population", "comparison", "outcome")]
    for span in fields + plan["constraints"]:
        if span is not None:
            left, right = span["char_start"], span["char_end"]
            if not (0 <= left < right <= len(question) and question[left:right] == span["text"]):
                raise ValueError("Research plan does not match the question.")
    return plan
