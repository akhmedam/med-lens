"""Conservative English checks over the actual cited sentences, never entailment."""

import re
import unicodedata

from ..question_plan import _AGE, _NUMBERS
from .source_scope import _intervals
from .study_fields import _NULL

# Only transparent spelling, morphology and short paraphrases. No query IDs,
# source IDs, title evidence or nearest-neighbour similarity enter a decision.
_ALIASES = {
    "mortality": "death", "deaths": "death", "died": "death", "fatalities": "death",
    "haemoglobin": "hemoglobin", "haemorrhage": "bleeding", "hemorrhage": "bleeding",
    "anaemia": "anemia", "developing": "incident", "developed": "incident",
    "incidence": "incident", "onset": "incident", "accumulated": "accumulation",
    "accumulating": "accumulation", "accumulate": "accumulation",
    "females": "women", "female": "women", "males": "men", "male": "men",
    "woman": "women", "man": "men", "obese": "obesity", "walking": "walk",
    "paediatric": "child", "pediatric": "child", "children": "child",
    "depressive": "depression", "intravenously": "intravenous", "iv": "intravenous",
    "bleed": "bleeding", "haemorrhaging": "bleeding", "haemorrhagic": "bleeding",
    "orally": "oral", "exercising": "exercise", "scores": "score",
}
_STOP = set("a an the of for to from due in on among with by or and at as per group groups arm arms "
            "is are was were be been being has have had against between than relative compared versus vs "
            "after before within during receiving received taking given assigned treatment treated intervention "
            "patients patient participants participant individuals people subjects those who their this that "
            "risk rates rate level levels measured change changes compared comparison outcome outcomes "
            "help helps helpful effective efficacy effectiveness".split())
_AGE_WORDS = re.compile(r"\b(?:aged?|ages|older than|younger than)\s*(?:≥|<=?|>=?|≤)?\s*"
                        r"\d+(?:\s*(?:to|[-–])\s*\d+)?(?:\s*years?)?(?:\s*(?:(?:and|or)\s+)?(?:older|younger)|\+)?", re.I)
_REVERSE_TIME = re.compile(r"\b(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\s+(\d+)\b", re.I)
_CONTRAST = re.compile(r"\b(?:vs|versus|compared (?:to|with)|relative to|against|than|reference (?:arm|group))\b", re.I)
_GROUPS = re.compile(r"\b(?:randomi[sz]ed|assigned|received|took|allocation|either|control group|placebo)\b", re.I)
_DOWN = re.compile(r"\b(?:decreas\w*|reduc\w*|declin\w*|lower\w*|fell|fall|dropped|depleted|drop)\b", re.I)
_UP = re.compile(r"\b(?:increas\w*|higher|rose|rise|raised|grew|greater|elevated)\b", re.I)
_NULL_WORDS = re.compile(r"\b(?:no (?:clear |significant )?(?:effect|difference|change|benefit|association)|"
                         r"(?:not|no) (?:significantly )?(?:higher|lower|greater|better|worse)|"
                         r"did not differ|did not change|unchanged|non[- ]?significant|null)\b", re.I)
_CONFLICT = re.compile(r"\b(?:mixed|conflict\w*|inconsistent|differed|varied|disagree\w*|different results|"
                       r"different outcomes|in contrast|whereas|but|however)\b", re.I)
_CAUSAL = re.compile(r"\b(?:caused?|causes|prevented|cured|led to|resulted in|proves?|"
                     r"will (?:improve|reduce|increase|prevent))\b", re.I)
_OBSERVATIONAL = re.compile(r"\b(?:cross[- ]sectional|observational (?:study|analysis)|cohort study)\b", re.I)
_ASSOCIATION = re.compile(r"\b(?:associat\w*|correlat\w*|linked|link|relationship|related)\b", re.I)


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("α", "alpha").replace("β", "beta")
    text = re.sub(r"[‐‑–—]", "-", text)
    text = re.sub(r"\bpost[- ]partum\b", "postpartum", text)
    text = re.sub(r"\b(?:alternate[- ]days?|alternative days|every (?:other|second) day)\b", "alternating", text)
    text = re.sub(r"\b(?:every day|once (?:a|per) day)\b", "daily", text)
    text = re.sub(r"\b(?:agent|drug|compound) ([a-z])\b", r"agent\1", text)
    return re.sub(r"\b(?:first|second|third) (?:study|trial|paper|cohort)\b", "study", text)


def _terms(text):
    tokens = re.findall(r"[^\W_]+", _normalize(text))
    return {_ALIASES.get(t, t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "is", "us")) else t)
            for t in tokens if t not in _STOP}


def _split_ages(text):
    """Keep age thresholds distinct from follow-up and retain inclusive bounds."""
    ages = set()

    def collect(m):
        raw = m[0]
        if (re.match(r"(?:over|under|at least)\b", raw) and re.search(r"\b(?:weeks?|months?|years?)\b", raw)
                and not re.search(r"\bold\b", raw)
                and not re.search(r"(?:adults?|participants?|children|patients?|women|men)\s+$", text[:m.start()])):
            return raw
        unit = re.search(r"\b(month|week)s?\b", raw)
        numbers = tuple(_NUMBERS.get(t, t) for t in re.findall(r"\d+|\w+", raw) if t.isdigit() or t in _NUMBERS)
        bound = ""
        if re.search(r"≥|>=|at least|\+|(?:or|and) (?:older|above)", raw):
            bound = ">="
        elif re.search(r"≤|<=|(?:or|and) (?:younger|below)", raw):
            bound = "<="
        elif re.search(r">|older than|over|above", raw):
            bound = ">"
        elif re.search(r"<|younger than|under|below", raw):
            bound = "<"
        ages.add((bound, tuple(map(str, numbers)), unit[1] if unit else "year"))
        return " "

    text = _normalize(text)
    text = re.sub(r"\baged?\s*(>=|≥)\s*(\d+)(?: years?)?", r"aged \2 or older", text)
    text = re.sub(r"\baged?\s*(<=|≤)\s*(\d+)(?: years?)?", r"aged \2 or younger", text)
    text = re.sub(r"\b(?:adults?|participants?|patients?)\s+([≥≤]|[<>]=?)\s*(\d+)",
                  lambda m: m[0].split()[0] + " aged " + m[1] + m[2], text)
    return ages, _AGE_WORDS.sub(collect, _AGE.sub(collect, text))


def _ages(text):
    return _split_ages(text)[0]


def _times(text):
    text = _REVERSE_TIME.sub(r"\2 \1", _split_ages(text)[1])
    return {(bool(re.search(r"\bbefore\s*$", text[:m.start()])), period) for m, period in _intervals(text)}


def _without_intervals(text):
    text = _REVERSE_TIME.sub("", _split_ages(text)[1])
    for m, _ in reversed(_intervals(text)):
        text = text[:m.start()] + " " + text[m.end():]
    return text


def _content(text):
    return _terms(_without_intervals(text))


def _population_present(required, source):
    cohort = re.sub(r"[^.;]*(?:were excluded|excluded from|were ineligible)[^.;]*", "", source, flags=re.I)
    return _content(required) <= _content(cohort)


def _comparison_present(target, setup, result):
    required = _content(target)
    if not required:
        return False
    # A reported contrast takes precedence over a list of study arms. In
    # particular, two separate placebo comparisons do not give a head-to-head one.
    text = result if _CONTRAST.search(result) else setup
    arms = re.split(r"\b(?:or|and|versus|vs|against|compared (?:to|with)|relative to|than)\b|[,;]", text, flags=re.I)
    if text == setup and (len(arms) > 2 and not _CONTRAST.search(setup)):
        return False
    return bool((_CONTRAST.search(text) or _GROUPS.search(text))
                and any(required <= _content(arm) for arm in arms))


def question_gaps(plan, setup, quote):
    """The result itself must name the endpoint. Setup can identify the arms."""
    def field(name):
        return (plan.get(name) or {}).get("text", "")

    source = setup + ". " + quote
    population, outcome = field("population"), field("outcome")
    if not population and " in " in outcome:
        outcome, population = outcome.rsplit(" in ", 1)
    gaps = []
    if population and not _population_present(population, source):
        gaps.append("population")
    if not _ages(plan["question"]) <= _ages(source):
        gaps.append("age")
    if not _times(plan["question"]) <= _times(quote):
        gaps.append("timing")
    if field("comparison") and not _comparison_present(field("comparison"), setup, quote):
        gaps.append("comparison")
    if plan["intent"] == "focused":
        options = re.split(r",\s*|\s+(?:and|or)\s+", field("topic"), flags=re.I)
        topics = [_content(s) for s in options if s.strip()]
        if topics and not any(t and t <= _content(source) for t in topics):
            gaps.append("intervention")
    target = _content(_DOWN.sub("", _UP.sub("", outcome)))
    if not target <= _content(quote):
        gaps.append("endpoint")
    return gaps


_PROSE = set("study trial paper cohort report reported reports showed show shows found observed result finding "
             "finding suggested indicated evidence data analysis compared similar point "
             "across different while other one another also statistically significant significantly difference "
             "not no effect did do does there any both either neither remained unaltered increase decrease "
             "may might could estimated estimate had seen provided outcome signal respectively".split())


def _directions(text):
    if _NULL.search(text) or _NULL_WORDS.search(text):
        return {"null"}
    return {name for name, cue in (("lower", _DOWN), ("higher", _UP)) if cue.search(text)}


def _numbers(text):
    text = _without_intervals(text)
    text = re.sub(r"\b(?:" + "|".join(_NUMBERS) + r")\b(?=[ -](?:points?|fold|percent)\b)",
                  lambda m: str(_NUMBERS[m[0]]), text)
    return set(re.findall(r"(?<!\w)[+-]?\d+(?:[.·]\d+)?%?", text))


def _anchors(text):
    text = _normalize(text)
    for cue in (_NULL, _NULL_WORDS, _CONFLICT, _ASSOCIATION, _DOWN, _UP):
        text = cue.sub(" ", text)
    return {s for s in _content(text) - _PROSE if not s.isdigit() and s not in _NUMBERS}


def _reference(text):
    """Keep the reference arm on its own side of an explicit result contrast."""
    parts = _CONTRAST.split(_split_ages(text)[1], maxsplit=1)
    if len(parts) == 1:
        return set()
    arm = re.split(r"[,.;]|\b(?:at|after|during|before|while|whereas)\b", parts[1], maxsplit=1)[0]
    return _anchors(arm)


def _overstated(text, results):
    definite = re.compile(r"\b(?:significant(?:ly)?|conclusive(?:ly)?|definitive(?:ly)?|proven)\b", re.I)
    tentative = re.compile(r"\b(?:may|might|could|possibly|suggest\w*|uncertain|inconclusive)\b", re.I)
    if _NULL.search(text) or _NULL_WORDS.search(text):
        return (bool(re.search(r"\bno (?:effect|benefit|difference)\b", text, re.I))
                and any(re.search(r"\bsignificant(?:ly)?\b", result, re.I) for result in results))
    return ((definite.search(text) and any(not definite.search(r) for r in results))
            or (not tentative.search(text) and any(tentative.search(r) for r in results)))


def _bound_observations(text, results, material):
    """Do not let a summary swap the findings of two different studies."""
    for clause in re.split(r"(?<=[.!?;])\s+|\b(?:whereas|while|but|however)\b", text, flags=re.I):
        direction = _directions(clause)
        if not direction and not _numbers(clause):
            continue
        if not any(direction <= _directions(result) and _anchors(clause) <= _anchors(source)
                   and _ages(clause) <= _ages(source) and _times(clause) <= _times(result)
                   and _reference(clause) <= _reference(result) and _numbers(clause) <= _numbers(result)
                   for result, source in zip(results, material)):
            return False
    return True


def prose_gaps(row, sources, *, summary=False):
    """Compare claims only with their own cited results and selected study setup."""
    text = row["text"]
    topic = row.get("topic", "")
    claim = topic + ". " + text
    results = [s["quote"] for s in sources]
    material = [((s.get("setup") or "") + ". " + s["quote"]) for s in sources]
    gaps = []

    def supported(extract, witnesses):
        required = extract(claim)
        observed = [extract(t) for t in witnesses]
        return required <= set().union(*observed) if summary else all(required <= v for v in observed)

    if not supported(_ages, material):
        gaps.append("age")
    if not supported(_times, results):
        gaps.append("timing")
    if not supported(_numbers, results):
        gaps.append("quantity")
    if not supported(_reference, results):
        gaps.append("comparison")
    # Keep multi-source summaries possible. A finding cannot borrow an
    # intervention from one paper and an endpoint from a second paper.
    if not supported(_anchors, material):
        gaps.append("unsupported_terms")
    if len(results) > 1 and not _bound_observations(text, results, material):
        gaps.append("unbound_observation")
    if _overstated(text, results):
        gaps.append("uncertainty")
    directions = set().union(*map(_directions, results))
    if any(s["null_language"] for s in sources):
        directions.add("null")
    reported = _directions(text)
    signal = row.get("signal")
    if (len(directions) > 1 and not _CONFLICT.search(text)
            and not (summary and reported == directions)):
        gaps.append("conflict")
    if "null" in directions and not _CONFLICT.search(text) and "null" not in reported:
        gaps.append("null_result")
    if not summary and "null" in directions and signal not in ("null", "mixed"):
        gaps.append("null_result")
    if (not reported <= directions or (signal in ("higher", "lower", "null") and signal not in directions)
            or (signal == "mixed" and len(directions) < 2)):
        gaps.append("direction")
    observational = any(_OBSERVATIONAL.search(s.get("setup") or "")
                        or any(d.casefold() == "observational study" for d in s.get("design", []))
                        for s in sources)
    association = observational or any(_ASSOCIATION.search(r) for r in results)
    if ((association and row.get("kind") == "intervention") or
            ((association or row.get("kind") == "association") and
             (_CAUSAL.search(text) or (not _ASSOCIATION.search(text)
                                      and re.search(r"\b(?:reduced|increased|decreased|improved|lowered)\b", text, re.I))))):
        gaps.append("causality")
    return list(dict.fromkeys(gaps))
