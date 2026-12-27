"""Conservative English cues for locating information, never effect estimates.

Return references to whole sentences. A matching word alone loses negation,
comparators, units and qualifications. No field propagates to another sentence.
"""

import re

from ..mvp import STUDY_FIELDS as FIELDS
from .source_scope import procedural_only_sentence

_POPULATION = re.compile(
    r"\b(?:adults?|participants?|patients?|subjects?|volunteers?|individuals?|women|men|children|"
    r"adolescents?|infants?|students?|people|persons?|mice|rats?|animals?|specimens?|samples?|"
    r"aged \d+|females?|males?|boys|girls)\b", re.I)
_COMPARISON = re.compile(
    r"\b(?:versus|vs|compar(?:ed|ison|ing) (?:with|to|between)|relative to|"
    r"control (?:group|arm)|placebo|usual care|(?:higher|lower|greater|less|more|worse|better) than|"
    r"between (?:the )?(?:two )?(?:groups|arms)|(?:randomi[sz]ed|assigned) to [^.;]{1,90} or )\b", re.I)
_OUTCOME = re.compile(
    r"\b(?:outcomes?|end[ -]?points?|scores?|symptoms?|severity|rates?|risk|incidence|prevalence|"
    r"mortality|survival|relapse|response|remission|quality of life|levels?|concentrations?|"
    r"adverse events?|sensitivity|specificity|odds ratio|hazard ratio|mean difference|"
    r"(?:measured|assessed|evaluated) (?:by|using|with)|(?:was|were) (?:measured|assessed))\b", re.I)
_NULL = re.compile(
    r"\b(?:no (?:\w+[ -]){0,4}(?:differences?|effects?|benefits?|changes?|associations?|"
    r"improvements?|reductions?|increases?|correlations?|relationships?)|"
    r"(?:not|failed to) (?:reach|achieve) (?:statistical )?significance|"
    r"(?:not|never) (?:\w+ ){0,3}(?:significant|differ|improve|reduce|increase|decrease|"
    r"change|associated|correlated|superior|effective|different|detect|affect)|"
    r"failed to (?:show|improve|reduce|detect)|unchanged|unaffected|similar between|"
    r"non[ -]?significant)\b", re.I)
_DIRECTION = re.compile(
    r"\b(?:increased|decreased|improved|reduced|declined|worsened|deteriorated|fell|rose|"
    r"lower|higher|greater|smaller|less frequent|better|worse|more likely|less likely|"
    r"positively|negatively|inversely|(?:positive|negative) (?:correlation|association)|"
    r"significantly (?:different|associated))\b", re.I)
_TIME = re.compile(
    r"\b(?:(?:day|week|month|year)\s+\d+|(?:past|last|most recent) (?:day|week|month|year)|"
    r"(?:\d+(?:\.\d+)?|one|two|three|four|six|eight|twelve)"
    r"[ -]?(?:hours?|days?|weeks?|months?|years?|wks?|yrs?)\b(?![ -](?:old|of age))"
    r"(?!\s*(?:to|[-–])\s*\d+))\b", re.I)
_AGE = re.compile(r"\b(?:age[d]?|ages|younger than|older than|age of|age was)\s*[:=<>≤≥]*\s*"
                  r"\d*(?:\.\d+)?\s*(?:to|[-–±])?\s*$", re.I)
_UNCERTAIN = re.compile(
    r"\b(?:confidence intervals?|credible intervals?|prediction intervals?|ci|cri|"
    r"p(?:[ -]?value)?\s*[<=>≤≥]\s*[\d.]|(?:not |non[ -]?)?(?:statistically )?significant|"
    r"statistical significance|uncertain\w*|imprecis\w*|inconclusive|heterogeneity|limitations?|"
    r"(?:low|moderate|very low)[ -]certainty|risk of bias|may|might|could)\b", re.I)
_EXCLUDED = re.compile(r"\b(?:exclude[ds]?|excluding|exclusions?|ineligible|not eligible)\b", re.I)
_SCREENING = re.compile(r"\b(?:studies|trials|records|articles) (?:were )?(?:identified|screened|included)\b", re.I)
_PRIMARY = re.compile(r"\b(?:primary|main) (?:outcome|end[ -]?point|analysis|result|measure)s?\b", re.I)
_OBSERVED = re.compile(r"\b(?:we (?:found|observed)|results? (?:showed|indicated)|"
                       r"was associated|correlated|reported|odds ratio|hazard ratio)\b", re.I)


def sentence_details(text, section_role):
    """Classify a candidate excerpt without deciding if it answers the question."""
    null = bool(_NULL.search(text))
    direction = null or bool(_DIRECTION.search(text))
    time = any(not _AGE.search(text[:m.start()]) for m in _TIME.finditer(text))
    exclusion = bool(_EXCLUDED.search(text))
    procedure = procedural_only_sentence(text)
    screening = _SCREENING.search(text) and not direction
    result = (section_role != "methods" and not procedure and not screening and
              (section_role == "results" or direction or _OBSERVED.search(text)))
    if result:
        role = "result"
    elif section_role == "methods" or procedure or exclusion or screening:
        role = "study_context"
    elif section_role == "conclusions" or _UNCERTAIN.search(text):
        role = "qualification"
    else:
        role = "other"
    hits = {
        "population": _POPULATION.search(text) and not exclusion,
        "comparison": _COMPARISON.search(text),
        "measured_outcome": _OUTCOME.search(text),
        "direction": direction and result,
        "time_frame": time,
        "uncertainty": _UNCERTAIN.search(text),
    }
    fields = [key for key in FIELDS if hits[key]]
    if role == "other" and fields:
        role = "study_context"
    return {"role": role, "fields": fields, "exclusion": exclusion,
            "null_language": result and null, "primary_language": bool(_PRIMARY.search(text))}
