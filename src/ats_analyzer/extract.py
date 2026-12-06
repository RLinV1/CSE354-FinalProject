import re
from dataclasses import dataclass
from functools import lru_cache

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Span
from spacy.util import filter_spans


@dataclass(frozen=True)
class Unit:
    text: str
    index: int
    section: str = "other"


@dataclass(frozen=True)
class Entity:
    text: str
    norm: str
    type: str
    unit: int
    value: int | None = None


@dataclass(frozen=True)
class Overlap:
    found: set[str]
    missing: set[str]
    score: float | None


HEADINGS = {
    "summary": "summary",
    "professional summary": "summary",
    "profile": "summary",
    "objective": "summary",
    "career objective": "summary",
    "about me": "summary",
    "skills": "skills",
    "technical skills": "skills",
    "highlights": "skills",
    "core competencies": "skills",
    "core qualifications": "skills",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment history": "experience",
    "work history": "experience",
    "education": "education",
    "education and training": "education",
    "certifications": "education",
    "accomplishments": "other",
    "interests": "other",
    "additional information": "other",
    "qualifications": "other",
    "basic qualifications": "other",
    "preferred qualifications": "other",
    "minimum qualifications": "other",
    "requirements": "other",
    "job requirements": "other",
    "responsibilities": "other",
    "job description": "other",
    "about us": "other",
}
GLUED_HEADING = re.compile(
    r"(?<![A-Za-z])(Professional Summary|Summary|Highlights|Skills|Experience|Education"
    r"|Accomplishments|Certifications|Interests|Qualifications|Requirements|Responsibilities)"
    r"(?=[A-Z])"
)
SKILL_ONLY_MAX_WORDS = 12
TITLE_MAX_WORDS = 6
COMPANY_VOICE = re.compile(r"^(we|our|join|at|about)\b", re.IGNORECASE)
RUN_TOGETHER = re.compile(r"((?<![A-Z])[a-z]|[0-9)])\.([A-Z])")
GLUED_WORD = re.compile(r"(\b[a-z]{3,}(?=[A-Z][a-z])|:(?=[A-Z]))")
BULLET_START = re.compile(r"^\s*[-*•●▪◦·‣–]\s*")
INLINE_BULLET = re.compile(r"\s+[•●▪◦‣]\s+")
REQUIREMENT_CUE = re.compile(
    r"\b(must|required|requirements?|experience|experienced|proficien\w*|knowledge|"
    r"ability|able to|familiar\w*|degree|years?|skills?|expertise|certif\w*|licen[sc]\w*|preferred|"
    r"understanding|background in|hands-on|track record|strong)\b",
    re.IGNORECASE,
)
BOILERPLATE = re.compile(
    r"equal opportunity|regardless of|qualified applicants|national origin|"
    r"sexual orientation|disability status|e-?verify|401\(?k\)?|apply (now|here|online)|"
    r"https?://|www\.|salary|compensation|benefits package|"
    r"equal employment|\beeo\b|reasonable accommodation|without regard to|affirmative action|"
    r"\$\s?\d|pay (range|rate)|base pay|per hour|hourly rate|"
    r"(year-end|discretionary|signing|sign-on) bonus|bonus (opportunit|potential|eligib)|"
    r"(medical|dental|vision|disability|life|pet) insurance|(dental|vision) plans|vacation|"
    r"health (coverage|benefits)|\bpto\b|"
    r"paid (time off|vacation|holidays?|leave|sick)|sick (leave|days)|"
    r"tuition (reimbursement|assistance)|retirement (plan|savings)|benefits (and|&) perks|"
    r"^we are (a|an)\b|leading provider|industry[- ]leading|join (our|us)\b|"
    r"interested candidates|how to apply|(send|submit) (your|a) (resume|cv)",
    re.IGNORECASE,
)
DEGREE_ABBR = re.compile(
    r"\b(B\.?S\.?c?|B\.?A\.?|M\.?S\.?c?|M\.?A\.?|MBA|Ph\.?D\.?|B\.?Tech|M\.?Tech|B\.?E\.?)(?=\W|$)"
)
DEGREE_WORD = re.compile(
    r"\b(bachelor|master|associate|doctorate|doctoral)(?:'?s)?(?=\s+(?:degree|of|in)\b|'s)",
    re.IGNORECASE,
)
DEGREE_FIELD = re.compile(
    r"^(?:'s)?\s*(?:degree\s+)?(?:in|of)\s+((?:(?!and\b|or\b|with\b|from\b|plus\b)[A-Za-z&]+\s?){1,4})",
    re.IGNORECASE,
)
DEGREE_LEVEL = {
    "bs": "bachelor",
    "bsc": "bachelor",
    "ba": "bachelor",
    "be": "bachelor",
    "btech": "bachelor",
    "bachelor": "bachelor",
    "ms": "master",
    "msc": "master",
    "ma": "master",
    "mtech": "master",
    "master": "master",
    "mba": "mba",
    "phd": "phd",
    "doctorate": "phd",
    "doctoral": "phd",
    "associate": "associate",
}
YEARS = re.compile(
    r"\b(\d{1,2})\s*\+?\s*(?:(?:-|to)\s*\d{1,2}\s*\+?\s*)?(?:years?|yrs?)\b", re.IGNORECASE
)
CERT = re.compile(
    r"\b((?:[A-Z][\w+-]*\s){0,4}(?:Certified|Certification|Certificate)(?:\s[A-Z][\w+-]*){0,4})"
    r"|\b(PMP|CPA|CISSP|CCNA|CCNP|CompTIA\s\w+\+?|CFA|CISA|CISM|PHR|SHRM-CP)\b"
)


@lru_cache(maxsize=1)
def _sentencizer():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


@lru_cache(maxsize=1)
def load_nlp():
    return spacy.load(
        "en_core_web_sm", exclude=["parser", "lemmatizer", "tagger", "attribute_ruler"]
    )


def _clean(text: str) -> str:
    text = text.replace("\r", "")
    text = RUN_TOGETHER.sub(r"\1. \2", text)
    return GLUED_HEADING.sub(r"\n\1\n", text)


def _lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.split("\n"):
        for piece in INLINE_BULLET.split(raw):
            is_bullet = bool(BULLET_START.match(piece))
            line = BULLET_START.sub("", piece).strip()
            if not line:
                continue
            if (
                lines
                and not is_bullet
                and line[0].islower()
                and not lines[-1].rstrip().endswith((".", ":", ";"))
            ):
                lines[-1] = f"{lines[-1]} {line}"
            else:
                lines.append(line)
    return lines


def _heading(line: str) -> str | None:
    return HEADINGS.get(line.rstrip(":").strip().lower())


def _sentences(line: str) -> list[str]:
    return [s.text.strip() for s in _sentencizer()(line).sents if any(c.isalnum() for c in s.text)]


def segment_resume(text: str) -> list[Unit]:
    units: list[Unit] = []
    section = "other"
    for line in _lines(_clean(text)):
        heading = _heading(line)
        if heading:
            section = heading
            continue
        for sent in _sentences(line):
            units.append(Unit(sent, len(units), section))
    return units


def segment_job(text: str, skills: dict[str, str]) -> list[Unit]:
    segments = [
        (line_no, sent)
        for line_no, line in enumerate(_lines(GLUED_WORD.sub(r"\1\n", _clean(text))))
        if not _heading(line)
        for sent in _sentences(line)
        if not sent.endswith(":") or len(sent.split()) > SKILL_ONLY_MAX_WORDS
    ]
    nlp = _sentencizer()
    matcher = _skill_matchers(nlp, skills)
    requirements = []
    for i, (line_no, sent) in enumerate(segments):
        if BOILERPLATE.search(sent):
            continue
        cue = bool(
            REQUIREMENT_CUE.search(sent) or DEGREE_ABBR.search(sent) or DEGREE_WORD.search(sent)
        )
        if line_no == 0 and not cue and "," not in sent and len(sent.split()) <= TITLE_MAX_WORDS:
            continue
        skill_only = (
            not COMPANY_VOICE.match(sent)
            and len(sent.split()) <= SKILL_ONLY_MAX_WORDS
            and bool(_skill_spans(nlp.make_doc(sent), matcher))
        )
        if cue or skill_only:
            requirements.append(Unit(sent, i, "requirement"))
    return requirements


_MATCHERS: dict[tuple[int, int], tuple] = {}


def _short_upper(surface: str) -> bool:
    return len(surface) <= 3 and surface.isalpha()


def _skill_matchers(nlp, skills: dict[str, str]):
    key = (id(nlp), id(skills))
    if key not in _MATCHERS:
        lower = PhraseMatcher(nlp.vocab, attr="LOWER")
        exact = PhraseMatcher(nlp.vocab, attr="ORTH")
        for surface, norm in skills.items():
            if _short_upper(surface):
                exact.add(norm, [nlp.make_doc(surface.upper())])
            else:
                lower.add(norm, [nlp.make_doc(surface)])
        _MATCHERS[key] = (lower, exact, skills)
    return _MATCHERS[key]


def _skill_spans(doc, matchers):
    lower, exact, _ = matchers
    spans = [Span(doc, s, e, label=m) for matcher in (lower, exact) for m, s, e in matcher(doc)]
    return filter_spans(spans)


def _degrees(text: str) -> list[tuple[str, str]]:
    found = []
    for match in [*DEGREE_ABBR.finditer(text), *DEGREE_WORD.finditer(text)]:
        level = DEGREE_LEVEL[re.sub(r"[^a-z]", "", match.group(1).lower())]
        field = DEGREE_FIELD.match(text[match.end() :])
        norm = f"{level} {field.group(1).strip().lower()}" if field else level
        found.append((match.group(0), norm))
    return found


def extract_entities(units: list[Unit], skills: dict[str, str], nlp) -> list[Entity]:
    matchers = _skill_matchers(nlp, skills)
    entities: list[Entity] = []
    for pos, doc in enumerate(nlp.pipe(u.text for u in units)):
        for span in _skill_spans(doc, matchers):
            entities.append(Entity(span.text, span.label_, "skill", pos))
        for surface, norm in _degrees(doc.text):
            entities.append(Entity(surface, norm, "degree", pos))
        for match in CERT.finditer(doc.text):
            surface = match.group(0).strip()
            entities.append(Entity(surface, surface.lower(), "certification", pos))
        for match in YEARS.finditer(doc.text):
            entities.append(
                Entity(
                    match.group(0), "experience_years", "experience_years", pos, int(match.group(1))
                )
            )
        for ent in doc.ents:
            if ent.label_ == "ORG":
                entities.append(Entity(ent.text, ent.text.lower(), "organization", pos))
    return entities


def skill_set(entities: list[Entity]) -> set[str]:
    return {e.norm for e in entities if e.type == "skill"}


def keyword_overlap(job_skills: set[str], resume_skills: set[str]) -> Overlap:
    found = job_skills & resume_skills
    missing = job_skills - resume_skills
    score = len(found) / len(job_skills) if job_skills else None
    return Overlap(found, missing, score)
