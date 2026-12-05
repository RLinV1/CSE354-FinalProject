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
    "key skills": "skills",
    "required skills": "skills",
    "preferred skills": "skills",
    "key qualifications": "other",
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
HEADING_ONLY = frozenset(HEADINGS) | {
    "skill",
    "technical skill",
    "highlight",
    "certification",
    "qualification",
    "interest",
    "accomplishment",
    "responsibility",
    "requirement",
    "competencies",
}
LABELLED_HEADING = re.compile(
    r"(^|(?<=[.!?])[ \t]+)("
    + "|".join(sorted(map(re.escape, HEADINGS), key=len, reverse=True))
    + r")[ \t]*:[ \t]*(?=\S)",
    re.IGNORECASE | re.MULTILINE,
)
GLUED_HEADING = re.compile(
    r"(?<![A-Za-z])(Professional Summary|Summary|Highlights|Skills|Experience|Education"
    r"|Accomplishments|Certifications|Interests|Qualifications|Requirements|Responsibilities)"
    r"(?=[A-Z])"
)
SKILL_ONLY_MAX_WORDS = 12
TITLE_MAX_WORDS = 6
COMPANY_VOICE = re.compile(r"^(we|our|join|at|about)\b", re.IGNORECASE)
READER_VOICE = re.compile(r"\b(you|your|we|our|us|join|about us)\b", re.IGNORECASE)
STRONG_CUE = re.compile(
    r"\b(must|required|minimum|years?|yrs?|degree|certif\w*|licen[sc]\w*|proficien\w*|"
    r"experience\s+(?:with|in)|knowledge\s+of|familiar(?:ity)?\s+with|"
    r"(?:need|needs|seeking|looking\s+for)\s+(?:someone|a|an|candidates?|people))\b",
    re.IGNORECASE,
)
DATE_PART = r"(?:\d{1,2}/)?\d{4}(?!\d)"
DATE_RANGE = re.compile(
    rf"(?<![\d/]){DATE_PART}\s*(?:to|-|–|—)\s*"
    rf"(?:{DATE_PART}|present|current|now|till\s+date|ongoing)",
    re.IGNORECASE,
)
LONG_LINE_WORDS = 40
LONG_UNIT_WORDS = 60
LOWER_UPPER_GLUE = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")
RUN_TOGETHER = re.compile(r"([a-z0-9)])\.([A-Z])")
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
    r"duties as (required|assigned)|covid|eligible for (a )?bonus|position type|"
    r"type of hire|equity and benefits",
    re.IGNORECASE,
)
HEADING_MAX_WORDS = 8
HEADING_KEYWORD = re.compile(
    r"\b(experience|skills?|qualifications?|requirements?|responsibilit\w*|abilit\w*|education|"
    r"knowledge|duties|hire|overview|benefits|competenc\w*|standards)",
    re.IGNORECASE,
)
HEADING_START = re.compile(r"^(why|what|about|who)\b", re.IGNORECASE)
INLINE_LABEL = re.compile(
    r"(?<=\S)[ \t]+((?:what you(?:['’]ll| will)(?: do| bring| need)|what we(?:['’]re| are) "
    r"looking for|requirements for you|"
    + "|".join(sorted(map(re.escape, HEADINGS), key=len, reverse=True))
    + r")[ \t]*:)[ \t]*",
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


def _split_job_history(line: str) -> str:
    if len(line.split()) <= LONG_LINE_WORDS:
        return line
    return DATE_RANGE.sub(lambda m: ("\n" if m.start() else "") + m.group(0), line)


def _clean(text: str) -> str:
    text = text.replace("\r", "")
    text = RUN_TOGETHER.sub(r"\1. \2", text)
    text = LABELLED_HEADING.sub(r"\1\n\2\n", text)
    text = GLUED_HEADING.sub(r"\n\1\n", text)
    return "\n".join(_split_job_history(line) for line in text.split("\n"))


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
                and not _heading(lines[-1])
            ):
                lines[-1] = f"{lines[-1]} {line}"
            else:
                lines.append(line)
    return lines


def _heading(line: str) -> str | None:
    return HEADINGS.get(line.rstrip(":").strip().lower())


def _sentences(line: str) -> list[str]:
    return [s.text.strip() for s in _sentencizer()(line).sents if any(c.isalnum() for c in s.text)]


def _unglue(sentence: str) -> list[str]:
    if len(sentence.split()) <= LONG_UNIT_WORDS:
        return [sentence]
    return [p.strip() for p in LOWER_UPPER_GLUE.split(sentence) if p.strip()]


def _heading_only(sentence: str) -> bool:
    return sentence.rstrip(":").strip().lower() in HEADING_ONLY


def _split_inline_labels(line: str) -> list[str]:
    if len(line.split()) <= LONG_LINE_WORDS:
        return [line]
    return INLINE_LABEL.sub(r"\n\1\n", line).split("\n")


def _unlabelled_heading(sentence: str) -> bool:
    words = sentence.split()
    if not words or len(words) > HEADING_MAX_WORDS or sentence.rstrip().endswith("."):
        return False
    if DEGREE_ABBR.search(sentence) or DEGREE_WORD.search(sentence):
        return False
    for word in words:
        core = word.strip(",:;()&-")
        if len(core) >= 4 and not core[0].isupper():
            return False
    return bool(HEADING_KEYWORD.search(sentence) or HEADING_START.match(sentence))


def segment_resume(text: str) -> list[Unit]:
    units: list[Unit] = []
    section = "other"
    for line in _lines(_clean(text)):
        heading = _heading(line)
        if heading:
            section = heading
            continue
        for sent in _sentences(line):
            for piece in _unglue(sent):
                if not _heading_only(piece):
                    units.append(Unit(piece, len(units), section))
    return units


def segment_job(text: str, skills: dict[str, str]) -> list[Unit]:
    lines = [
        piece for line in _lines(_clean(text)) for piece in _split_inline_labels(line) if piece
    ]
    segments = [
        (line_no, piece)
        for line_no, line in enumerate(lines)
        if not _heading(line) and not line.rstrip().endswith(":")
        for sent in _sentences(line)
        for piece in _unglue(sent)
    ]
    nlp = _sentencizer()
    matcher = _skill_matchers(nlp, skills)
    requirements = []
    for i, (line_no, sent) in enumerate(segments):
        if BOILERPLATE.search(sent):
            continue
        if _unlabelled_heading(sent) and not _skill_spans(nlp.make_doc(sent), matcher):
            continue
        degree = bool(DEGREE_ABBR.search(sent) or DEGREE_WORD.search(sent))
        if READER_VOICE.search(sent) and not (degree or STRONG_CUE.search(sent)):
            continue
        cue = bool(REQUIREMENT_CUE.search(sent) or degree)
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
