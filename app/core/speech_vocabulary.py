"""Suggest bounded, reviewable speech recognition hints locally.

Suggestions only; never modify transcripts. Send only approved terms.
"""
from __future__ import annotations

import re
from collections import Counter

MAX_TERMS = 24
MAX_TERM_CHARS = 48
MAX_TERM_BYTES = 400
MAX_SOURCE_CHARS = 260_000

# Domain-independent patterns, not a list of product names or answers.
ACRONYM_CONTEXT = re.compile(r"\(([A-Z][A-Z0-9]{1,7})\)")
TOKEN = re.compile(r"(?<![\w])(?:[A-Za-z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*[+#]{0,2})(?![\w])")
LABELLED = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:skills|technical skills|tools|technologies|tech stack|"
    r"terminology|glossary|keywords|software|methods|domain terms|speech terms)"
    r"\s*:\s*(.+)$", re.I
)
# Common linguistic noise; these are English filters, not domain vocabulary.
STOP = set("""
a an the and or of to for in on at by as from with without using use uses used
i me my you your we our they their it its this that these those who what why
when where which how is am are was were be been being have has had do does
did can could would should will may might must more most fewer less many
some any all each every no not yes true false then than also such just
first second third next last new other about after before over under out
into through work worked working implemented build built experience
responsible familiar knowledge skills strong excellent preferred required
excellent candidate role team project system platform company business
summary education years year month months name location contact details
please explain tell describe give show example practical general question
""".split())
SAFE = re.compile(r"[A-Za-z][A-Za-z0-9 +#.-]*[A-Za-z0-9+#]|[A-Za-z]")
PROJECT = re.compile(
    r"^\s*(?:project(?:\s+name)?|product(?:\s+name)?|system\s+name)\s*:\s*([^\n\r;|]+)",
    re.I | re.M,
)
GENERIC = {"api", "ai", "ml", "project", "platform", "system", "name",
           "summary", "skills", "experience", "role", "education", "resume",
           "jd", "http", "https", "www", "user", "password", "token", "key"}
CONTACT = re.compile(
    r"@|https?://|\b(?:email|phone|mobile|password|secret|api[_ -]?key|"
    r"candidate name|full name|address|linkedin|passport|credential)"
    r"\s*[:=]|^\s*name\s*[:=]|\b(?:sk|ghp|hf|xox[baprs])[-_][A-Za-z0-9_-]{12,}|"
    r"(?:\+?\d[ .()-]*){9,}", re.I
)


def clean_term(value):
    if not isinstance(value, str):
        return None
    term = " ".join(value.strip().split())
    if not term or len(term) > MAX_TERM_CHARS or not SAFE.fullmatch(term):
        return None
    if len(term.split()) > 6 or term.casefold() in GENERIC:
        return None
    if re.search(r"\d{5,}", term) or re.search(r"[A-Za-z0-9]{28,}", term):
        return None
    if re.search(r"\b(?:password|secret|api key|token)\b", term, re.I):
        return None
    return term


def validate_terms(values):
    """Strict validation of the exact terms approved by the user."""
    if isinstance(values, str):
        raise ValueError("Supply separate vocabulary terms, not one string.")
    out, seen, size = [], set(), 0
    for value in values:
        if isinstance(value, str) and not value.strip():
            continue
        term = clean_term(value)
        if term is None:
            raise ValueError("Use short technical terms, one per line; remove contact details, credentials or unsupported characters.")
        if term.casefold() in seen:
            continue
        next_size = size + len(term.encode("utf-8")) + 1
        if len(out) >= MAX_TERMS or next_size > MAX_TERM_BYTES:
            raise ValueError(f"Use at most {MAX_TERMS} terms and {MAX_TERM_BYTES} combined bytes.")
        seen.add(term.casefold())
        out.append(term)
        size = next_size
    return tuple(out)


def suggest_terms(profile=None, knowledge_index=None):
    """Rank locally observed terms once at setup; never alter a transcript.

    Capitalization, acronyms, labelled lists and repeated phrases are
    useful clues, not proof of technical relevance. The user reviews every
    candidate before it can be sent to the speech provider.
    """
    portions = []
    if profile is not None:
        for attr, weight in (("discussion_topic", 4), ("project_details", 4),
                             ("job_description", 3), ("resume", 2)):
            portions.append((getattr(profile, attr, "") or "", weight, attr))
    if knowledge_index is not None:
        # Deduplicate identical overlapping chunks where possible.
        seen_chunks = set()
        for chunk in knowledge_index.chunks:
            if chunk.text not in seen_chunks:
                seen_chunks.add(chunk.text)
                portions.append((chunk.text, 3, "knowledge"))
    scores, display = Counter(), {}
    remaining = MAX_SOURCE_CHARS

    def add(term, score):
        term = clean_term(term)
        if term and term.casefold() not in STOP:
            key = term.casefold()
            scores[key] += score
            display.setdefault(key, term)

    for text, weight, source in portions:
        if remaining <= 0:
            break
        text = text[:remaining]
        remaining -= len(text)
        observed = {}
        counts = Counter()
        phrase_counts = Counter()
        phrase_display = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or CONTACT.search(line):
                continue
            # Ignore all-uppercase CV headings/name lines. Acronyms in
            # labelled lists and normal prose are still considered.
            if (" " in line and line.isupper() and
                    not re.search(r"[:,;()|]", line)):
                continue
            project = PROJECT.fullmatch(line)
            if project:
                phrase = project.group(1).strip()
                add(phrase, weight * 10)
                if phrase.split() and len(phrase.split()[0]) >= 4:
                    add(phrase.split()[0], weight * 6)
            labelled = LABELLED.fullmatch(line)
            if labelled:
                for part in re.split(r"[,;|•]", labelled.group(1)):
                    add(part.strip(" ."), weight * 8)
            if source == "discussion_topic":
                add(line, weight * 6)
            for match in ACRONYM_CONTEXT.finditer(line):
                acronym = match.group(1)
                add(acronym, weight * 8)
                # Evidence-based long form: only if initials match.
                prefix = re.findall(r"[A-Za-z][A-Za-z-]*", line[:match.start()])
                for size in range(2, min(len(prefix), 6) + 1):
                    words = prefix[-size:]
                    if "".join(w[0].upper() for w in words) == acronym:
                        add(" ".join(words), weight * 7)
                        break
            matches = list(TOKEN.finditer(line))
            run = []
            previous = 0
            for index, match in enumerate(matches):
                token = match.group()
                key = token.casefold()
                # Break phrase candidates across punctuation, not spaces.
                gap = line[previous:match.start()]
                previous = match.end()
                if (gap.strip() or key in STOP or key in GENERIC or
                        len(token) < 2 or not clean_term(token)):
                    run = []
                if key in STOP or key in GENERIC or len(token) < 2 or not clean_term(token):
                    continue
                run.append(token)
                run = run[-3:]
                for n in (2, 3):
                    if len(run) >= n:
                        phrase = " ".join(run[-n:])
                        phrase_counts[phrase.casefold()] += 1
                        phrase_display.setdefault(phrase.casefold(), phrase)
                # Recognize acronyms, mixed case/digits, hyphen compounds,
                # symbols like C++, and capitalized names in context.
                # Avoid suggesting arbitrary capitalized sentence starters.
                mixed = bool(re.search(r"[a-z][A-Z]|[A-Za-z]\d", token))
                acronym = bool(re.fullmatch(r"[A-Z][A-Z0-9]{1,7}", token))
                compound = "-" in token and len(token) >= 6
                symbols = token.endswith(("+", "#"))
                mid_title = (token.istitle() and index > 0 and
                             not re.search(r"[.!?]\s*$", gap))
                quality = (6 if mixed or acronym or symbols else
                           5 if compound else 3 if mid_title else 0)
                if quality:
                    counts[key] += 1
                    # Lowercase ordinary hyphenated compounds for review;
                    # preserve acronym/mixed-case spelling.
                    shown = token.lower() if compound and token[1:].islower() else token
                    if key not in observed or quality > observed[key][1]:
                        observed[key] = (shown, quality)
        for key, (term, quality) in observed.items():
            add(term, weight * quality * min(counts[key], 3))
        # Repeated lowercase domain phrases can be useful but are weaker
        # evidence. Keep this source of suggestions small and low priority.
        for key, count in phrase_counts.most_common(12):
            if count >= 2:
                add(phrase_display[key], weight * min(count, 3))

    selected = []
    for key in sorted(scores, key=lambda k: (-scores[k], k)):
        try:
            selected = list(validate_terms([*selected, display[key]]))
        except ValueError:
            continue
    return tuple(selected)
