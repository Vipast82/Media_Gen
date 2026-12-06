"""review_playthrough, part B: from a word-timed transcript of the player's commentary to a list of issues.

The player narrates while playing ("bug: the door is clipping through the floor", "I expected it to open when I walk
up", "it should be a bigger prompt"). This module:
  * splits the words into utterances (pauses and sentence ends);
  * groups utterances into issues: a marker phrase ("bug", "expected", "should" ...) starts one, utterances within
    about 4 s that stay on the same point join it, a long gap or a new marker starts the next;
  * classifies each issue (bug, expectation, suggestion, note), sets the severity from spoken words ("game breaking",
    "minor", "nitpick") or guesses it and says so, and takes expected / observed / suggestion only from what was
    said (empty when not said, never invented);
  * handles spoken corrections ("scratch that" retracts the previous issue, which stays in the JSON as retracted),
    filler ("um", "uh", "you know": stripped from `said`, kept in `raw`), repeats (the same bug narrated twice is
    one issue with `repeats`), retries ("let me try that again" links the next attempt to the first);
  * with only a mixed audio track (game voices in the transcript), counts only speech near a marker and marks the
    rest unattributed;
  * merges timestamped notes ("mm:ss text" lines) as extra issues;
  * flags low-confidence stretches ("check the audio at mm:ss").
With a text model (llm, the S._llm_json signature: llm(system, user_text, max_tokens, temperature) -> dict) the
grouping and fields come from the model as strict JSON, checked against the transcript (a field whose words aren't in
what was said is dropped); any failure falls back to the rules. find_issues returns (issues, mode_note).

Pure Python: no server import. Issue keys follow the shared spec (issues.json schema_version 1); the evidence key is
added later by pt_evidence."""
from __future__ import annotations

import difflib
import json
import re
from typing import Callable, Iterable, Optional

DEFAULT_MARKERS = ["issue", "bug", "wrong", "broken", "expected", "i expected", "should", "shouldn't", "recommend",
                   "suggestion", "note", "glitch", "crash"]
# markers that usually go on with the point just made ("bug: the door won't open. I expected it to open") rather
# than start a new one, when they come within the grouping gap and the open issue doesn't have that part yet
CONTINUE_MARKERS = {"expected": "expected", "i expected": "expected", "should": "suggestion",
                    "shouldn't": "suggestion", "recommend": "suggestion", "suggestion": "suggestion"}
RETRACT = ["scratch that", "never mind", "nevermind", "disregard that", "disregard", "ignore that", "forget that"]
RETRY = ["let me try that again", "let me try again", "try that again", "let me do that again", "one more try",
         "let me retry", "try it again"]
FILLER = ["you know", "um", "uh", "uhm", "umm", "erm", "er", "hmm", "mm"]
# spoken severity: the player said how bad it is
SEVERITY_SPOKEN = [
    ("blocker", ["game breaking", "game-breaking", "gamebreaking", "blocker", "blocking", "showstopper",
                 "show stopper", "soft lock", "softlock", "soft-lock", "hard lock"]),
    ("major", ["major", "serious", "big problem", "really bad", "huge problem", "critical"]),
    ("minor", ["minor", "small thing", "small issue", "not a big deal", "slight"]),
    ("nit", ["nitpick", "nit-pick", "nit pick", "nitpicky", "nit", "tiny thing", "cosmetic", "super minor"]),
]
SEVERITY_ORDER = {"blocker": 0, "major": 1, "minor": 2, "nit": 3}
TYPES = ("bug", "expectation", "suggestion", "note")
_BUG = ["bug", "broken", "glitch", "glitched", "glitching", "crash", "crashed", "crashes", "wrong", "clipping", "clips",
        "doesn't work", "does not work", "didn't work", "not working", "isn't working", "stuck", "missing",
        "error", "froze", "frozen", "freeze", "freezes", "lag", "lagging", "laggy", "stutter", "stuttering",
        "flicker", "flickering", "t-pose", "t pose", "falls through", "fell through", "didn't register",
        "doesn't register", "no sound", "disappeared", "disappears", "invisible", "snaps", "snapping", "sliding",
        "teleport", "teleported", "can't", "cannot", "won't", "isn't", "didn't"]
_EXPECT = ["i expected", "expected", "i thought", "i assumed", "supposed to", "i was expecting", "should have",
           "should've"]
_SUGGEST = ["recommend", "suggestion", "suggest", "should be", "it'd be better", "it would be better",
            "would be nice", "would be better", "maybe make", "maybe add", "they should", "you should", "we should",
            "should make", "should add", "could be", "make it", "i'd change", "i would change"]
# weak signals: an issue-like sentence without a marker word (lower confidence; not used for mixed audio)
_WEAK = ["doesn't work", "does not work", "not working", "clipping", "stuck", "missing", "froze", "lag",
         "stutter", "flicker", "t-pose", "falls through", "fell through", "didn't register", "no sound",
         "too small", "too big", "too fast", "too slow", "too loud", "too quiet", "too dark", "hard to read",
         "can't see", "weird", "that's odd", "that's not right", "why did"]
_GUESS = [  # (severity, words) for a guess when nothing was said about how bad it is
    ("blocker", ["crash", "crashed", "crashes", "stuck", "soft lock", "softlock", "can't continue", "cannot continue",
                 "can't progress", "froze", "frozen", "freeze", "disconnected", "lost connection", "fell through",
                 "falls through", "won't load", "can't get out"]),
    ("major", ["broken", "doesn't work", "does not work", "not working", "didn't work", "missing", "bug", "glitch",
               "error", "didn't register", "doesn't register", "no sound", "disappeared", "invisible", "lag",
               "stutter", "wrong"]),
]
_DEICTIC = re.compile(r"(?i)\b(this|here|that|right now|just now|there)\b")
_STOPWORDS = {"the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "at", "it", "is", "its", "it's", "this",
              "that", "i", "you", "we", "they", "be", "was", "were", "so", "like", "just", "when", "then", "with",
              "for", "my", "me", "there", "here", "what", "if", "as", "do", "does", "did", "have", "has", "had",
              "not", "no", "are", "am", "would", "could", "should", "will", "can", "up", "out", "all", "one", "um",
              "uh", "okay", "ok", "yeah", "really", "very", "some", "into", "from", "about"}

LLM_SYSTEM = (
    "You read the spoken commentary of a person playing a game and testing it. They say what is wrong, what they "
    "expected and what they would change. Group the numbered utterances into issues. Only use what was said: copy "
    "words from the utterances for expected, observed, suggestion, area and title, and leave a field empty when it "
    "was not said. Never add details that were not said. Utterances that are not about an issue (chatting, thinking "
    "aloud, game dialogue) belong to no issue. Mark retracts true for an utterance group that takes back the previous "
    "issue (\"scratch that\", \"never mind\"). Answer only with JSON: {\"issues\": [{\"utts\": [<utterance numbers>], "
    "\"type\": \"bug\" | \"expectation\" | \"suggestion\" | \"note\", \"severity\": \"blocker\" | \"major\" | "
    "\"minor\" | \"nit\", \"severity_spoken\": true | false, \"expected\": \"...\", \"observed\": \"...\", "
    "\"suggestion\": \"...\", \"area\": \"...\", \"title\": \"...\", \"retracts\": false}]}")


# ---------------------------------------------------------------- small helpers

def mmss(t: float) -> str:
    t = max(0.0, float(t))
    h, rem = divmod(int(round(t)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9'\- ]+", " ", (text or "").lower().replace("’", "'"))).strip()


def _has(text: str, phrase: str) -> bool:
    """Whole-word / whole-phrase match, case-insensitive."""
    return re.search(r"(?<![a-z0-9'])" + re.escape(phrase.lower()) + r"(?![a-z0-9'])", _norm(text)) is not None


def _first(text: str, phrases: Iterable[str]) -> Optional[str]:
    hits = [(m.start(), p) for p in phrases
            for m in [re.search(r"(?<![a-z0-9'])" + re.escape(p.lower()) + r"(?![a-z0-9'])", _norm(text))] if m]
    return min(hits)[1] if hits else None


def _content(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(w) >= 3 and w not in _STOPWORDS]


def similarity(a: str, b: str) -> float:
    """How alike two issue texts are: content-word overlap, or the character ratio when that is higher."""
    ca, cb = set(_content(a)), set(_content(b))
    jac = len(ca & cb) / len(ca | cb) if ca and cb else 0.0
    small = len(ca & cb) / min(len(ca), len(cb)) if ca and cb else 0.0
    ratio = difflib.SequenceMatcher(a=_norm(a), b=_norm(b)).ratio()
    return max(jac, 0.8 * small, ratio)


def strip_filler(text: str) -> str:
    """'um', 'uh', 'you know' out of a sentence, nothing else changed."""
    out = text or ""
    for f in sorted(FILLER, key=len, reverse=True):
        out = re.sub(r"(?i)(?<![a-z0-9'])" + re.escape(f) + r"(?![a-z0-9'])[,.]?\s*", "", out)
    out = re.sub(r"\s+([,.?!])", r"\1", re.sub(r"\s{2,}", " ", out)).strip(" ,")
    return out[:1].upper() + out[1:] if out else out


def _grounded(field: str, source: str, need: float = 0.8) -> bool:
    """A field's content words are in what was said (at least `need` of them)."""
    cw = _content(field)
    if not cw:
        return bool(_norm(field)) and _norm(field) in _norm(source)
    src = set(re.findall(r"[a-z0-9']+", (source or "").lower()))
    return sum(1 for w in cw if w in src) / len(cw) >= need


# ---------------------------------------------------------------- utterances

def utterances(words: list, gap: float = 0.8) -> list:
    """Words -> utterances, split at a pause longer than `gap` s, or at a sentence end followed by a short pause."""
    out, cur = [], []
    for w in words or []:
        if not str(w.get("w", "")).strip():
            continue
        if cur:
            pause = float(w["s"]) - float(cur[-1]["e"])
            ended = re.search(r"[.?!]$", str(cur[-1]["w"]).strip()) is not None
            if pause > gap or (ended and pause > 0.3):
                out.append(_utt(cur))
                cur = []
        cur.append(w)
    if cur:
        out.append(_utt(cur))
    return out


def _utt(ws: list) -> dict:
    text = re.sub(r"\s+([,.?!])", r"\1", " ".join(str(w["w"]).strip() for w in ws)).strip()
    ps = [float(w["p"]) for w in ws if w.get("p") is not None]
    return {"start": float(ws[0]["s"]), "end": float(ws[-1]["e"]), "text": text, "words": list(ws),
            "conf": (sum(ps) / len(ps)) if ps else None}


# ---------------------------------------------------------------- classification and fields

def classify(text: str) -> str:
    """bug when something is wrong (also when the player then says what they expected or would change),
    expectation when only the expectation was said, suggestion for a change wanted, note otherwise."""
    wrong = any(_has(text, p) for p in _BUG + ["doesn't", "does not", "won't", "will not", "not"])
    if any(_has(text, p) for p in ("bug", "glitch", "crash", "crashed", "broken")):
        return "bug"
    if any(_has(text, p) for p in _EXPECT):
        # "I expected it to open, but it doesn't": something is wrong, so a bug with its expectation
        expect_only = re.sub(r"(?i)\b(?:i (?:was )?expect(?:ed|ing)|i thought|i assumed|supposed to)\b[^.?!]*", "", text)
        return "bug" if any(_has(expect_only, p) for p in _BUG + ["doesn't", "won't", "not"]) else "expectation"
    if any(_has(text, p) for p in _SUGGEST):
        return "suggestion"
    if wrong:
        return "bug"
    return "note"


def severity_of(text: str, kind: str) -> tuple:
    """(severity, 'spoken' | 'guessed')."""
    for sev, words in SEVERITY_SPOKEN:
        if any(_has(text, w) for w in words):
            return sev, "spoken"
    for sev, words in _GUESS:
        if any(_has(text, w) for w in words):
            return sev, "guessed"
    return {"bug": "major", "expectation": "minor", "suggestion": "minor", "note": "nit"}.get(kind, "minor"), "guessed"


def _sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\s*;\s*", text or "") if s.strip()]


def _after(text: str, patterns: list) -> str:
    """The rest of the sentence after the first pattern that matches (words as said)."""
    for s in _sentences(text):
        for pat in patterns:
            m = re.search(pat, s, flags=re.I)
            if m:
                rest = s[m.end():].strip(" ,:-")
                rest = re.split(r"(?i)\s+\bbut\b\s+", rest)[0].strip(" ,.")
                if len(_content(rest)) >= 1:
                    return rest
    return ""


_LEAD = re.compile(r"(?i)^\s*(?:(?:okay|ok|so|alright|right|um|uh|well|and|oh)\b[,.]?\s*)*(?:(?:new|another|one more)\s+)?"
                   r"(?:bug|issue|glitch|note|suggestion|crash|nitpick|problem)\b(?:\s+(?:here|there|number \w+))?"
                   r"\s*[:,.-]*\s*")
_EXP_PATS = [r"\bi (?:was )?expect(?:ed|ing)(?: that)?\b",
             r"\bi thought (?:it|that|they|the \w+)? ?(?:would|was going to|'d)?\b", r"\bi assumed (?:it would)?\b",
             r"\b(?:it|this|that|they|the \w+) (?:is|are|was) supposed to\b", r"\bsupposed to\b",
             r"\b(?:it|this|that) should (?:have|'ve)\b", r"\bexpected\b"]
_OBS_PATS = [r"\bbut (?:instead )?(?=it|they|the|this|that|i|nothing|there)", r"\binstead,? ",
             r"\bwhat happen(?:s|ed) is\b", r"\bactually\b"]
_SUG_PATS = [r"\bi(?:'d| would)? recommend(?: that)?\b", r"\bmy suggestion is(?: that| to)?\b", r"\bsuggestion[:,]?",
             r"\bi(?:'d| would)? suggest(?: that)?\b", r"\b(?:it|that|this) would be (?:nice|better|good) (?:if|to)?\b",
             r"\bit'd be (?:nice|better) (?:if|to)?\b", r"\bmaybe (?=make|add|change|move|use|show|put)",
             r"\b(?:they|you|we) should\b", r"\b(?:it|this|that|the \w+(?: \w+)?) should be\b",
             r"\bshould (?=be|make|add|have|show|say|use)", r"\bi(?:'d| would) change\b",
             r"\b(?:it|this|that|they) should (?:probably |really |also |maybe |just |definitely )*(?=[a-z])"]


def extract_fields(said: str, kind: str) -> dict:
    """expected / observed / suggestion from what was said; empty when not said."""
    expected = _after(said, _EXP_PATS)
    suggestion = _after(said, _SUG_PATS) if kind != "expectation" or not expected else _after(said, _SUG_PATS[:9])
    if suggestion and expected and _norm(suggestion) in _norm(expected):
        suggestion = ""
    observed = _after(said, _OBS_PATS)
    if not observed and kind == "bug":
        # a bug report describes what is seen: the sentence with the bug words (as said)
        for s in _sentences(said):
            if any(_has(s, p) for p in _BUG + ["doesn't", "won't"]) and \
                    not any(re.search(p, s, flags=re.I) for p in _EXP_PATS + _SUG_PATS):
                observed = _LEAD.sub("", s).strip(" .")
                break
    return {"expected": expected, "observed": observed, "suggestion": suggestion}


def title_of(said: str) -> str:
    t = _LEAD.sub("", said or "").strip()
    first = _sentences(t)[0] if _sentences(t) else t
    words = first.split()
    out = " ".join(words[:10]).strip(" ,.;:")
    return (out[:1].upper() + out[1:]) if out else (said or "")[:60]


def area_of(said: str, glossary_terms: Iterable[str] = ()) -> tuple:
    """(area, source): a glossary term that was said, a spoken place ("the inventory screen", "level 2 door"), or
    ("", "guess") when nothing says where."""
    terms = sorted((t for t in glossary_terms if t and t.strip()), key=len, reverse=True)
    for t in terms:
        if _has(said, t.strip()):
            return t.strip(), "glossary"
    m = re.search(r"(?i)\b((?:the |this |that )?(?:\w+ ){0,2}(?:screen|menu|level \w+|door|map|room|area|zone|lobby|"
                  r"shop|inventory|hud|tutorial|boss(?: fight)?|cutscene|loading screen|settings|stage \w+|"
                  r"world \w+)(?: \w+)?)\b", said or "")
    if m:
        a = re.sub(r"(?i)^(the|this|that)\s+", "", m.group(1)).strip()
        a = re.sub(r"(?i)\s+(is|are|was|were|has|have|does|did|keeps|won't|doesn't|isn't|should|just|and|but)$", "",
                   a).strip()
        if len(_content(a)) >= 1:
            return a, "said"
    return "", "guess"


# ---------------------------------------------------------------- low confidence and notes

def low_confidence_stretches(words: list, low_conf: float = 0.5, min_len: float = 2.0, join_gap: float = 0.6) -> list:
    """Stretches of at least `min_len` s where the speech recogniser was unsure (word probability under low_conf):
    the report says 'check the audio at mm:ss'. -> [{"start", "end", "mmss"}]."""
    out, run = [], []
    for w in words or []:
        p = w.get("p")
        if p is not None and float(p) < low_conf:
            if run and float(w["s"]) - float(run[-1]["e"]) > join_gap:
                out.append(run)
                run = []
            run.append(w)
        elif run:
            out.append(run)
            run = []
    if run:
        out.append(run)
    res = []
    for r in out:
        s, e = float(r[0]["s"]), float(r[-1]["e"])
        if e - s >= min_len:
            res.append({"start": round(s, 3), "end": round(e, 3), "mmss": mmss(s)})
    return res


def parse_notes(text: Optional[str]) -> list:
    """'mm:ss text' or 'h:mm:ss text' lines (an OBS hotkey log, a notes app) -> [{"t", "text"}]."""
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*\[?(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.\d+)?\]?\s*[-–:|]?\s*(.+?)\s*$", line)
        if not m or not m.group(4).strip():
            continue
        h, mi, s = int(m.group(1) or 0), int(m.group(2)), int(m.group(3))
        out.append({"t": float(h * 3600 + mi * 60 + s), "text": m.group(4).strip()})
    return out


# ---------------------------------------------------------------- the issue record

def _issue(utts: list, words_all: list, kind: Optional[str] = None, detected_by: str = "spoken",
           confidence: float = 0.8, glossary_terms: Iterable[str] = ()) -> dict:
    raw = " ".join(u["text"] for u in utts).strip()
    said = strip_filler(raw)
    k = kind if kind in TYPES else classify(said)
    sev, src = severity_of(said, k)
    fields = extract_fields(said, k)
    area, asrc = area_of(said, glossary_terms)
    start, end = min(u["start"] for u in utts), max(u["end"] for u in utts)
    return {"id": "", "type": k, "severity": sev, "severity_source": src, "title": title_of(said),
            "start": round(start, 3), "end": round(end, 3), "start_mmss": mmss(start), "end_mmss": mmss(end),
            "said": said, "raw": raw, **fields, "area": area, "area_source": asrc, "detected_by": detected_by,
            "confidence": round(confidence, 2), "repeats": [], "retracted": False, "unattributed": False,
            "context_before": context_before(words_all, start), "low_confidence": [], "segment": None,
            "deictic": bool(_DEICTIC.search(raw)), "_utts": list(utts)}


def context_before(words: list, t: float, span: float = 30.0) -> str:
    ws = [w for w in words or [] if float(w["e"]) <= t + 0.01 and float(w["s"]) >= t - span]
    return re.sub(r"\s+([,.?!])", r"\1", " ".join(str(w["w"]).strip() for w in ws)).strip()


_SEV_WORDS = [w for _s, ws in SEVERITY_SPOKEN for w in ws if w not in ("slight", "nit")]


def _marker_in(text: str, markers: list) -> Optional[str]:
    """The marker that starts an issue; a spoken severity ("nitpick", "game breaking") counts as one too."""
    return _first(text, markers) or _first(text, _SEV_WORDS)


def _strong_in(text: str, markers: list) -> bool:
    return _marker_in(text, markers) is not None


# ---------------------------------------------------------------- rules mode

def _rules(utts: list, words_all: list, markers: list, mixed_audio: bool, glossary_terms) -> list:
    issues: list = []
    cur = None                # the open issue: {"utts": [...], "parts": set(), "conf", "unattributed"}
    retry_pending = None      # index into issues of the issue a "let me try that again" refers to
    group_gap = 4.0

    def close():
        nonlocal cur
        if cur:
            it = _issue(cur["utts"], words_all, confidence=cur["conf"], glossary_terms=glossary_terms)
            it["unattributed"] = cur["unattributed"]
            if cur.get("retry_of") is not None:
                it["_retry_of"] = cur["retry_of"]
            issues.append(it)
        cur = None

    for u in utts:
        text = u["text"]
        # a spoken correction takes back the issue just made
        rp = _first(text, RETRACT)
        if rp:
            if cur:
                close()
            prev = next((i for i in reversed(issues) if not i["retracted"]), None)
            if prev is not None:
                prev["retracted"] = True
            rest = re.split(r"(?i)" + re.escape(rp), text, maxsplit=1)[-1].strip(" ,.")
            if rest and _strong_in(rest, markers):
                u = dict(u, text=rest)
                text = rest
            else:
                continue
        if _first(text, RETRY):
            if cur:
                close()
            retry_pending = len(issues) - 1 if issues else None
            continue
        mk = _marker_in(text, markers)
        weak = (not mk) and any(_has(text, p) for p in _WEAK)
        if cur:
            near = u["start"] - cur["utts"][-1]["end"] <= group_gap
            if near and not mk:
                cur["utts"].append(u)
                continue
            bare = len(_content(" ".join(x["text"] for x in cur["utts"]))) <= 1      # only "Glitch." so far
            if near and mk and bare:
                cur["utts"].append(u)          # the marker word was said on its own: this sentence is its content
                continue
            if near and mk and CONTINUE_MARKERS.get(mk.lower()) and CONTINUE_MARKERS[mk.lower()] not in cur["parts"]:
                cur["utts"].append(u)
                cur["parts"].add(CONTINUE_MARKERS[mk.lower()])
                continue
            close()
        if mk:
            cur = {"utts": [u], "parts": {CONTINUE_MARKERS.get(mk.lower(), "start")}, "conf": 0.8,
                   "unattributed": False, "retry_of": retry_pending}
            retry_pending = None
        elif weak:
            # an issue-like sentence without a marker word: kept, less sure; with mixed audio it may be game voices
            cur = {"utts": [u], "parts": {"start"}, "conf": 0.5, "unattributed": bool(mixed_audio),
                   "retry_of": retry_pending}
            retry_pending = None
    close()
    return issues


# ---------------------------------------------------------------- LLM mode

def _llm_issues(utts: list, words_all: list, llm: Callable, markers: list, mixed_audio: bool,
                glossary_terms) -> list:
    lines = [f"[{i}] {mmss(u['start'])} {u['text']}" for i, u in enumerate(utts)]
    gl = [t for t in glossary_terms if t]
    user = (("Game words (spell them like this): " + ", ".join(gl[:60]) + "\n\n") if gl else "") + \
        "Utterances:\n" + "\n".join(lines)
    data = llm(LLM_SYSTEM, user, 4000, 0.0)
    if isinstance(data, str):
        data = json.loads(data)
    items = data.get("issues") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("no issue list in the answer")
    out, used = [], set()
    for it in items:
        if not isinstance(it, dict):
            raise ValueError("an issue is not an object")
        idx = it.get("utts")
        if not isinstance(idx, list) or not idx or not all(isinstance(i, int) and 0 <= i < len(utts) for i in idx):
            raise ValueError("an issue points at utterances that don't exist")
        idx = sorted(set(idx) - used)
        if not idx:
            continue
        used |= set(idx)
        group = [utts[i] for i in idx]
        source = " ".join(u["text"] for u in group)
        if it.get("retracts") and _first(source, RETRACT):
            prev = next((x for x in reversed(out) if not x["retracted"]), None)
            if prev is not None:
                prev["retracted"] = True
            if not _strong_in(re.split(r"(?i)" + re.escape(_first(source, RETRACT)), source, maxsplit=1)[-1], markers):
                continue
        kind = it.get("type") if it.get("type") in TYPES else None
        rec = _issue(group, words_all, kind=kind, confidence=0.75, glossary_terms=glossary_terms)
        sev = it.get("severity")
        if sev in SEVERITY_ORDER:
            spoken = any(any(_has(source, w) for w in ws) for _s, ws in SEVERITY_SPOKEN)
            if it.get("severity_spoken") and spoken:
                rec["severity"], rec["severity_source"] = severity_of(source, rec["type"])
            elif rec["severity_source"] != "spoken":
                rec["severity"], rec["severity_source"] = sev, "guessed"
        # fields only from what was said: a field whose words aren't in the utterances is dropped
        for f in ("expected", "observed", "suggestion"):
            v = str(it.get(f) or "").strip()
            if v and _grounded(v, source):
                rec[f] = v
            elif v:
                rec[f] = rec[f] if rec[f] and _grounded(rec[f], source) else ""
                rec.setdefault("_dropped", []).append(f)
        a = str(it.get("area") or "").strip()
        if a and _grounded(a, source, 1.0):
            rec["area"], rec["area_source"] = a, ("glossary" if any(_norm(a) == _norm(t) for t in gl) else "said")
        t = str(it.get("title") or "").strip()
        if t and _grounded(t, source, 0.6):
            rec["title"] = t[:120]
        if mixed_audio and not any(_strong_in(u["text"], markers) for u in group):
            rec["unattributed"] = True
        out.append(rec)
    return out


# ---------------------------------------------------------------- repeats

def merge_repeats(issues: list, threshold: float = 0.6) -> list:
    """The same issue narrated more than once becomes one issue with repeats[] (the first keeps its fields; empty
    fields are filled from the later ones). A retry ("let me try that again") links the next attempt to the issue
    before it when they are alike (looser test)."""
    kept: list = []
    for it in sorted(issues, key=lambda x: x["start"]):
        if it["retracted"]:
            kept.append(it)
            continue
        target = None
        rof = it.pop("_retry_of", None)
        if rof is not None and 0 <= rof < len(issues):
            cand = issues[rof]
            if cand in kept and not cand["retracted"] and similarity(cand["said"], it["said"]) >= 0.3:
                target = cand
        if target is None:
            for k in reversed(kept):
                if k["retracted"] or k["detected_by"] != it["detected_by"]:
                    continue
                both = bool(k["area"] and it["area"] and _norm(k["area"]) == _norm(it["area"]))
                same_area = both or not k["area"] or not it["area"]
                sim = max(similarity(k["said"], it["said"]),
                          similarity(k["observed"] or k["title"], it["observed"] or it["title"]))
                if same_area and sim >= (threshold - 0.15 if both else threshold):
                    target = k
                    break
        if target is None:
            kept.append(it)
            continue
        target["repeats"].append(it["start"])
        for f in ("expected", "observed", "suggestion", "area"):
            if not target[f] and it[f]:
                target[f] = it[f]
                if f == "area":
                    target["area_source"] = it["area_source"]
        if SEVERITY_ORDER.get(it["severity"], 9) < SEVERITY_ORDER.get(target["severity"], 9) and \
                it["severity_source"] == "spoken":
            target["severity"], target["severity_source"] = it["severity"], "spoken"
        target["confidence"] = round(max(target["confidence"], it["confidence"]), 2)
        target["low_confidence"] = sorted(set(target["low_confidence"]) | set(it["low_confidence"]))
    for k in kept:
        k["repeats"] = sorted(round(r, 3) for r in k["repeats"])
    return kept


# ---------------------------------------------------------------- the entry point

def find_issues(utts: list, *, markers: Optional[list] = None, llm: Optional[Callable] = None,
                mixed_audio: bool = False, glossary_terms: Iterable[str] = (), notes_items: Iterable[dict] = (),
                low_conf: float = 0.5) -> tuple:
    """Utterances (from utterances()) -> (issues, mode_note). Issues are sorted by time with ids P-001...; retracted
    ones stay in the list with retracted=True (the report leaves them out); notes_items (parse_notes) become extra
    issues with detected_by "notes"."""
    mk = [m.strip().lower() for m in (markers or DEFAULT_MARKERS) if m and m.strip()]
    glossary_terms = [t for t in glossary_terms if t]
    words_all = [w for u in utts for w in u["words"]]
    mode = None
    issues = None
    if llm is not None and utts:
        try:
            issues = _llm_issues(utts, words_all, llm, mk, mixed_audio, glossary_terms)
            rules_n = sum(1 for i in _rules(utts, words_all, mk, mixed_audio, glossary_terms) if not i["retracted"])
            if not issues and rules_n:
                raise ValueError(f"no issues from the text model, {rules_n} from the marker words")
            dropped = sum(len(i.get("_dropped", [])) for i in issues)
            mode = ("issues found by the text model" + (f"; {dropped} field(s) it wrote were left out because the "
                                                        "words weren't in what was said" if dropped else ""))
        except Exception as exc:  # noqa: BLE001
            issues = None
            mode = f"the text model's answer couldn't be used ({str(exc)[:120]}), so issues were found by marker words"
    if issues is None:
        issues = _rules(utts, words_all, mk, mixed_audio, glossary_terms)
        mode = mode or "issues found by marker words (no text model)"
    if mixed_audio:
        mode += ("; only one mixed audio track: game dialogue may be in the transcript, so only speech near a marker "
                 "word counts and the rest is marked unattributed")
    # notes from a hotkey log or a notes app
    for n in notes_items or ():
        t = float(n["t"])
        u = {"start": t, "end": t + 1.0, "text": str(n["text"]), "words": [], "conf": None}
        rec = _issue([u], words_all, detected_by="notes", confidence=0.9, glossary_terms=glossary_terms)
        issues.append(rec)
    issues = merge_repeats(issues)
    stretches = low_confidence_stretches(words_all, low_conf)
    for it in issues:
        lo, hi = it["start"] - 1.0, it["end"] + 1.0
        it["low_confidence"] = sorted({s["mmss"] for s in stretches
                                       if s["end"] >= lo and s["start"] <= hi}
                                      | set(it.get("low_confidence") or []))
        it.pop("_utts", None)
        it.pop("_dropped", None)
        it.pop("_retry_of", None)
    issues.sort(key=lambda x: x["start"])
    for n, it in enumerate(issues, start=1):
        it["id"] = f"P-{n:03d}"
    return issues, mode


def rank(issues: list) -> list:
    """Report order: worst first, then by time; retracted and unattributed issues last."""
    return sorted(issues, key=lambda i: (bool(i.get("retracted")), bool(i.get("unattributed")),
                                         SEVERITY_ORDER.get(i.get("severity"), 9), float(i.get("start") or 0)))
