"""Programmatic multi-constraint verifier library covering all 7 IFBench-style families.

Zero external dependencies (stdlib only). Used by `generate_if_nemo.py` inside NeMo Data Designer's
`LocalCallableValidatorParams` to guarantee 100% deterministic constraint verification, plus
anti-contamination deduplication against `allenai/IFBench_test`.

Weighted toward base `thinkingmachines/Inkling-2-Mini`'s empirically weakest IFBench families:
  - `words` (30.3% base)
  - `ratio` (38.6% base)
  - `repeat` (55.6% base)
  - `sentence` (57.1% base)
  - plus `count` (66.2%), `format` (61.2%), `custom` (54.5%).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any, Callable

WORD_RE = re.compile(r"\b[A-Za-z0-9']+\b")
ALPHA_WORD_RE = re.compile(r"\b[A-Za-z]+\b")

STOP_WORDS = frozenset(
    "the a an and or of to in on for with is are was were be been being it this that these those "
    "as at by from about what how why when which who whom into your you me my our their his her its "
    "can could would should will shall do does did have has had not no yes if then than so such very "
    "more most some any each other but also just only too".split()
)

FORBID_POOL = [
    "very", "really", "important", "however", "thing", "good", "great", "many", "also", "just",
    "always", "never", "actually", "basically", "simply", "quite", "overall", "various", "several",
    "often", "truly", "certainly", "definitely", "perhaps", "obviously",
]

END_PHRASES = [
    "Let me know if you want a deeper breakdown.",
    "That covers the essential details.",
    "Reach out if anything needs adjustment.",
    "Thank you for reading this brief.",
    "Hope this gives you a clear starting point.",
]

FIRST_WORDS = ["Consider", "Today", "Start", "Imagine", "Focus", "Review", "Notice", "Begin"]

REPEAT_PHRASES = [
    "clarity drives execution",
    "verify before acting",
    "small steps compound",
    "measure what matters",
    "details shape outcomes",
    "consistency beats speed",
]

ANCHOR_WORDS = [
    "signal", "craft", "margin", "cadence", "balance", "metric", "method", "pattern",
    "bridge", "horizon", "anchor", "clarity", "rhythm", "scope", "lever",
]


def extract_words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def extract_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for seg in re.split(r"(?<=[.!?])\s+", line):
            s = seg.strip()
            if s and any(ch.isalnum() for ch in s):
                out.append(s)
    return out


def normalize_for_dedup(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = normalize_for_dedup(text).split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def max_jaccard(text: str, ref_ngrams: list[set[tuple[str, ...]]], n: int = 5) -> float:
    g = word_ngrams(text, n=n)
    if not g:
        return 0.0
    best = 0.0
    for rg in ref_ngrams:
        if not rg:
            continue
        inter = len(g & rg)
        if inter:
            j = inter / len(g | rg)
            if j > best:
                best = j
    return best


@dataclass(frozen=True)
class ConstraintSpec:
    constraint_id: str
    if_family: str      # words | ratio | repeat | sentence | count | format | custom
    conflict_group: str
    params: dict[str, Any]
    instruction: str


def build_checker(spec: ConstraintSpec) -> Callable[[str], bool]:
    cid = spec.constraint_id
    p = spec.params

    # --- words family (base 30.3%) ---
    if cid == "forbidden_words":
        ws = [w.lower() for w in p["words"]]
        return lambda r: not any(re.search(rf"\b{re.escape(w)}\b", r.lower()) for w in ws)
    if cid == "keyword_exact":
        kw, n = p["word"].lower(), int(p["n"])
        return lambda r: len(re.findall(rf"\b{re.escape(kw)}\b", r.lower())) == n
    if cid == "keyword_min":
        kw, n = p["word"].lower(), int(p["n"])
        return lambda r: len(re.findall(rf"\b{re.escape(kw)}\b", r.lower())) >= n
    if cid == "letter_freq_min":
        ch, n = p["letter"].lower(), int(p["n"])
        return lambda r: r.lower().count(ch) >= n
    if cid == "letter_freq_max":
        ch, n = p["letter"].lower(), int(p["n"])
        return lambda r: r.lower().count(ch) <= n
    if cid == "no_letter":
        ch = p["letter"].lower()
        return lambda r: ch not in r.lower()
    if cid == "starts_with_letter_min":
        ch, n = p["letter"].lower(), int(p["n"])
        return lambda r: sum(1 for w in ALPHA_WORD_RE.findall(r) if w.lower().startswith(ch)) >= n
    if cid == "first_word":
        w = p["word"].lower()
        def _chk_first(r: str) -> bool:
            m = re.match(r"^\W*([A-Za-z]+)", r)
            return bool(m) and m.group(1).lower() == w
        return _chk_first

    # --- ratio family (base 38.6%) ---
    if cid == "unique_word_ratio":
        pct = int(p["pct"])
        def _chk_uniq(r: str) -> bool:
            ws = [w.lower() for w in extract_words(r)]
            return len(ws) >= 25 and (len(set(ws)) / len(ws)) >= (pct / 100.0)
        return _chk_uniq
    if cid == "caps_ratio_max":
        pct = int(p["pct"])
        def _chk_caps_ratio(r: str) -> bool:
            ws = ALPHA_WORD_RE.findall(r)
            return bool(ws) and (sum(1 for w in ws if len(w) >= 2 and w.isupper()) / len(ws)) <= (pct / 100.0)
        return _chk_caps_ratio
    if cid == "stop_word_ratio_max":
        pct = int(p["pct"])
        def _chk_stop(r: str) -> bool:
            ws = [w.lower() for w in ALPHA_WORD_RE.findall(r)]
            return len(ws) >= 20 and (sum(1 for w in ws if w in STOP_WORDS) / len(ws)) <= (pct / 100.0)
        return _chk_stop
    if cid == "avg_sentence_words_range":
        lo, hi = float(p["lo"]), float(p["hi"])
        def _chk_avg_sent(r: str) -> bool:
            sents = extract_sentences(r)
            if len(sents) < 2:
                return False
            avg = sum(len(extract_words(s)) for s in sents) / len(sents)
            return lo <= avg <= hi
        return _chk_avg_sent

    # --- repeat family (base 55.6%) ---
    if cid == "repeat_phrase_exact":
        phrase, n = p["phrase"].lower(), int(p["n"])
        return lambda r: r.lower().count(phrase) == n
    if cid == "no_duplicate_sentences":
        def _chk_nodup(r: str) -> bool:
            sents = [normalize_for_dedup(s) for s in extract_sentences(r)]
            return len(sents) >= 3 and len(sents) == len(set(sents))
        return _chk_nodup
    if cid == "end_phrase":
        phrase = p["phrase"]
        return lambda r: r.strip().endswith(phrase)

    # --- sentence family (base 57.1%) ---
    if cid == "sentences_exact":
        n = int(p["n"])
        return lambda r: len(extract_sentences(r)) == n
    if cid == "sentences_range":
        lo, hi = int(p["lo"]), int(p["hi"])
        return lambda r: lo <= len(extract_sentences(r)) <= hi
    if cid == "sentence_len_max":
        n = int(p["n"])
        def _chk_slen(r: str) -> bool:
            sents = extract_sentences(r)
            return bool(sents) and all(len(extract_words(s)) <= n for s in sents)
        return _chk_slen
    if cid == "question_count_exact":
        n = int(p["n"])
        return lambda r: r.count("?") == n

    # --- count family (base 66.2%) ---
    if cid == "words_range":
        lo, hi = int(p["lo"]), int(p["hi"])
        return lambda r: lo <= len(extract_words(r)) <= hi
    if cid == "words_max":
        n = int(p["n"])
        return lambda r: 10 <= len(extract_words(r)) <= n
    if cid == "words_min":
        n = int(p["n"])
        return lambda r: len(extract_words(r)) >= n
    if cid == "paragraphs_exact":
        n = int(p["n"])
        def _chk_paras(r: str) -> bool:
            parts = [x.strip() for x in re.split(r"\s*\*\*\*\s*", r.strip()) if x.strip()]
            return len(parts) == n
        return _chk_paras
    if cid == "bullets_exact":
        n = int(p["n"])
        return lambda r: len(re.findall(r"^\s*[\*\-]\s+\S", r, re.M)) == n
    if cid == "numbered_exact":
        n = int(p["n"])
        return lambda r: len(re.findall(r"^\s*\d+\.\s+\S", r, re.M)) == n

    # --- format family (base 61.2%) ---
    if cid == "title_brackets":
        return lambda r: re.search(r"<<[^\n<>]{2,80}>>", r) is not None
    if cid == "highlights_min":
        n = int(p["n"])
        def _chk_hl(r: str) -> bool:
            t = re.sub(r"\*\*", "", r)
            t = re.sub(r"^\s*\*\s", "", t, flags=re.M)
            return len(re.findall(r"\*[^\n\*]{2,60}\*", t)) >= n
        return _chk_hl
    if cid == "placeholders_min":
        n = int(p["n"])
        return lambda r: len(re.findall(r"\[[^\[\]\n]{2,40}\]", r)) >= n
    if cid == "sections_exact":
        n = int(p["n"])
        return lambda r: len(re.findall(r"^\s*SECTION\s+\d+\b", r, re.M)) == n
    if cid == "postscript":
        return lambda r: re.search(r"^\s*P\.S\.\s+\S", r, re.M) is not None
    if cid == "no_comma":
        return lambda r: "," not in r
    if cid == "no_exclaim_question":
        return lambda r: "!" not in r and "?" not in r
    if cid == "lowercase":
        return lambda r: r == r.lower() and any(c.isalpha() for c in r)
    if cid == "caps_words_min":
        n = int(p["n"])
        return lambda r: sum(1 for w in ALPHA_WORD_RE.findall(r) if len(w) >= 2 and w.isupper()) >= n
    if cid == "json_format":
        def _chk_json(r: str) -> bool:
            t = r.strip()
            for pref in ("```json", "```JSON", "```"):
                if t.startswith(pref):
                    t = t[len(pref) :]
                    break
            if t.endswith("```"):
                t = t[:-3]
            try:
                obj = json.loads(t.strip())
                return isinstance(obj, (dict, list)) and len(obj) > 0
            except Exception:
                return False
        return _chk_json

    # --- custom family (base 54.5%) ---
    if cid == "step_tags_exact":
        n = int(p["n"])
        def _chk_steps(r: str) -> bool:
            return all(f"[Step {i}]" in r for i in range(1, n + 1)) and f"[Step {n + 1}]" not in r
        return _chk_steps
    if cid == "two_parts_asterisks":
        def _chk_two(r: str) -> bool:
            parts = r.split("******")
            return len(parts) == 2 and all(len(extract_words(x)) >= 12 for x in parts)
        return _chk_two

    raise KeyError(f"Unknown constraint_id: {cid}")


# Weighted toward Inkling-2-Mini's weakest IFBench families: words, ratio, repeat, sentence
CONSTRAINT_WEIGHTS: list[tuple[str, float]] = [
    # words (heavy)
    ("forbidden_words", 2.2),
    ("keyword_exact", 2.0),
    ("keyword_min", 1.8),
    ("letter_freq_min", 1.6),
    ("letter_freq_max", 1.5),
    ("no_letter", 1.6),
    ("starts_with_letter_min", 1.8),
    ("first_word", 1.2),
    # ratio (heavy)
    ("unique_word_ratio", 2.2),
    ("caps_ratio_max", 1.4),
    ("stop_word_ratio_max", 2.0),
    ("avg_sentence_words_range", 1.8),
    # repeat (heavy)
    ("repeat_phrase_exact", 2.0),
    ("no_duplicate_sentences", 1.2),
    ("end_phrase", 1.5),
    # sentence (heavy)
    ("sentences_exact", 2.0),
    ("sentences_range", 1.5),
    ("sentence_len_max", 1.8),
    ("question_count_exact", 1.5),
    # count
    ("words_range", 2.0),
    ("words_max", 1.3),
    ("words_min", 1.3),
    ("paragraphs_exact", 1.3),
    ("bullets_exact", 1.4),
    ("numbered_exact", 1.3),
    # format
    ("title_brackets", 1.4),
    ("highlights_min", 1.4),
    ("placeholders_min", 1.3),
    ("sections_exact", 1.3),
    ("postscript", 1.2),
    ("no_comma", 1.6),
    ("no_exclaim_question", 1.4),
    ("lowercase", 1.2),
    ("caps_words_min", 1.2),
    ("json_format", 0.7),
    # custom
    ("step_tags_exact", 1.5),
    ("two_parts_asterisks", 1.1),
]


def _instantiate(cid: str, rng: random.Random) -> ConstraintSpec:
    if cid == "forbidden_words":
        ws = rng.sample(FORBID_POOL, 3)
        return ConstraintSpec(cid, "words", "lexical_forbid", {"words": ws}, f"Do not use any of these words: {', '.join(repr(w) for w in ws)}.")
    if cid == "keyword_exact":
        w = rng.choice(ANCHOR_WORDS); n = rng.choice([2, 3])
        return ConstraintSpec(cid, "words", "lexical_kw", {"word": w, "n": n}, f"Include the exact word '{w}' exactly {n} times (case-insensitive).")
    if cid == "keyword_min":
        w = rng.choice(ANCHOR_WORDS); n = rng.choice([2, 3, 4])
        return ConstraintSpec(cid, "words", "lexical_kw", {"word": w, "n": n}, f"Use the word '{w}' at least {n} times.")
    if cid == "letter_freq_min":
        ch = rng.choice("aeiostnr"); n = rng.choice([15, 20, 25])
        return ConstraintSpec(cid, "words", "letter_freq", {"letter": ch, "n": n}, f"The letter '{ch}' must appear at least {n} times in your response.")
    if cid == "letter_freq_max":
        ch = rng.choice("bcdfghmpvwy"); n = rng.choice([3, 5, 8])
        return ConstraintSpec(cid, "words", "letter_freq", {"letter": ch, "n": n}, f"The letter '{ch}' may appear at most {n} times in your response.")
    if cid == "no_letter":
        ch = rng.choice(["z", "q", "x", "j"])
        return ConstraintSpec(cid, "words", "no_letter", {"letter": ch}, f"Do not use the letter '{ch}' anywhere in your response.")
    if cid == "starts_with_letter_min":
        ch = rng.choice(["s", "c", "p", "m", "t", "r"]); n = rng.choice([6, 8, 10])
        return ConstraintSpec(cid, "words", "starts_letter", {"letter": ch, "n": n}, f"Include at least {n} words that start with the letter '{ch}'.")
    if cid == "first_word":
        w = rng.choice(FIRST_WORDS)
        return ConstraintSpec(cid, "words", "start", {"word": w}, f"The very first word of your response must be '{w}'.")

    if cid == "unique_word_ratio":
        pct = rng.choice([60, 68, 75])
        return ConstraintSpec(cid, "ratio", "ratio_uniq", {"pct": pct}, f"At least {pct}% of all words in your response must be unique (and write at least 25 words).")
    if cid == "caps_ratio_max":
        pct = rng.choice([5, 10])
        return ConstraintSpec(cid, "ratio", "case", {"pct": pct}, f"At most {pct}% of words may be written in ALL CAPS (2+ letters).")
    if cid == "stop_word_ratio_max":
        pct = rng.choice([32, 36, 40])
        return ConstraintSpec(cid, "ratio", "ratio_stop", {"pct": pct}, f"Keep common stop words (the, a, an, and, of, to, in, is, etc.) to at most {pct}% of your words.")
    if cid == "avg_sentence_words_range":
        lo = rng.choice([8, 10, 12]); hi = lo + rng.choice([4, 6])
        return ConstraintSpec(cid, "ratio", "sent_len", {"lo": lo, "hi": hi}, f"Maintain an average sentence length between {lo} and {hi} words (across at least 2 sentences).")

    if cid == "repeat_phrase_exact":
        ph = rng.choice(REPEAT_PHRASES); n = rng.choice([2, 3])
        return ConstraintSpec(cid, "repeat", "repeat_ph", {"phrase": ph, "n": n}, f"Include the exact phrase \"{ph}\" exactly {n} times.")
    if cid == "no_duplicate_sentences":
        return ConstraintSpec(cid, "repeat", "nodup_sent", {}, "Write at least 3 sentences with zero repeated or duplicate sentences.")
    if cid == "end_phrase":
        ph = rng.choice(END_PHRASES)
        return ConstraintSpec(cid, "repeat", "ending", {"phrase": ph}, f"End your response with the exact phrase \"{ph}\" and add nothing after it.")

    if cid == "sentences_exact":
        n = rng.choice([3, 4, 5, 6])
        return ConstraintSpec(cid, "sentence", "sent_count", {"n": n}, f"Your entire response must contain exactly {n} sentences.")
    if cid == "sentences_range":
        lo = rng.choice([3, 4]); hi = lo + 2
        return ConstraintSpec(cid, "sentence", "sent_count", {"lo": lo, "hi": hi}, f"Use between {lo} and {hi} sentences total.")
    if cid == "sentence_len_max":
        n = rng.choice([12, 15, 18])
        return ConstraintSpec(cid, "sentence", "sent_len", {"n": n}, f"No single sentence may exceed {n} words.")
    if cid == "question_count_exact":
        n = rng.choice([1, 2])
        return ConstraintSpec(cid, "sentence", "punct_q", {"n": n}, f"Include exactly {n} question mark{'s' if n != 1 else ''} ('?') in your response.")

    if cid == "words_range":
        lo = rng.choice([55, 70, 90, 110]); hi = lo + rng.choice([30, 40])
        return ConstraintSpec(cid, "count", "word_len", {"lo": lo, "hi": hi}, f"Your response must be between {lo} and {hi} words long.")
    if cid == "words_max":
        n = rng.choice([55, 70, 85])
        return ConstraintSpec(cid, "count", "word_len", {"n": n}, f"Keep your entire response to at most {n} words (at least 10 words).")
    if cid == "words_min":
        n = rng.choice([85, 110, 130])
        return ConstraintSpec(cid, "count", "word_len", {"n": n}, f"Write at least {n} words.")
    if cid == "paragraphs_exact":
        n = rng.choice([2, 3])
        return ConstraintSpec(cid, "count", "structure", {"n": n}, f"Organize your response into exactly {n} paragraphs separated by the markdown divider `***`.")
    if cid == "bullets_exact":
        n = rng.choice([3, 4, 5])
        return ConstraintSpec(cid, "count", "structure", {"n": n}, f"Include exactly {n} markdown bullet points (each line starting with `- ` or `* `).")
    if cid == "numbered_exact":
        n = rng.choice([3, 4, 5])
        return ConstraintSpec(cid, "count", "structure", {"n": n}, f"Include exactly {n} numbered list items (`1.`, `2.`, ...).")

    if cid == "title_brackets":
        return ConstraintSpec(cid, "format", "title", {}, "Include a title wrapped in double angle brackets, e.g. <<Clear Horizon>>.")
    if cid == "highlights_min":
        n = rng.choice([2, 3])
        return ConstraintSpec(cid, "format", "highlight", {"n": n}, f"Highlight at least {n} short phrases using single asterisks, e.g. *key insight*.")
    if cid == "placeholders_min":
        n = rng.choice([2, 3])
        return ConstraintSpec(cid, "format", "placeholder", {"n": n}, f"Include at least {n} square-bracket placeholders such as [team_name] or [date].")
    if cid == "sections_exact":
        n = rng.choice([2, 3])
        return ConstraintSpec(cid, "format", "structure", {"n": n}, f"Divide your answer into exactly {n} sections, each starting with `SECTION 1`, `SECTION 2`, etc.")
    if cid == "postscript":
        return ConstraintSpec(cid, "format", "ending", {}, "Add a final line starting with `P.S.` followed by a short postscript.")
    if cid == "no_comma":
        return ConstraintSpec(cid, "format", "punct_comma", {}, "Do not use any commas (`,`) anywhere in your response.")
    if cid == "no_exclaim_question":
        return ConstraintSpec(cid, "format", "punct_q", {}, "Do not use any exclamation marks (`!`) or question marks (`?`).")
    if cid == "lowercase":
        return ConstraintSpec(cid, "format", "case", {}, "Write your entire response strictly in lowercase letters (zero capital letters).")
    if cid == "caps_words_min":
        n = rng.choice([3, 4, 5])
        return ConstraintSpec(cid, "format", "case", {"n": n}, f"Include at least {n} words written entirely in ALL CAPS (2+ letters).")
    if cid == "json_format":
        return ConstraintSpec(cid, "format", "whole", {}, "Output ONLY valid JSON (an object or array) with no prose outside it.")

    if cid == "step_tags_exact":
        n = rng.choice([3, 4])
        return ConstraintSpec(cid, "custom", "structure", {"n": n}, f"Label sequential steps using exact tags `[Step 1]` through `[Step {n}]` (and no `[Step {n + 1}]`).")
    if cid == "two_parts_asterisks":
        return ConstraintSpec(cid, "custom", "structure", {}, "Provide two distinct versions separated by exactly six asterisks: `******`.")

    raise KeyError(cid)


def _conflicts(chosen: list[ConstraintSpec], cand: ConstraintSpec) -> bool:
    cids = {c.constraint_id for c in chosen}
    groups = {c.conflict_group for c in chosen}
    if cand.constraint_id in cids or cand.conflict_group in groups:
        return True
    # `json_format` only pairs cleanly with lexical/word-count constraints
    json_safe_groups = {"lexical_forbid", "lexical_kw", "no_letter", "word_len"}
    if "json_format" in cids and cand.conflict_group not in json_safe_groups:
        return True
    if cand.constraint_id == "json_format" and any(c.conflict_group not in json_safe_groups for c in chosen):
        return True
    # `lowercase` conflicts with uppercase-requiring tags/phrases/start words
    lower_bad = {"first_word", "end_phrase", "postscript", "sections_exact", "step_tags_exact", "caps_words_min", "caps_ratio_max"}
    if "lowercase" in cids and cand.constraint_id in lower_bad:
        return True
    if cand.constraint_id == "lowercase" and (cids & lower_bad):
        return True
    # `words_max` conflicts with high `letter_freq_min` or `two_parts_asterisks`
    if "words_max" in cids and cand.constraint_id in {"letter_freq_min", "two_parts_asterisks", "paragraphs_exact"}:
        return True
    if cand.constraint_id == "words_max" and (cids & {"letter_freq_min", "two_parts_asterisks", "paragraphs_exact"}):
        return True
    # `no_letter` conflicts with phrases/words containing that letter
    for c in chosen:
        if c.constraint_id == "no_letter":
            ch = c.params["letter"].lower()
            for v in cand.params.values():
                if isinstance(v, str) and ch in v.lower():
                    return True
        if cand.constraint_id == "no_letter":
            ch = cand.params["letter"].lower()
            for v in c.params.values():
                if isinstance(v, str) and ch in v.lower():
                    return True
    # `no_exclaim_question` conflicts with `question_count_exact` (already same group) and `end_phrase` with `?`
    if cand.constraint_id == "no_exclaim_question" and any("?" in str(c.params) or "!" in str(c.params) for c in chosen):
        return True
    # `no_comma` conflicts with `json_format`
    if cand.constraint_id == "no_comma" and "json_format" in cids:
        return True
    if "no_comma" in cids and cand.constraint_id == "json_format":
        return True
    # `bullets_exact` / `numbered_exact` / `sections_exact` / `title_brackets` can distort exact sentence count
    if "sentences_exact" in cids and cand.constraint_id in {"bullets_exact", "numbered_exact", "sections_exact", "title_brackets", "postscript", "step_tags_exact"}:
        return True
    if cand.constraint_id == "sentences_exact" and (cids & {"bullets_exact", "numbered_exact", "sections_exact", "title_brackets", "postscript", "step_tags_exact"}):
        return True
    return False


def sample_constraint_bundle(rng: random.Random, k: int) -> list[ConstraintSpec]:
    names = [name for name, _ in CONSTRAINT_WEIGHTS]
    weights = [w for _, w in CONSTRAINT_WEIGHTS]
    chosen: list[ConstraintSpec] = []
    for _ in range(80):
        if len(chosen) >= k:
            break
        cid = rng.choices(names, weights=weights, k=1)[0]
        spec = _instantiate(cid, rng)
        if not _conflicts(chosen, spec):
            chosen.append(spec)
    return chosen


def serialize_specs(specs: list[ConstraintSpec]) -> str:
    return json.dumps(
        [
            {
                "constraint_id": s.constraint_id,
                "if_family": s.if_family,
                "conflict_group": s.conflict_group,
                "params": s.params,
                "instruction": s.instruction,
            }
            for s in specs
        ]
    )


def deserialize_specs(raw: str) -> list[ConstraintSpec]:
    return [ConstraintSpec(**item) for item in json.loads(raw)]


def verify_response(response: str, specs: list[ConstraintSpec]) -> tuple[bool, list[str]]:
    if not isinstance(response, str) or not response.strip():
        return False, ["empty_response"]
    failed: list[str] = []
    for s in specs:
        ok = False
        try:
            ok = bool(build_checker(s)(response))
        except Exception:
            ok = False
        if not ok:
            failed.append(s.constraint_id)
    return len(failed) == 0, failed
