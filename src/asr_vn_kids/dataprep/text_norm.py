from __future__ import annotations

import re
import unicodedata
from typing import Sequence

# Common Whisper hallucinations on silence / music / noisy kids audio (normalized UPPERCASE)
HALLUCINATION_PHRASES = {
    "THANK YOU",
    "THANKS FOR WATCHING",
    "THANK YOU FOR WATCHING",
    "PLEASE SUBSCRIBE",
    "LIKE AND SUBSCRIBE",
    "SUBTITLES BY",
    "SUBTITLED BY",
    "TRANSCRIBED BY",
    "CAPTIONS BY",
    "AMARA ORG",
    "MBC",
    "MBC NEWS",
    "YOU",
    "BYE",
    "OH",
    "AH",
    "UM",
    "UH",
    "HMM",
    "MUSIC",
    "APPLAUSE",
    "LAUGHTER",
}

HALLUCINATION_SUBSTRINGS = (
    "AMARA ORG",
    "SUBTITLES BY",
    "SUBTITLED BY",
    "CAPTIONING BY",
    "THANK YOU FOR WATCHING",
    "THANKS FOR WATCHING",
    "SUBSCRIBE TO MY CHANNEL",
    "DONT FORGET TO SUBSCRIBE",
    "DON'T FORGET TO SUBSCRIBE",
    "COPYRIGHT",
)

# Canonical multi-word Vietnamese proper nouns so Teacher 1 & Teacher 2 agree
VN_PROPER_NOUN_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bHANOI\b"), "HA NOI"),
    (re.compile(r"\bVIET\s+NAM\b"), "VIETNAM"),
    (re.compile(r"\bDANANG\b"), "DA NANG"),
    (re.compile(r"\bHAIPHONG\b"), "HAI PHONG"),
    (re.compile(r"\bHOCHIMINH\b"), "HO CHI MINH"),
    (re.compile(r"\bSAIGON\b"), "SAI GON"),
    (re.compile(r"\bDALAT\b"), "DA LAT"),
    (re.compile(r"\bNHATRANG\b"), "NHA TRANG"),
    (re.compile(r"\bVUNGTAU\b"), "VUNG TAU"),
    (re.compile(r"\bCANTHO\b"), "CAN THO"),
    (re.compile(r"\bNGHEAN\b"), "NGHE AN"),
    (re.compile(r"\bTHAIBINH\b"), "THAI BINH"),
    (re.compile(r"\bGIALAI\b"), "GIA LAI"),
    (re.compile(r"\bLAMDONG\b"), "LAM DONG"),
    (re.compile(r"\bBACNINH\b"), "BAC NINH"),
    (re.compile(r"\bQUANGNINH\b"), "QUANG NINH"),
    (re.compile(r"\bTHANHHOA\b"), "THANH HOA"),
    (re.compile(r"\bHAIDUONG\b"), "HAI DUONG"),
    (re.compile(r"\bBINHDUONG\b"), "BINH DUONG"),
    (re.compile(r"\bDONGNAI\b"), "DONG NAI"),
    (re.compile(r"\bHOANGMAI\b"), "HOANG MAI"),
    (re.compile(r"\bCAUGIAY\b"), "CAU GIAY"),
    (re.compile(r"\bTHUDUC\b"), "THU DUC"),
]

# Contraction & US/UK spelling normalizations used ONLY when comparing Teacher 1 vs Teacher 2
CONSENSUS_EQUIVALENCES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bI'M\b"), "I AM"),
    (re.compile(r"\bYOU'RE\b"), "YOU ARE"),
    (re.compile(r"\bWE'RE\b"), "WE ARE"),
    (re.compile(r"\bTHEY'RE\b"), "THEY ARE"),
    (re.compile(r"\bIT'S\b"), "IT IS"),
    (re.compile(r"\bTHAT'S\b"), "THAT IS"),
    (re.compile(r"\bWHAT'S\b"), "WHAT IS"),
    (re.compile(r"\bTHERE'S\b"), "THERE IS"),
    (re.compile(r"\bHERE'S\b"), "HERE IS"),
    (re.compile(r"\bHE'S\b"), "HE IS"),
    (re.compile(r"\bSHE'S\b"), "SHE IS"),
    (re.compile(r"\bLET'S\b"), "LET US"),
    (re.compile(r"\bDON'T\b"), "DO NOT"),
    (re.compile(r"\bDOESN'T\b"), "DOES NOT"),
    (re.compile(r"\bDIDN'T\b"), "DID NOT"),
    (re.compile(r"\bCAN'T\b"), "CANNOT"),
    (re.compile(r"\bCAN\s+NOT\b"), "CANNOT"),
    (re.compile(r"\bWON'T\b"), "WILL NOT"),
    (re.compile(r"\bWOULDN'T\b"), "WOULD NOT"),
    (re.compile(r"\bCOULDN'T\b"), "COULD NOT"),
    (re.compile(r"\bSHOULDN'T\b"), "SHOULD NOT"),
    (re.compile(r"\bISN'T\b"), "IS NOT"),
    (re.compile(r"\bAREN'T\b"), "ARE NOT"),
    (re.compile(r"\bWASN'T\b"), "WAS NOT"),
    (re.compile(r"\bWEREN'T\b"), "WERE NOT"),
    (re.compile(r"\bHAVEN'T\b"), "HAVE NOT"),
    (re.compile(r"\bHASN'T\b"), "HAS NOT"),
    (re.compile(r"\bI'VE\b"), "I HAVE"),
    (re.compile(r"\bWE'VE\b"), "WE HAVE"),
    (re.compile(r"\bTHEY'VE\b"), "THEY HAVE"),
    (re.compile(r"\bI'LL\b"), "I WILL"),
    (re.compile(r"\bWE'LL\b"), "WE WILL"),
    (re.compile(r"\bTHEY'LL\b"), "THEY WILL"),
    (re.compile(r"\bI'D\b"), "I WOULD"),
    (re.compile(r"\bFAVOURITE\b"), "FAVORITE"),
    (re.compile(r"\bCOLOUR\b"), "COLOR"),
    (re.compile(r"\bCOLOURS\b"), "COLORS"),
    (re.compile(r"\bMUM\b"), "MOM"),
    (re.compile(r"\bMUMMY\b"), "MOMMY"),
    (re.compile(r"\bOK\b"), "OKAY"),
    (re.compile(r"\bO'CLOCK\b"), "OCLOCK"),
    (re.compile(r"\bA\.M\.?\b"), "AM"),
    (re.compile(r"\bP\.M\.?\b"), "PM"),
    (re.compile(r"\bT-SHIRT\b"), "T SHIRT"),
    (re.compile(r"\bTSHIRT\b"), "T SHIRT"),
]

_ONES = (
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
    "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
    "SEVENTEEN", "EIGHTEEN", "NINETEEN",
)
_TENS = ("", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY")
_ORDINALS = {
    1: "FIRST", 2: "SECOND", 3: "THIRD", 4: "FOURTH", 5: "FIFTH",
    6: "SIXTH", 7: "SEVENTH", 8: "EIGHTH", 9: "NINTH", 10: "TENTH",
    11: "ELEVENTH", 12: "TWELFTH", 13: "THIRTEENTH", 14: "FOURTEENTH",
    15: "FIFTEENTH", 16: "SIXTEENTH", 17: "SEVENTEENTH", 18: "EIGHTEENTH",
    19: "NINETEENTH", 20: "TWENTIETH", 21: "TWENTY FIRST", 22: "TWENTY SECOND",
    23: "TWENTY THIRD", 24: "TWENTY FOURTH", 25: "TWENTY FIFTH", 26: "TWENTY SIXTH",
    27: "TWENTY SEVENTH", 28: "TWENTY EIGHTH", 29: "TWENTY NINTH", 30: "THIRTIETH",
    31: "THIRTY FIRST",
}


def strip_vietnamese_diacritics(text: str) -> str:
    """Strip Vietnamese diacritics to clean ASCII letters, preserving Đ/đ -> D/d."""
    text = text.replace("Đ", "D").replace("đ", "d")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def int_to_english_words(n: int) -> str:
    """Convert non-negative integer (0..999999) to spoken English UPPERCASE words."""
    if n < 0:
        return "MINUS " + int_to_english_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_ONES[hundreds]} HUNDRED"
        return base if rem == 0 else f"{base} {int_to_english_words(rem)}"
    if 1100 <= n <= 2099 and (n % 100) != 0 and (n // 100) != 20:
        # Years like 1998 -> NINETEEN NINETY EIGHT
        hi, lo = divmod(n, 100)
        if lo < 10:
            return f"{int_to_english_words(hi)} OH {_ONES[lo]}"
        return f"{int_to_english_words(hi)} {int_to_english_words(lo)}"
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        base = f"{int_to_english_words(thousands)} THOUSAND"
        return base if rem == 0 else f"{base} {int_to_english_words(rem)}"
    return " ".join(_ONES[int(d)] for d in str(n))


def _replace_numbers_with_words(text: str) -> str:
    # Time like 7:30 -> SEVEN THIRTY, 7:00 -> SEVEN
    def _time_sub(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        if mm == 0:
            return int_to_english_words(hh)
        if mm < 10:
            return f"{int_to_english_words(hh)} OH {int_to_english_words(mm)}"
        return f"{int_to_english_words(hh)} {int_to_english_words(mm)}"

    text = re.sub(r"\b([0-2]?\d):([0-5]\d)\b", _time_sub, text)

    # Ordinals: 1st, 2nd, 3rd, 4th ... 31st
    def _ord_sub(m: re.Match[str]) -> str:
        val = int(m.group(1))
        if val in _ORDINALS:
            return _ORDINALS[val]
        return int_to_english_words(val)

    text = re.sub(r"\b(\d{1,2})(?:ST|ND|RD|TH)\b", _ord_sub, text)

    # Decimals: 8.5 -> EIGHT POINT FIVE
    def _dec_sub(m: re.Match[str]) -> str:
        whole = int(m.group(1))
        frac = " ".join(_ONES[int(d)] for d in m.group(2))
        return f"{int_to_english_words(whole)} POINT {frac}"

    text = re.sub(r"\b(\d+)\.(\d+)\b", _dec_sub, text)

    # Percentages & currency
    text = re.sub(r"\b(\d+)\s*%", lambda m: f"{int_to_english_words(int(m.group(1)))} PERCENT", text)
    text = re.sub(r"\$\s*(\d+)\b", lambda m: f"{int_to_english_words(int(m.group(1)))} DOLLARS", text)

    # Plain integers
    def _int_sub(m: re.Match[str]) -> str:
        raw = m.group(0)
        if len(raw) > 6:
            return " ".join(_ONES[int(d)] for d in raw)
        return int_to_english_words(int(raw))

    text = re.sub(r"\b\d+\b", _int_sub, text)
    return text


def normalize_for_training(text: str, casing: str = "upper") -> str:
    """Normalize ASR transcript to match pretrained icefall English Zipformer 500-BPE vocabulary.

    - Strips Vietnamese diacritics (Hà Nội -> HA NOI, Đà Nẵng -> DA NANG).
    - Expands numbers, times, ordinals, and '&' to spoken English words.
    - Canonicalizes common Vietnamese place-name spacing (Hanoi -> HA NOI).
    - Removes punctuation except intra-word apostrophes (keeps I'M, DON'T, IT'S).
    - Uniform casing: UPPERCASE by default (matching GigaSpeech/LibriSpeech BPE).
    """
    if not text:
        return ""
    s = strip_vietnamese_diacritics(text)
    s = s.upper()
    s = s.replace("&", " AND ")
    s = re.sub(r"\[[^\]]*\]|\([^\)]*\)", " ", s)  # drop [music], (laughter) tags
    s = _replace_numbers_with_words(s)
    # Hyphens between words -> space
    s = re.sub(r"[-–—/]", " ", s)
    # Remove everything except A-Z, apostrophe, space
    s = re.sub(r"[^A-Z'\s]", " ", s)
    # Drop stray apostrophes not surrounded by letters (e.g. 'hello' -> hello)
    s = re.sub(r"(?<![A-Z])'|'(?![A-Z])", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    for pattern, repl in VN_PROPER_NOUN_ALIASES:
        s = pattern.sub(repl, s)
    s = re.sub(r"\s+", " ", s).strip()

    return s if casing == "upper" else s.lower()


def normalize_for_consensus(text: str) -> str:
    """Extra-canonical normalization used solely to compute fair Teacher 1 vs Teacher 2 WER.

    Expands contractions (I'M == I AM) and aligns UK/US spellings (FAVOURITE == FAVORITE)
    so valid segments are not falsely rejected due to formatting differences between teachers.
    """
    s = normalize_for_training(text, casing="upper")
    if not s:
        return ""
    for pattern, repl in CONSENSUS_EQUIVALENCES:
        s = pattern.sub(repl, s)
    s = s.replace("'", " ")
    return re.sub(r"\s+", " ", s).strip()


def compute_word_wer(ref_text: str, hyp_text: str) -> float:
    """Compute word-level WER (Levenshtein edit distance / len(ref_words))."""
    ref = ref_text.split()
    hyp = hyp_text.split()
    if not ref and not hyp:
        return 0.0
    if not ref or not hyp:
        return 1.0

    # Symmetric denominator max(len(ref), len(hyp)) avoids penalizing either teacher unfairly
    # while staying close to standard WER; standard WER uses len(ref). Let's use standard max(len(ref), 1)
    # averaged symmetrically: edit_distance / max(len(ref), len(hyp)) is bounded in [0, 1].
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        r_word = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_word == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    edit_dist = prev[n]
    return round(edit_dist / max(m, n), 4)


def has_excessive_repetition(words: Sequence[str]) -> bool:
    """Detect Whisper looping hallucinations such as 'THE THE THE THE' or repeated bigrams."""
    n = len(words)
    if n >= 4:
        # 4 consecutive identical words
        for i in range(n - 3):
            if words[i] == words[i + 1] == words[i + 2] == words[i + 3]:
                return True
    if n >= 8:
        # 4 consecutive identical bigrams
        for i in range(n - 7):
            bg = (words[i], words[i + 1])
            if (
                (words[i + 2], words[i + 3]) == bg
                and (words[i + 4], words[i + 5]) == bg
                and (words[i + 6], words[i + 7]) == bg
            ):
                return True
    return False


def is_whisper_hallucination(norm_text: str) -> bool:
    """Return True if normalized text matches known Whisper hallucination artifacts."""
    if not norm_text:
        return True
    up = norm_text.upper().strip()
    if up in HALLUCINATION_PHRASES:
        return True
    for sub in HALLUCINATION_SUBSTRINGS:
        if sub in up:
            return True
    words = up.split()
    if has_excessive_repetition(words):
        return True
    return False
