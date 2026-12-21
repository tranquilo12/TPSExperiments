"""Deterministic auto-graders for all 8 public benchmark families in inkling_qa."""

from __future__ import annotations

import ast
import difflib
import json
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any


@dataclass
class GradeResult:
    """Standardized output returned by every deterministic item grader."""

    passed: bool
    score: float
    extracted: str
    detail: str
    checks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- Thinking / Channel Parsing

_CONTROL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def strip_thinking(text: str) -> tuple[str, str]:
    """Return `(answer_text, thinking_text)` by stripping Inkling channels and `<think>` blocks."""
    raw = text or ""
    thinking_parts: list[str] = []

    # 1. Thinking Machines Inkling channel tags:
    #    <|message_model|>[name]<|content_KIND|>body<|end_message|>
    if "<|content_thinking|>" in raw or "<|content_text|>" in raw or "<|message_model|>" in raw:
        answer_parts: list[str] = []
        segs = raw.split("<|message_model|>")
        for idx, seg in enumerate(segs):
            if idx == 0 and "<|content_" not in seg:
                clean0 = _CONTROL_TOKEN_RE.sub("", seg).strip()
                if clean0:
                    answer_parts.append(clean0)
                continue
            body_part = seg
            if "<|end_message|>" in body_part:
                body_part = body_part.split("<|end_message|>", 1)[0]
            if "<|content_thinking|>" in body_part:
                thinking_parts.append(_CONTROL_TOKEN_RE.sub("", body_part.split("<|content_thinking|>", 1)[1]).strip())
            elif "<|content_text|>" in body_part:
                answer_parts.append(_CONTROL_TOKEN_RE.sub("", body_part.split("<|content_text|>", 1)[1]).strip())
            elif "<|content_invoke_tool_json|>" in body_part:
                answer_parts.append(_CONTROL_TOKEN_RE.sub("", body_part.split("<|content_invoke_tool_json|>", 1)[1]).strip())
            elif "<|content_invoke_tool_text|>" in body_part:
                answer_parts.append(_CONTROL_TOKEN_RE.sub("", body_part.split("<|content_invoke_tool_text|>", 1)[1]).strip())
            elif "<|content_" not in body_part:
                clean_b = _CONTROL_TOKEN_RE.sub("", body_part).strip()
                if clean_b:
                    answer_parts.append(clean_b)
        return "\n".join(p for p in answer_parts if p), "\n".join(p for p in thinking_parts if p)

    # 2. Generic <think>...</think>, <|thought|>...<|/thought|>, <|channel>thought\n...<channel|>
    cleaned = raw
    for pat in (
        r"<think>(.*?)</think>",
        r"<\|thought\|>(.*?)<\|/thought\|>",
        r"<\|channel>thought\n(.*?)<channel\|>",
    ):
        for m in re.finditer(pat, cleaned, flags=re.S):
            thinking_parts.append(m.group(1).strip())
        cleaned = re.sub(pat, "", cleaned, flags=re.S)

    # Handle unclosed <think> if max_tokens truncated inside reasoning
    if "<think>" in cleaned:
        before, _, after = cleaned.partition("<think>")
        if before.strip():
            cleaned = before
            thinking_parts.append(after.strip())
        else:
            thinking_parts.append(after.strip())
            cleaned = ""

    cleaned = _CONTROL_TOKEN_RE.sub("", cleaned).strip()
    return cleaned, "\n".join(p for p in thinking_parts if p)


# --------------------------------------------------------------------------- Coding Sandbox (HumanEval+ / MBPP+)

def extract_python_code(response: str) -> str:
    """Extract Python source code from fenced blocks or raw response text."""
    ans, _ = strip_thinking(response)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", ans, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    # Unclosed code fence fallback
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", ans, flags=re.S | re.I)
    if m_open:
        return m_open.group(1).strip()
    return ans.strip()


def _run_python_sandbox(script: str, timeout_sec: int = 8) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True, encoding="utf-8") as tf:
        tf.write(script)
        tf.flush()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", tf.name],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
    if proc.returncode == 0 and "__QA_PASS__" in proc.stdout:
        return True, "ok"
    lines = (proc.stderr or proc.stdout).strip().splitlines()
    return False, (lines[-1] if lines else f"exit={proc.returncode}")[:240]


def grade_coding_humanevalplus(
    response: str, meta: dict[str, Any], *, timeout_sec: int = 8
) -> GradeResult:
    """Execute EvalPlus HumanEval+ assertions against extracted Python code."""
    code = extract_python_code(response)
    entry = str(meta["entry_point"])
    prefix = str(meta.get("prompt_prefix") or "")
    if not re.search(rf"^\s*def\s+{re.escape(entry)}\b", code, flags=re.M) and prefix:
        # Handle completion-only responses by appending to prompt prefix cleanly
        indented = "\n".join(
            ("    " + ln if ln.strip() and not ln.startswith((" ", "\t")) else ln)
            for ln in code.splitlines()
        )
        code = f"{prefix.rstrip()}\n{indented}"
    script = f"{code}\n\n{meta['test']}\ncheck({entry})\nprint('__QA_PASS__')\n"
    ok, detail = _run_python_sandbox(script, timeout_sec=timeout_sec)
    return GradeResult(passed=ok, score=1.0 if ok else 0.0, extracted=entry, detail=detail)


def grade_coding_mbppplus(
    response: str, meta: dict[str, Any], *, timeout_sec: int = 8
) -> GradeResult:
    """Execute EvalPlus MBPP+ assertions and `test_list` against extracted Python code."""
    code = extract_python_code(response)
    entry = str(meta.get("entry_point") or "solution")
    imports = "\n".join(str(x) for x in (meta.get("test_imports") or []))
    test_src = str(meta.get("test") or "")
    test_list = "\n".join(str(x) for x in (meta.get("test_list") or []))
    check_call = f"\ncheck({entry})\n" if ("\ndef check(" in test_src and "\ncheck(" not in test_src) else ""
    script = f"{imports}\n{code}\n\n{test_src}{check_call}\n{test_list}\nprint('__QA_PASS__')\n"
    ok, detail = _run_python_sandbox(script, timeout_sec=timeout_sec)
    return GradeResult(passed=ok, score=1.0 if ok else 0.0, extracted=entry, detail=detail)


# --------------------------------------------------------------------------- Math Grading (MATH-500 / GSM8K)

def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last `\\boxed{...}` supporting arbitrary nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _normalize_math_expr(expr: str) -> str:
    s = (expr or "").strip()
    s = s.replace("$", "").replace(",", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = s.rstrip(". ")
    s = re.sub(r"\s+", "", s)
    return s


def _eval_numeric_math(norm: str) -> float | None:
    """Safely evaluate simple arithmetic / fraction / pi / sqrt math expressions to float."""
    if not norm:
        return None
    s = norm
    # Convert \frac{a}{b} -> ((a)/(b)) iteratively (handles nested braces once)
    for _ in range(4):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        # Also shorthand \frac12
        new_s = re.sub(r"\\frac([0-9])([0-9])", r"((\1)/(\2))", new_s)
        if new_s == s:
            break
        s = new_s
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("^", "**")
    s = re.sub(r"(\d)(pi|sqrt|\()", r"\1*\2", s)
    s = re.sub(r"\)(pi|sqrt|\d|\()", r")*\1", s)
    s = s.replace("\\%", "").replace("%", "")
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    env = {"pi": math.pi, "sqrt": math.sqrt}

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in env:
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _ev(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp):
            left, right = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow) and abs(right) <= 20:
                return left**right
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and len(node.args) == 1
        ):
            return math.sqrt(_ev(node.args[0]))
        raise ValueError("unsupported AST node")

    try:
        val = _ev(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


def _try_fraction(norm: str) -> Fraction | None:
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", norm)
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        den = int(m_frac.group(3))
        if den != 0:
            return sign * Fraction(int(m_frac.group(2)), den)
    if re.fullmatch(r"-?\d+(?:/\d+)?", norm):
        try:
            return Fraction(norm)
        except Exception:
            return None
    if re.fullmatch(r"-?\d+\.\d+", norm):
        try:
            return Fraction(norm)
        except Exception:
            return None
    return None


def extract_math_answer(response: str) -> str:
    """Extract final math answer preferring `FINAL_ANSWER:` and `\\boxed{...}`."""
    ans, _ = strip_thinking(response)
    boxed = _extract_last_boxed(ans)
    m_fa = re.search(r"FINAL_ANSWER\s*:\s*([^\n]+)", ans)
    if m_fa:
        cand = m_fa.group(1).strip()
        cand_box = _extract_last_boxed(cand)
        return cand_box if cand_box is not None else cand
    if boxed is not None:
        return boxed
    m_hash = re.findall(r"####\s*([^\n]+)", ans)
    if m_hash:
        return m_hash[-1].strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+|/\d+)?", ans)
    return nums[-1] if nums else ""


def grade_math(response: str, meta: dict[str, Any]) -> GradeResult:
    """Compare extracted math answer against canonical `meta['answer']`."""
    raw_got = extract_math_answer(response)
    expected_raw = str(meta["answer"])
    got = _normalize_math_expr(raw_got)
    exp = _normalize_math_expr(expected_raw)

    ok = False
    if got and got == exp:
        ok = True
    else:
        fg, fe = _try_fraction(got), _try_fraction(exp)
        if fg is not None and fe is not None:
            ok = fg == fe
        else:
            ng, ne = _eval_numeric_math(got), _eval_numeric_math(exp)
            if ng is not None and ne is not None:
                tol = 1e-6 * max(1.0, abs(ne))
                ok = abs(ng - ne) <= tol

    return GradeResult(
        passed=ok,
        score=1.0 if ok else 0.0,
        extracted=got,
        detail=f"got={got!r} expected={exp!r}",
    )


# --------------------------------------------------------------------------- MCQ Grading (MMLU-Pro / LongBench-v2)

def extract_mcq_letter(response: str, valid_letters: str = "ABCDEFGHIJ") -> str:
    """Extract predicted multiple-choice option letter."""
    ans, _ = strip_thinking(response)
    cls = re.escape(valid_letters)
    patterns = [
        rf"FINAL_ANSWER\s*:\s*\(?([{cls}])\)?(?:\b|[^A-Za-z])",
        rf"\\boxed\{{\s*\(?([{cls}])\)?\s*\}}",
        rf"(?:the\s+)?(?:final\s+)?(?:answer|choice|option)\s*(?:is|:)\s*\**\(?([{cls}])\)?(?:\b|[^A-Za-z])",
    ]
    for pat in patterns:
        matches = re.findall(pat, ans, flags=re.I)
        if matches:
            return matches[-1].upper()
    tail_lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
    for ln in reversed(tail_lines[-3:]):
        m = re.fullmatch(rf"[\(\*\[]*([{cls}])[\)\.\*\]]*", ln.strip(), flags=re.I)
        if m:
            return m.group(1).upper()
    return ""


def grade_mcq(response: str, meta: dict[str, Any]) -> GradeResult:
    """Grade MMLU-Pro (`A-J`) or LongBench-v2 (`A-D`) multiple-choice answers."""
    num_opts = int(meta.get("num_options") or 4)
    letters = "ABCDEFGHIJ"[:max(4, min(10, num_opts))]
    got = extract_mcq_letter(response, valid_letters=letters)
    exp = str(meta["answer"]).strip().upper()
    ok = bool(got) and got == exp
    return GradeResult(
        passed=ok,
        score=1.0 if ok else 0.0,
        extracted=got,
        detail=f"got={got!r} expected={exp!r}",
    )


# --------------------------------------------------------------------------- MRCR Multi-Needle Grading

def grade_mrcr(response: str, meta: dict[str, Any]) -> GradeResult:
    """Grade OpenAI MRCR by verifying required random prefix and SequenceMatcher ratio."""
    ans, _ = strip_thinking(response)
    prefix = str(meta.get("random_string_to_prepend") or "")
    ref_full = str(meta.get("answer") or "")
    if prefix and not ans.startswith(prefix):
        return GradeResult(
            passed=False,
            score=0.0,
            extracted=ans[:48],
            detail=f"missing required prefix {prefix!r}",
        )
    pred_body = ans[len(prefix) :] if prefix else ans
    ref_body = ref_full[len(prefix) :] if (prefix and ref_full.startswith(prefix)) else ref_full
    ratio = difflib.SequenceMatcher(None, pred_body.strip(), ref_body.strip()).ratio()
    passed = ratio >= 0.85
    return GradeResult(
        passed=passed,
        score=round(ratio, 6),
        extracted=f"{prefix[:12]}... (sim={ratio:.4f})",
        detail=f"prefix_ok=True sim={ratio:.4f}",
    )


# --------------------------------------------------------------------------- IFEval (All 25 Instruction Verifiers)

_SCRIPT_LANGS: dict[str, tuple[int, int]] = {
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
    "gu": (0x0A80, 0x0AFF),  # Gujarati
    "te": (0x0C00, 0x0C7F),  # Telugu
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "bn": (0x0980, 0x09FF),  # Bengali
    "th": (0x0E00, 0x0E7F),  # Thai
    "ko": (0xAC00, 0xD7AF),  # Hangul syllables
}

_DEVANAGARI_LANGS = {"hi", "mr", "ne"}
_ARABIC_SCRIPT_LANGS = {"ar", "fa", "ur"}
_CYRILLIC_LANGS = {"ru", "bg"}

_LATIN_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "and", "is", "are", "of", "to", "in", "for", "with", "that", "this"},
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "für", "nicht", "mit", "auf", "ich"},
    "it": {"il", "la", "che", "di", "per", "una", "con", "non", "sono", "dei", "delle", "questo"},
    "pt": {"que", "não", "para", "com", "uma", "por", "mais", "como", "dos", "das", "isso", "são"},
    "fi": {"ja", "on", "ei", "oli", "kun", "että", "mutta", "ole", "hän", "kuin", "tai", "vain"},
    "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "au", "lakini", "kuwa", "kwamba", "za", "vya"},
    "vi": {"là", "và", "của", "trong", "cho", "một", "những", "được", "không", "có", "với", "này"},
}


def _check_response_language(text: str, lang: str) -> bool:
    s = text.strip()
    if not s:
        return False
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return False

    def _frac_range(lo: int, hi: int) -> float:
        return sum(1 for ch in letters if lo <= ord(ch) <= hi) / len(letters)

    if lang in _SCRIPT_LANGS:
        lo, hi = _SCRIPT_LANGS[lang]
        return _frac_range(lo, hi) >= 0.40
    if lang in _DEVANAGARI_LANGS:
        return _frac_range(0x0900, 0x097F) >= 0.40
    if lang in _ARABIC_SCRIPT_LANGS:
        return _frac_range(0x0600, 0x06FF) >= 0.40
    if lang in _CYRILLIC_LANGS:
        return _frac_range(0x0400, 0x04FF) >= 0.40

    # Latin script disambiguation via distinctive diacritics & stopword frequencies
    latin_frac = sum(1 for ch in letters if ord(ch) < 0x0250 or 0x1E00 <= ord(ch) <= 0x1EFF) / len(letters)
    if latin_frac < 0.50:
        return False
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", s)]
    if not words:
        return False
    if lang == "vi" and any(0x1EA0 <= ord(ch) <= 0x1EFF for ch in s):
        return True
    scores = {
        code: sum(1 for w in words if w in sw)
        for code, sw in _LATIN_STOPWORDS.items()
    }
    target_hits = scores.get(lang, 0)
    if lang == "en":
        return target_hits >= scores.get("de", 0) and target_hits >= scores.get("it", 0)
    return target_hits >= 1 and target_hits >= scores.get("en", 0) * 0.4


def _rel_cmp(count: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "at least":
        return count >= target
    if rel == "less than":
        return count < target
    return count == target


def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    if not parts and text.strip():
        return [text.strip()]
    return parts


def check_ifeval_instruction(text: str, iid: str, kw: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate a single google/IFEval instruction verifier cleanly using stdlib."""
    words = re.findall(r"\b\w+\b", text)
    if iid == "punctuation:no_comma":
        ok = "," not in text
        return ok, "no_comma" if ok else "comma_found"

    if iid == "length_constraints:number_words":
        n = len(words)
        ok = _rel_cmp(n, int(kw["num_words"]), str(kw.get("relation", "at least")))
        return ok, f"words={n} vs {kw.get('relation')} {kw['num_words']}"

    if iid == "length_constraints:number_sentences":
        n = len(_split_sentences(text))
        ok = _rel_cmp(n, int(kw["num_sentences"]), str(kw.get("relation", "at least")))
        return ok, f"sents={n} vs {kw.get('relation')} {kw['num_sentences']}"

    if iid == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\s*\*{3}\s*", text.strip()) if p.strip()]
        n = len(paras)
        exp_n = int(kw["num_paragraphs"])
        return n == exp_n, f"paragraphs={n} vs {exp_n}"

    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        exp_n = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        first_w = str(kw["first_word"]).strip().lower()
        if len(paras) != exp_n or nth < 1 or nth > len(paras):
            return False, f"paragraphs={len(paras)} vs {exp_n}"
        p_words = re.findall(r"\b\w+\b", paras[nth - 1])
        got_first = p_words[0].lower() if p_words else ""
        return got_first == first_w, f"p{nth}_first={got_first!r} vs {first_w!r}"

    if iid == "keywords:existence":
        missing = [w for w in kw["keywords"] if not re.search(re.escape(str(w)), text, flags=re.I)]
        return not missing, "ok" if not missing else f"missing={missing}"

    if iid == "keywords:forbidden_words":
        found = []
        for w in kw["forbidden_words"]:
            ws = str(w)
            pat = rf"\b{re.escape(ws)}\b" if re.match(r"^\w+$", ws) else re.escape(ws)
            if re.search(pat, text, flags=re.I):
                found.append(ws)
        return not found, "ok" if not found else f"forbidden={found}"

    if iid == "keywords:frequency":
        word = str(kw["keyword"])
        pat = rf"\b{re.escape(word)}\b" if re.match(r"^\w+$", word) else re.escape(word)
        cnt = len(re.findall(pat, text, flags=re.I))
        ok = _rel_cmp(cnt, int(kw["frequency"]), str(kw.get("relation", "at least")))
        return ok, f"kw_cnt={cnt} vs {kw.get('relation')} {kw['frequency']}"

    if iid == "keywords:letter_frequency":
        letter = str(kw["letter"]).lower()
        cnt = text.lower().count(letter)
        ok = _rel_cmp(cnt, int(kw["let_frequency"]), str(kw.get("let_relation", "at least")))
        return ok, f"letter_cnt={cnt} vs {kw.get('let_relation')} {kw['let_frequency']}"

    if iid == "change_case:english_capital":
        has_alpha = any(c.isalpha() for c in text)
        ok = has_alpha and text == text.upper() and not any("a" <= c <= "z" for c in text)
        return ok, "all_caps" if ok else "lowercase_present"

    if iid == "change_case:english_lowercase":
        has_alpha = any(c.isalpha() for c in text)
        ok = has_alpha and text == text.lower() and not any("A" <= c <= "Z" for c in text)
        return ok, "all_lower" if ok else "uppercase_present"

    if iid == "change_case:capital_word_frequency":
        caps = [w for w in words if any(c.isalpha() for c in w) and w.isupper()]
        cnt = len(caps)
        ok = _rel_cmp(cnt, int(kw["capital_frequency"]), str(kw.get("capital_relation", "at least")))
        return ok, f"cap_words={cnt} vs {kw.get('capital_relation')} {kw['capital_frequency']}"

    if iid == "detectable_format:number_highlighted_sections":
        spans = re.findall(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*", text)
        n = len(spans)
        exp_n = int(kw["num_highlights"])
        return n >= exp_n, f"highlights={n} >= {exp_n}"

    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:\*\s+[^*\n].*|-\s+[^-\n].*)$", text, flags=re.M)
        n = len(bullets)
        exp_n = int(kw["num_bullets"])
        return n == exp_n, f"bullets={n} == {exp_n}"

    if iid == "detectable_format:json_format":
        cleaned = text.strip()
        m = re.search(r"```(?:json)?\s*\n(.*?)```", cleaned, flags=re.S | re.I)
        if m:
            cleaned = m.group(1).strip()
        try:
            json.loads(cleaned)
            return True, "valid_json"
        except Exception as e:
            return False, f"json_error: {str(e)[:80]}"

    if iid == "detectable_format:title":
        ok = bool(re.search(r"<<[^\n<>]+>>", text))
        return ok, "title_found" if ok else "missing_<<title>>"

    if iid == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or kw.get("section_splitter") or "SECTION").strip()
        sections = re.findall(rf"\b{re.escape(splitter)}\s+\d+", text)
        n = len(sections)
        exp_n = int(kw["num_sections"])
        return n >= exp_n, f"sections={n} >= {exp_n}"

    if iid == "detectable_format:constrained_response":
        allowed = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        ok = any(phrase in text for phrase in allowed)
        return ok, "constrained_ok" if ok else "missing_constrained_phrase"

    if iid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        letters_only = "".join(c for c in marker if c.isalpha())
        pat = r"\s*\.\s*".join(re.escape(c) for c in letters_only) + r"\.?" if letters_only else re.escape(marker)
        ok = bool(re.search(pat, text, flags=re.I))
        return ok, "postscript_ok" if ok else f"missing_{marker}"

    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", text)
        n = len(phs)
        exp_n = int(kw["num_placeholders"])
        return n >= exp_n, f"placeholders={n} >= {exp_n}"

    if iid == "startend:quotation":
        s = text.strip()
        ok = len(s) >= 2 and s[0] == '"' and s[-1] == '"'
        return ok, "quoted" if ok else "not_wrapped_in_quotes"

    if iid == "startend:end_checker":
        phrase = str(kw["end_phrase"]).strip().rstrip("\"'`”’").lower()
        tail = text.strip().rstrip("\"'`”’").lower()
        ok = tail.endswith(phrase) or text.strip().lower().endswith(str(kw["end_phrase"]).strip().lower())
        return ok, "end_ok" if ok else f"missing_end_phrase"

    if iid == "combination:repeat_prompt":
        target = str(kw["prompt_to_repeat"]).strip().lower()
        ok = text.strip().lower().startswith(target)
        return ok, "repeat_ok" if ok else "prompt_not_repeated"

    if iid == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        ok = len(parts) == 2 and parts[0].lower() != parts[1].lower()
        return ok, f"responses={len(parts)}"

    if iid == "language:response_language":
        lang = str(kw["language"]).strip().lower()
        ok = _check_response_language(text, lang)
        return ok, f"lang={lang} ok={ok}"

    return False, f"unhandled_instruction:{iid}"


def grade_ifeval(response: str, meta: dict[str, Any]) -> GradeResult:
    """Grade all IFEval constraints for an item, returning strict pass & fraction satisfied."""
    ans, _ = strip_thinking(response)
    inst_ids = list(meta.get("instruction_id_list") or [])
    kwargs_list = list(meta.get("kwargs") or [])
    checks: list[dict[str, Any]] = []
    for iid, kw in zip(inst_ids, kwargs_list):
        ok, info = check_ifeval_instruction(ans, str(iid), kw or {})
        checks.append({"instruction_id": iid, "passed": ok, "detail": info})
    n_ok = sum(1 for c in checks if c["passed"])
    strict_pass = bool(checks) and (n_ok == len(checks))
    frac = n_ok / max(len(checks), 1)
    failed = [c["instruction_id"] for c in checks if not c["passed"]]
    return GradeResult(
        passed=strict_pass,
        score=round(frac, 4),
        extracted=f"{n_ok}/{len(checks)}",
        detail="ok" if strict_pass else f"failed={failed}",
        checks=checks,
    )


# --------------------------------------------------------------------------- Unified Dispatcher

def grade_item(item: dict[str, Any], response_text: str) -> GradeResult:
    """Dispatch `item` to its matching deterministic grader."""
    kind = str(item.get("grader") or "")
    meta = dict(item.get("meta") or {})
    if kind == "humanevalplus":
        return grade_coding_humanevalplus(response_text, meta)
    if kind == "mbppplus":
        return grade_coding_mbppplus(response_text, meta)
    if kind == "math":
        return grade_math(response_text, meta)
    if kind == "mcq":
        return grade_mcq(response_text, meta)
    if kind == "ifeval":
        return grade_ifeval(response_text, meta)
    if kind == "mrcr":
        return grade_mrcr(response_text, meta)
    raise ValueError(f"Unsupported grader kind {kind!r} for item {item.get('item_id')}")
