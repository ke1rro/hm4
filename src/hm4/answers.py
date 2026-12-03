import re
from fractions import Fraction

INTEGER_PATTERN = re.compile(r"-?(?:0|[1-9]\d*)")
DECIMAL_PATTERN = re.compile(r"-?(?:0|[1-9]\d*)\.\d*[1-9]")
FRACTION_PATTERN = re.compile(r"-?[1-9]\d*/[1-9]\d*")
ANSWER_MARKER_PATTERN = re.compile(r"Відповідь\s*:", re.IGNORECASE)
NUMBER_TOKEN_PATTERN = re.compile(
    r"[-−–]?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|[-−–]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?"
)
LATEX_FRACTION_PATTERN = re.compile(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(\d+)\s*\}")
MARKUP_PATTERN = re.compile(r"\\boxed|\\text|[*$`{}]")
MINUS_SIGNS = str.maketrans({"−": "-", "–": "-"})
GROUP_SEPARATORS = (" ", "\u00a0", "\u202f")


def classify_answer_format(answer: str) -> str:
    """Classify a canonical answer string by its exact representation.

    Fractions count as canonical only in lowest terms with a denominator above one.

    Args:
        answer: Answer string to classify without any normalization.

    Returns:
        One of `integer`, `decimal`, `fraction` or `invalid`.
    """
    if INTEGER_PATTERN.fullmatch(answer):
        return "invalid" if answer == "-0" else "integer"
    if DECIMAL_PATTERN.fullmatch(answer):
        return "decimal"
    if FRACTION_PATTERN.fullmatch(answer):
        numerator, denominator = (int(part) for part in answer.lstrip("-").split("/"))
        is_reduced = Fraction(numerator, denominator).denominator == denominator
        return "fraction" if is_reduced and denominator > 1 else "invalid"
    return "invalid"


def canonicalize_answer(raw_answer: str) -> str | None:
    """Convert one extracted number into the competition canonical string.

    The representation chosen by the model is preserved. Decimal commas become dots,
    digit group separators and decimal trailing zeros are removed, and fractions are
    reduced with exact arithmetic. Decimals are never turned into fractions or back.

    Args:
        raw_answer: Number text such as `1 220`, `3,50`, `−4` or `6/8`.

    Returns:
        The canonical answer, or `None` when the text is not a single number.
    """
    text = raw_answer.translate(MINUS_SIGNS).strip()
    for separator in GROUP_SEPARATORS:
        text = text.replace(separator, "")
    text = text.replace(",", ".")
    sign = "-" if text.startswith("-") else ""
    body = text.removeprefix("-")
    if re.fullmatch(r"\d+", body):
        return _apply_sign(sign, str(int(body)))
    if re.fullmatch(r"\d+\.\d+", body):
        integer_part, fractional_part = body.split(".")
        fractional_part = fractional_part.rstrip("0")
        unsigned = str(int(integer_part)) + (f".{fractional_part}" if fractional_part else "")
        return _apply_sign(sign, unsigned)
    if re.fullmatch(r"\d+/\d+", body):
        numerator, denominator = (int(part) for part in body.split("/"))
        if denominator == 0:
            return None
        value = Fraction(numerator, denominator)
        unsigned = str(value.numerator) if value.denominator == 1 else str(value)
        return _apply_sign(sign, unsigned)
    return None


def _apply_sign(sign: str, unsigned: str) -> str:
    return unsigned if unsigned == "0" else sign + unsigned


def extract_marked_answer(generation: str) -> str | None:
    """Extract the raw number that follows the last `Відповідь:` marker.

    Markdown emphasis, inline math delimiters, `\\boxed` and `\\frac{a}{b}` are
    unwrapped before the first number after the marker is taken. No number is
    guessed from text without the marker.

    Args:
        generation: Full model output text.

    Returns:
        The raw number text, or `None` when the marker or a number is missing.
    """
    markers = list(ANSWER_MARKER_PATTERN.finditer(generation))
    if not markers:
        return None
    tail = generation[markers[-1].end() :]
    tail = LATEX_FRACTION_PATTERN.sub(r"\1/\2", tail)
    tail = MARKUP_PATTERN.sub("", tail)
    match = NUMBER_TOKEN_PATTERN.search(tail)
    return None if match is None else re.sub(r"\s*/\s*", "/", match.group().strip())


def parse_canonical_value(answer: str) -> Fraction | None:
    """Convert a canonical answer to an exact rational value for diagnostics.

    Args:
        answer: Canonical integer, decimal or fraction string.

    Returns:
        The exact value, or `None` when the answer is not canonical.
    """
    return None if classify_answer_format(answer) == "invalid" else Fraction(answer)
