import ast
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from hm4.answers import canonicalize_answer, classify_answer_format, extract_marked_answer

MAX_EXPRESSION_CHARACTERS = 300
MAX_SYNTAX_NODES = 120
MAX_ABSOLUTE_EXPONENT = 64
MAX_RESULT_DIGITS = 60
EXPRESSION_MARKER_PATTERN = re.compile(r"Вираз\s*:\s*(.+)", re.IGNORECASE)
FUNCTION_CALL_PATTERN = re.compile(r"\b(?:gcd|lcm)\s*\(")
LATEX_FRACTION_PATTERN = re.compile(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
SYMBOL_REPLACEMENTS = {
    "\\times": "*",
    "\\cdot": "*",
    "\\div": "/",
    "×": "*",
    "·": "*",
    "∙": "*",
    "÷": "/",
    ":": "/",
    "−": "-",
    "–": "-",
    "^": "**",
    "$": "",
    "`": "",
}
BINARY_OPERATIONS: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.FloorDiv: lambda left, right: Fraction(left // right),
    ast.Mod: lambda left, right: left % right,
}
INTEGER_FUNCTIONS = {"gcd": math.gcd, "lcm": math.lcm}


class ExpressionError(ValueError):
    """Model-written expression rejected by the restricted evaluator.

    Attributes:
        reason: One of `syntax`, `disallowed`, `too_large` or `division_by_zero`.

    Args:
        reason: Rejection category recorded in run outputs.
        message: Human-readable details.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ToolResolution:
    """Final answer of one completion after the exact evaluation of its expression.

    Attributes:
        answer: Canonical final answer, or `None` when no answer can be given.
        model_answer: Canonical answer written by the model after `Відповідь:`.
        expression: Raw expression written by the model after `Вираз:`.
        tool_answer: Exact expression value in the model's representation.
        status: `no_expression`, `invalid_<reason>`, `unrepresentable`, `agrees` or
            `overrides`.
    """

    answer: str | None
    model_answer: str | None
    expression: str | None
    tool_answer: str | None
    status: str


def normalize_expression(expression: str) -> str:
    """Rewrite school notation into Python arithmetic syntax without changing its meaning.

    Everything after the first `=` is dropped, so a result claimed by the model is ignored.
    A comma between digits is read as a decimal comma unless the expression calls `gcd` or
    `lcm`, whose arguments are separated by commas.

    Args:
        expression: Expression text written by the model.

    Returns:
        The expression with `*`, `/`, `**`, `-` and dot decimals.
    """
    text = expression.split("=")[0].strip()
    text = LATEX_FRACTION_PATTERN.sub(r"(\1)/(\2)", text)
    for symbol, replacement in SYMBOL_REPLACEMENTS.items():
        text = text.replace(symbol, replacement)
    if not FUNCTION_CALL_PATTERN.search(text):
        text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    return text.strip().rstrip(".")


def evaluate_expression(expression: str) -> Fraction:
    """Evaluate an arithmetic expression exactly with a restricted syntax-tree interpreter.

    Only numbers, `+ - * / // % **`, unary signs, brackets and the integer functions `gcd`
    and `lcm` are allowed. Names, attributes, other calls and oversized inputs or results
    raise an `ExpressionError` with a rejection reason.

    Args:
        expression: Expression text in school or Python notation.

    Returns:
        The exact rational value.
    """
    source = normalize_expression(expression)
    if not source or len(source) > MAX_EXPRESSION_CHARACTERS:
        raise ExpressionError("too_large", f"Expression length {len(source)} is not allowed")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        raise ExpressionError("syntax", f"Cannot parse {source!r}") from error
    if sum(1 for _ in ast.walk(tree)) > MAX_SYNTAX_NODES:
        raise ExpressionError("too_large", f"Expression {source!r} has too many nodes")
    try:
        return _evaluate_node(tree.body, source)
    except ZeroDivisionError as error:
        raise ExpressionError("division_by_zero", f"Division by zero in {source!r}") from error


def _evaluate_node(node: ast.expr, source: str) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return _check_size(Fraction(node.value))
    if isinstance(node, ast.Constant) and type(node.value) is float:
        segment = ast.get_source_segment(source, node) or repr(node.value)
        literal = segment.replace("_", "").lower()
        _, separator, exponent = literal.partition("e")
        if separator and abs(int(exponent)) > MAX_RESULT_DIGITS:
            raise ExpressionError("too_large", "Scientific notation exponent is too large")
        return _check_size(Fraction(literal))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _evaluate_node(node.operand, source)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return _evaluate_power(
            _evaluate_node(node.left, source), _evaluate_node(node.right, source)
        )
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATIONS:
        operation = BINARY_OPERATIONS[type(node.op)]
        return _check_size(
            operation(_evaluate_node(node.left, source), _evaluate_node(node.right, source))
        )
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in INTEGER_FUNCTIONS
        and not node.keywords
        and node.args
    ):
        arguments = [_evaluate_node(argument, source) for argument in node.args]
        if any(argument.denominator != 1 for argument in arguments):
            raise ExpressionError("disallowed", f"{node.func.id} needs integer arguments")
        function = INTEGER_FUNCTIONS[node.func.id]
        return _check_size(Fraction(function(*(argument.numerator for argument in arguments))))
    raise ExpressionError("disallowed", f"{type(node).__name__} is not allowed")


def _evaluate_power(base: Fraction, exponent: Fraction) -> Fraction:
    if exponent.denominator != 1 or abs(exponent) > MAX_ABSOLUTE_EXPONENT:
        raise ExpressionError("disallowed", f"Exponent {exponent} is not a small integer")
    largest_part = max(abs(base.numerator), base.denominator)
    if len(str(largest_part)) * abs(exponent.numerator) > MAX_RESULT_DIGITS:
        raise ExpressionError("too_large", f"Power {base}**{exponent} is too large")
    return Fraction(base**exponent.numerator)


def _check_size(value: Fraction) -> Fraction:
    if max(len(str(abs(value.numerator))), len(str(value.denominator))) > MAX_RESULT_DIGITS:
        raise ExpressionError("too_large", "Intermediate value has too many digits")
    return value


def render_value(value: Fraction, answer_format: str) -> str | None:
    """Write an exact value as a canonical answer in the requested representation.

    Integral values are always written as integers. A decimal is written only when the value
    has a finite decimal expansion.

    Args:
        value: Exact value.
        answer_format: `integer`, `decimal` or `fraction`.

    Returns:
        The canonical answer, or `None` when the value cannot be written in that format.
    """
    if value.denominator == 1:
        return str(value.numerator)
    if answer_format == "fraction":
        return str(value)
    if answer_format != "decimal":
        return None
    denominator = value.denominator
    twos = fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        return None
    places = max(twos, fives)
    digits = str(abs(value.numerator * 10**places // value.denominator)).rjust(places + 1, "0")
    sign = "-" if value < 0 else ""
    return canonicalize_answer(f"{sign}{digits[:-places]}.{digits[-places:]}")


def extract_tool_expression(generation: str) -> str | None:
    """Return the expression written after the last `Вираз:` marker on its line.

    Args:
        generation: Full model output.

    Returns:
        The raw expression text, or `None` when the marker is missing.
    """
    expressions = EXPRESSION_MARKER_PATTERN.findall(generation)
    return expressions[-1].strip() if expressions else None


def resolve_tool_answer(generation: str) -> ToolResolution:
    """Replace the model's computed answer by the exact value of its own expression.

    The representation is taken from the model's canonical answer. Without a model answer
    only an integral value can be written. If the expression is missing, invalid or not
    representable, the model's answer is kept and the status records why.

    Args:
        generation: Full model output with `Вираз:` and `Відповідь:` lines.

    Returns:
        The resolution with the final answer and its provenance.
    """
    raw_answer = extract_marked_answer(generation)
    model_answer = None if raw_answer is None else canonicalize_answer(raw_answer)
    expression = extract_tool_expression(generation)
    if expression is None:
        return ToolResolution(model_answer, model_answer, None, None, "no_expression")
    try:
        value = evaluate_expression(expression)
    except ExpressionError as error:
        return ToolResolution(
            model_answer, model_answer, expression, None, f"invalid_{error.reason}"
        )
    answer_format = "integer" if model_answer is None else classify_answer_format(model_answer)
    tool_answer = render_value(value, answer_format)
    if tool_answer is None:
        return ToolResolution(model_answer, model_answer, expression, None, "unrepresentable")
    status = "agrees" if tool_answer == model_answer else "overrides"
    return ToolResolution(tool_answer, model_answer, expression, tool_answer, status)
