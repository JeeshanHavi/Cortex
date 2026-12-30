"""Safe evaluator for simple arithmetic/math queries — no LLM needed.

Handles things like "what is 45 * 12 + 8", "20 percent of 50",
"square root of 144", "5 squared + 3 cubed". Expressions are parsed with
``ast`` and evaluated against a strict whitelist — no ``eval``.
"""

import ast
import math
import re

_LEAD = re.compile(
    r"^\s*(?:what(?:'s| is| are)?|whats|calculate|compute|solve|"
    r"evaluate|math(?:\s+problem)?|how much is|find)\s+", re.I)

_MATH_WORDS = re.compile(
    r"\b(?:sqrt|square root|squared|cubed|percent|percentage|factorial|"
    r"plus|minus|times|multiplied|divided|divide|power|raised|"
    r"half of|double|triple)\b", re.I)

_PLAIN_EXPR = re.compile(r"^\s*[-+]?\d[\d\s+\-*/().%^]*\d\s*$")


def looks_like_math(user_input):
    """Cheap check: does this query look like a math problem?"""
    q = user_input.strip()
    if not re.search(r"\d", q):
        # word-only forms like "five plus three" aren't handled anyway
        return False
    if _PLAIN_EXPR.match(q):
        return True
    if _MATH_WORDS.search(q) and re.search(r"\d", q):
        return True
    # 'what is 2 + 2' / 'what is 15% of 200' style — question lead +
    # digits joined by an operator or percent-of
    if _LEAD.match(q) and re.search(r"\d\s*[+\-*/^%]\s*\d|"
                                    r"\d\s*%\s*(?:of\s+)?\d|"
                                    r"\b\d+\s*(?:squared|cubed)\b", q):
        return True
    # bare 'N% of M' anywhere
    if re.search(r"\d\s*%\s*(?:of\s+)?\d", q):
        return True
    # series sums — 'add numbers up to 1000', 'sum from 1 to 50'
    if re.search(r"\b(?:add|sum|total)\b", q) and re.search(
            r"\b\d+\b", q) and re.search(
            r"\b(?:upto|up to|from|till|until|natural numbers)\b", q):
        return True
    return False


def _normalize(expr):
    """Translate natural-language math into a Python expression."""
    s = expr.strip().rstrip("?.!")
    s = _LEAD.sub("", s, count=1)
    # 'X percent of Y' -> '(X/100)*Y'  (before bare % is seen as modulo)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:percent|percentage)\s+of\s+",
               r"(\1/100)*", s, flags=re.I)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s+of\s+", r"(\1/100)*", s)
    # 'square root of X' / 'sqrt X' -> 'sqrt(X)'
    s = re.sub(r"\bsquare\s+root\s+of\s+", "sqrt(", s, flags=re.I)
    s = re.sub(r"\bsqrt\s+of\s+", "sqrt(", s, flags=re.I)
    # 'sqrt 16' -> 'sqrt(16)' when not already parenthesised
    s = re.sub(r"\bsqrt\s+(\d)", r"sqrt(\1", s)
    s = re.sub(r"(sqrt\(\d+(?:\.\d+)?)(?=[\s+\-*/)^]|$)", r"\1)", s)
    # powers / repeated factors
    s = re.sub(r"(?<=[\d\)\]])\s+squared\b", "**2", s, flags=re.I)
    s = re.sub(r"(?<=[\d\)\]])\s+cubed\b", "**3", s, flags=re.I)
    s = re.sub(r"(?<=\d)\s+to\s+the\s+power\s+of\s+(\d+)", r"**\1", s,
               flags=re.I)
    s = re.sub(r"(?<=\d)\s+raised\s+to\s+(?:the\s+)?(?:power\s+)?(\d+)",
               r"**\1", s, flags=re.I)
    # multipliers — simple numeric operands only (keeps parens balanced)
    s = re.sub(r"\bhalf\s+of\s+(\d+(?:\.\d+)?)", r"(\1/2)", s, flags=re.I)
    s = re.sub(r"\bdouble\s+(\d+(?:\.\d+)?)", r"(\1*2)", s, flags=re.I)
    s = re.sub(r"\btriple\s+(\d+(?:\.\d+)?)", r"(\1*3)", s, flags=re.I)
    # word operators -> symbols (longest first)
    s = re.sub(r"\bdivided\s+by\b|\bdivide\s+by\b", "/", s, flags=re.I)
    s = re.sub(r"\bmultiplied\s+by\b|\btimes\b", "*", s, flags=re.I)
    s = re.sub(r"\bplus\b", "+", s, flags=re.I)
    s = re.sub(r"\bminus\b", "-", s, flags=re.I)
    s = re.sub(r"\bmodulo\b|\bmod\b", "%", s, flags=re.I)
    s = s.replace("^", "**")
    return s.strip()


_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "round": round,
    "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _ev(node):
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(
                node.value, bool):
            return node.value
        raise ValueError("unsupported constant")
    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"unknown name {node.id!r}")
    if isinstance(node, ast.BinOp):
        left, right = _ev(node.left), _ev(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            return left / right
        if isinstance(op, ast.FloorDiv):
            return left // right
        if isinstance(op, ast.Mod):
            return left % right
        if isinstance(op, ast.Pow):
            return left ** right
        raise ValueError("unsupported operator")
    if isinstance(node, ast.UnaryOp):
        value = _ev(node.operand)
        if isinstance(node.op, ast.USub):
            return -value
        if isinstance(node.op, ast.UAdd):
            return value
        raise ValueError("unsupported unary op")
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and len(node.args) == 1
            and not node.keywords):
        return _FUNCS[node.func.id](_ev(node.args[0]))
    raise ValueError("unsupported expression")


def _series_sum(q):
    """'add numbers up to 1000' -> 500500; 'sum from 1 to 100' -> 5050."""
    m = re.search(r"\bfrom\s+(\d+)\s+(?:to|until|till)\s+(\d+)", q, re.I)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if 0 <= a <= b <= 10_000_000:
            return (a + b) * (b - a + 1) // 2
    m = re.search(r"\b(?:up\s*to|upto|till|until)\s+(\d+)\b", q, re.I)
    if m and re.search(r"\b(?:add|sum|numbers?|natural|integers?|series)\b",
                       q, re.I):
        n = int(m.group(1))
        if 0 <= n <= 10_000_000:
            return n * (n + 1) // 2
    return None


def _fmt(value):
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


def try_solve(user_input):
    """Return 'query = result' for a math query, or None."""
    if not looks_like_math(user_input):
        return None
    s = _series_sum(user_input.strip().lower())
    if s is not None:
        lhs = re.sub(r"\s+", " ", user_input.strip().rstrip("?.!"))
        return f"{lhs} = {s}"
    expr = _normalize(user_input)
    # leftover letters that aren't whitelisted names -> not safe math
    if not re.fullmatch(r"[\d\s+\-*/().%^a-z]*", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        result = _ev(tree)
    except Exception:
        return None
    if not isinstance(result, (int, float)) or isinstance(result, bool):
        return None
    try:
        if abs(result) > 1e15 or (isinstance(result, float)
                                  and math.isnan(result)):
            return None
    except OverflowError:
        return None
    lhs = re.sub(r"\s+", " ", _LEAD.sub("", user_input.strip())
                 .rstrip("?.!"))
    return f"{lhs} = {_fmt(result)}"
