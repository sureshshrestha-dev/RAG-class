import sympy as sp
from llama_index.core.tools import FunctionTool


def simplify_math(expression: str) -> str:
    """Simplify or evaluate a math expression using BODMAS and symbolic algebra.

    Args:
        expression: A math expression string like "2 + 3 * (4 - 1)" or "x**2 + 2*x + 1".

    Returns:
        The simplified expression as a string, or an error description if parsing fails.
    """
    if not expression or not expression.strip():
        return "Error: expression cannot be empty."
    try:
        expr = sp.sympify(expression)
        simplified = sp.simplify(expr)
        return str(simplified)
    except Exception as exc:
        return f"Error simplifying '{expression}': {exc}"


def AddTool(first_digit: int | float, second_digit: int | float) -> int | float:
    """Add two numbers together and return the result."""
    return first_digit + second_digit


def MulTool(first_digit: int | float, second_digit: int | float) -> int | float:
    """Multiply two numbers together and return the result."""
    return first_digit * second_digit


simplify_tool = FunctionTool.from_defaults(fn=simplify_math)
add_tool = FunctionTool.from_defaults(fn=AddTool)
mul_tool = FunctionTool.from_defaults(fn=MulTool)

math_tools = [simplify_tool, add_tool, mul_tool]
