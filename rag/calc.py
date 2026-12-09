"""Run the small Python programs mishka writes for math questions. Standard library only.

The model answers word problems with a ```python block that sets `result`. The code is checked against a whitelist
of syntax (no imports, attributes, dunders or I/O) and then run in a separate, isolated interpreter with a time limit.
"""
import ast
import json
import re
import subprocess
import sys

CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
SAFE_CALLS = {"abs", "round", "min", "max", "sum", "int", "float", "len", "range", "pow", "divmod"}
ALLOWED = (ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.Name, ast.Load, ast.Store, ast.Constant,
           ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.If, ast.For, ast.Call, ast.List,
           ast.Tuple, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.Subscript, ast.Slice)

RUNNER = """
import json, sys
env = {"__builtins__": {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in %r}}
exec(sys.stdin.read(), env)
r = env.get("result")
print(json.dumps(r if isinstance(r, (int, float, str, bool)) or r is None else str(r)))
"""


def extract(reply):
    m = CODE_BLOCK.search(reply)
    return m.group(1) if m else None


def check(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise ValueError(f"not allowed: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("dunder name")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in SAFE_CALLS):
            raise ValueError("call not allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and abs(node.value) > 1e12:
            raise ValueError("number too large")


def run(code, timeout=2.0):
    """Returns the value of `result`, or raises ValueError."""
    check(code)
    try:
        p = subprocess.run([sys.executable, "-I", "-S", "-c", RUNNER % sorted(SAFE_CALLS)], input=code,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError("timed out")
    if p.returncode != 0:
        raise ValueError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "failed")
    return json.loads(p.stdout)


def fmt(value):
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)
