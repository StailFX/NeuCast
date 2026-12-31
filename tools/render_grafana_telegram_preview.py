#!/usr/bin/env python3
"""Validate NeuCast Grafana 13.3.2 Telegram alerting configs and preview rendered HTML."""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import sys
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal CI envs without PyYAML
    yaml = None

REPO_ROOT = Path(__file__).resolve().parents[1]
ALERTING_DIR = REPO_ROOT / "deploy" / "grafana" / "alerting"
DEFAULT_TEMPLATES_PATH = ALERTING_DIR / "neucast-telegram-templates.yaml"
DEFAULT_CONTACT_POINT_PATH = ALERTING_DIR / "neucast-telegram-contact-point.template.json"
DEFAULT_RULES_PATH = ALERTING_DIR / "neucast-tokyo-rules.json"
DEFAULT_GRAFANA_ROOT_URL = "https://grafana.neucast.local"
TELEGRAM_MAX_MESSAGE_LEN = 4096
ALLOWED_TELEGRAM_TAGS = frozenset(
    {"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre", "a", "blockquote"}
)
TEMPLATE_CALL_RE = re.compile(r'^\{\{\s*template\s+"([^"]+)"\s+\.\s*\}\}$')


class TemplateSyntaxError(ValueError):
    """Raised when a Go text/template has invalid or unbalanced syntax."""


class TelegramHTMLValidationError(ValueError):
    """Raised when rendered Telegram HTML violates Telegram Bot API HTML rules."""


@dataclass
class _Token:
    kind: str  # "text" | "action"
    value: str
    trim_left: bool = False
    trim_right: bool = False


@dataclass
class _Node:
    kind: str
    value: Any = None
    body: list[_Node] = field(default_factory=list)
    else_body: list[_Node] = field(default_factory=list)


def _go_html_escape(value: Any) -> str:
    """Escape HTML identically to Go's text/template built-in `html` function."""
    text = "" if value is None else str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&#34;")
        .replace("'", "&#39;")
    )


def _tokenize_go_template(source: str) -> list[_Token]:
    """Tokenize a Go text/template string and apply exact {{- / -}} whitespace trims."""
    tokens: list[_Token] = []
    pos = 0
    length = len(source)
    while pos < length:
        start = source.find("{{", pos)
        if start == -1:
            tail = source[pos:]
            if "}}" in tail:
                raise TemplateSyntaxError("Unmatched closing delimiter '}}'")
            if tail:
                tokens.append(_Token("text", tail))
            break
        if start > pos:
            chunk = source[pos:start]
            if "}}" in chunk:
                raise TemplateSyntaxError("Unmatched closing delimiter '}}'")
            tokens.append(_Token("text", chunk))
        end = source.find("}}", start + 2)
        if end == -1:
            raise TemplateSyntaxError(f"Unclosed '{{{{' at offset {start}")
        inner = source[start + 2 : end]
        if "{{" in inner:
            raise TemplateSyntaxError(f"Nested '{{{{' inside action at offset {start}")
        trim_left = inner.startswith("-") and (len(inner) == 1 or inner[1].isspace())
        trim_right = inner.endswith("-") and (len(inner) == 1 or inner[-2].isspace())
        if trim_left:
            inner = inner[1:]
        if trim_right:
            inner = inner[:-1]
        expr = inner.strip()
        if not expr:
            raise TemplateSyntaxError(f"Empty template action at offset {start}")
        tokens.append(_Token("action", expr, trim_left=trim_left, trim_right=trim_right))
        pos = end + 2

    # Apply Go text/template whitespace trimming rules on adjacent literal text tokens.
    for idx, tok in enumerate(tokens):
        if tok.kind != "action":
            continue
        if tok.trim_left and idx > 0 and tokens[idx - 1].kind == "text":
            tokens[idx - 1].value = tokens[idx - 1].value.rstrip(" \t\r\n")
        if tok.trim_right and idx + 1 < len(tokens) and tokens[idx + 1].kind == "text":
            tokens[idx + 1].value = tokens[idx + 1].value.lstrip(" \t\r\n")
    return tokens


def _parse_block(
    tokens: list[_Token],
    idx: int,
    stop_kinds: set[str],
) -> tuple[list[_Node], int, _Token | None]:
    nodes: list[_Node] = []
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.kind == "text":
            if tok.value:
                nodes.append(_Node("text", tok.value))
            idx += 1
            continue

        expr = tok.value
        if expr == "end":
            if "end" not in stop_kinds:
                raise TemplateSyntaxError("Unexpected {{ end }} without matching opening block")
            return nodes, idx + 1, tok

        if expr == "else" or expr.startswith("else "):
            if "else" not in stop_kinds:
                raise TemplateSyntaxError(f"Unexpected {{{{ {expr} }}}} outside if/range/with block")
            return nodes, idx + 1, tok

        if expr.startswith("define "):
            match = re.fullmatch(r'define\s+"([^"]+)"', expr)
            if not match:
                raise TemplateSyntaxError(f"Invalid define header: {expr!r}")
            body, idx, stopper = _parse_block(tokens, idx + 1, {"end"})
            if stopper is None or stopper.value != "end":
                raise TemplateSyntaxError(f"Unclosed define block {match.group(1)!r}")
            nodes.append(_Node("define", match.group(1), body=body))
            continue

        if expr.startswith("if "):
            cond_expr = expr[3:].strip()
            body, idx, stopper = _parse_block(tokens, idx + 1, {"else", "end"})
            if stopper is None:
                raise TemplateSyntaxError(f"Unclosed if block: {expr!r}")
            node = _Node("if", cond_expr, body=body)
            curr = node
            while stopper.value != "end":
                if stopper.value == "else":
                    else_body, idx, stopper = _parse_block(tokens, idx, {"end"})
                    if stopper is None or stopper.value != "end":
                        raise TemplateSyntaxError("Unclosed else block")
                    curr.else_body = else_body
                elif stopper.value.startswith("else if "):
                    nested_cond = stopper.value[8:].strip()
                    nested_body, idx, stopper = _parse_block(tokens, idx, {"else", "end"})
                    if stopper is None:
                        raise TemplateSyntaxError(f"Unclosed else if block: {nested_cond!r}")
                    nested = _Node("if", nested_cond, body=nested_body)
                    curr.else_body = [nested]
                    curr = nested
                else:
                    raise TemplateSyntaxError(f"Unsupported else clause: {stopper.value!r}")
            nodes.append(node)
            continue

        if expr.startswith("range "):
            range_expr = expr[6:].strip()
            body, idx, stopper = _parse_block(tokens, idx + 1, {"else", "end"})
            if stopper is None:
                raise TemplateSyntaxError(f"Unclosed range block: {expr!r}")
            else_body: list[_Node] = []
            if stopper.value == "else":
                else_body, idx, stopper = _parse_block(tokens, idx, {"end"})
                if stopper is None or stopper.value != "end":
                    raise TemplateSyntaxError("Unclosed range/else block")
            elif stopper.value != "end":
                raise TemplateSyntaxError(f"Unsupported clause in range: {stopper.value!r}")
            nodes.append(_Node("range", range_expr, body=body, else_body=else_body))
            continue

        if expr.startswith("with "):
            with_expr = expr[5:].strip()
            body, idx, stopper = _parse_block(tokens, idx + 1, {"else", "end"})
            if stopper is None:
                raise TemplateSyntaxError(f"Unclosed with block: {expr!r}")
            else_body = []
            if stopper.value == "else":
                else_body, idx, stopper = _parse_block(tokens, idx, {"end"})
                if stopper is None or stopper.value != "end":
                    raise TemplateSyntaxError("Unclosed with/else block")
            elif stopper.value != "end":
                raise TemplateSyntaxError(f"Unsupported clause in with: {stopper.value!r}")
            nodes.append(_Node("with", with_expr, body=body, else_body=else_body))
            continue

        if expr.startswith("template "):
            match = re.fullmatch(r'template\s+"([^"]+)"(?:\s+(.+))?', expr)
            if not match:
                raise TemplateSyntaxError(f"Invalid template invocation: {expr!r}")
            nodes.append(_Node("template", (match.group(1), (match.group(2) or ".").strip())))
            idx += 1
            continue

        nodes.append(_Node("action", expr))
        idx += 1

    if stop_kinds:
        raise TemplateSyntaxError(f"Unexpected end of template; expected one of {sorted(stop_kinds)}")
    return nodes, idx, None


def _parse_go_template(source: str) -> dict[str, list[_Node]]:
    tokens = _tokenize_go_template(source)
    nodes, _, _ = _parse_block(tokens, 0, set())
    defines: dict[str, list[_Node]] = {}
    for node in nodes:
        if node.kind == "define":
            defines[node.value] = node.body
    return defines


def validate_go_template(source: str, expected_define: str = "neucast.telegram.message") -> dict[str, list[_Node]]:
    """Validate Go text/template structural invariants and return parsed define blocks."""
    defines = _parse_go_template(source)
    if expected_define not in defines:
        raise TemplateSyntaxError(
            f"Expected {{{{ define {expected_define!r} }}}} block; found {sorted(defines)}"
        )
    return defines


def _split_pipeline(expr: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote = False
    escape = False
    for ch in expr:
        if in_quote:
            buf.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_quote = False
            continue
        if ch == '"':
            in_quote = True
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise TemplateSyntaxError(f"Unmatched ')' in expression {expr!r}")
            buf.append(ch)
        elif ch == "|" and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if depth != 0 or in_quote:
        raise TemplateSyntaxError(f"Unbalanced parentheses or quotes in expression {expr!r}")
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _tokenize_command(cmd: str) -> list[str]:
    items: list[str] = []
    pos = 0
    length = len(cmd)
    while pos < length:
        while pos < length and cmd[pos].isspace():
            pos += 1
        if pos >= length:
            break
        ch = cmd[pos]
        if ch == '"':
            end = pos + 1
            escape = False
            while end < length:
                if escape:
                    escape = False
                elif cmd[end] == "\\":
                    escape = True
                elif cmd[end] == '"':
                    break
                end += 1
            if end >= length:
                raise TemplateSyntaxError(f"Unterminated string literal in {cmd!r}")
            items.append(cmd[pos : end + 1])
            pos = end + 1
        elif ch == "(":
            depth = 1
            end = pos + 1
            in_quote = False
            escape = False
            while end < length and depth > 0:
                c = cmd[end]
                if in_quote:
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif c == '"':
                        in_quote = False
                else:
                    if c == '"':
                        in_quote = True
                    elif c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                end += 1
            if depth != 0:
                raise TemplateSyntaxError(f"Unclosed '(' in {cmd!r}")
            items.append(cmd[pos:end])
            pos = end
        else:
            end = pos
            while end < length and not cmd[end].isspace():
                end += 1
            items.append(cmd[pos:end])
            pos = end
    return items


def _is_truthy(val: Any) -> bool:
    if val is None or val is False:
        return False
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, (str, list, tuple, dict, set)):
        return len(val) > 0
    return bool(val)


def _lookup_path(obj: Any, parts: list[str]) -> Any:
    curr = obj
    for part in parts:
        if curr is None:
            return ""
        if isinstance(curr, dict):
            curr = curr.get(part, "")
        else:
            curr = getattr(curr, part, "")
    return curr


def _eval_atom(token: str, dot: Any, root: Any, env: dict[str, Any]) -> Any:
    if token.startswith("(") and token.endswith(")"):
        return _eval_pipeline(token[1:-1].strip(), dot, root, env)
    if token.startswith('"') and token.endswith('"'):
        return json.loads(token)
    if token == "true":
        return True
    if token == "false":
        return False
    if re.fullmatch(r"-?\d+", token):
        return int(token)
    if re.fullmatch(r"-?\d+\.\d+", token):
        return float(token)
    if token == ".":
        return dot
    if token == "$":
        return root
    if token.startswith("$."):
        return _lookup_path(root, token[2:].split("."))
    if token.startswith("$"):
        if "." in token:
            var_name, rest = token.split(".", 1)
            return _lookup_path(env.get(var_name, ""), rest.split("."))
        return env.get(token, "")
    if token.startswith("."):
        return _lookup_path(dot, token[1:].split("."))
    raise TemplateSyntaxError(f"Unsupported template token: {token!r}")


_FUNCTIONS = frozenset(
    {
        "eq",
        "ne",
        "gt",
        "lt",
        "ge",
        "le",
        "len",
        "slice",
        "reReplaceAll",
        "and",
        "or",
        "not",
        "index",
        "html",
    }
)


def _go_repl_to_python(repl: str) -> str:
    """Convert Go regexp ReplaceAllString replacement syntax ($1, $2, $$) to Python re.sub."""
    out: list[str] = []
    pos = 0
    length = len(repl)
    while pos < length:
        if repl[pos] == "$" and pos + 1 < length:
            nxt = repl[pos + 1]
            if nxt == "$":
                out.append("$")
                pos += 2
                continue
            if nxt.isdigit():
                end = pos + 1
                while end < length and repl[end].isdigit():
                    end += 1
                out.append(rf"\g<{repl[pos + 1 : end]}>")
                pos = end
                continue
        if repl[pos] == "\\":
            out.append("\\\\")
        else:
            out.append(repl[pos])
        pos += 1
    return "".join(out)


def _call_func(name: str, args: list[Any]) -> Any:
    if name == "len":
        if not args or args[0] is None:
            return 0
        if isinstance(args[0], str):
            # Go's built-in len(string) counts UTF-8 bytes; matching that keeps bounds conservative.
            return len(args[0].encode("utf-8"))
        return len(args[0])
    if name == "slice":
        seq = args[0]
        if len(args) == 1:
            return seq[:]
        if len(args) == 2:
            return seq[int(args[1]) :]
        if len(args) == 3:
            return seq[int(args[1]) : int(args[2])]
        raise TemplateSyntaxError(f"slice expects 1..3 arguments, got {len(args)}")
    if name == "reReplaceAll":
        if len(args) != 3:
            raise TemplateSyntaxError(f"reReplaceAll expects 3 arguments, got {len(args)}")
        pattern, repl, text = str(args[0]), str(args[1]), "" if args[2] is None else str(args[2])
        return re.sub(pattern, _go_repl_to_python(repl), text)
    if name == "not":
        return not _is_truthy(args[0])
    if name == "eq":
        return any(args[0] == other for other in args[1:])
    if name == "ne":
        return args[0] != args[1]
    if name == "gt":
        return args[0] > args[1]
    if name == "lt":
        return args[0] < args[1]
    if name == "ge":
        return args[0] >= args[1]
    if name == "le":
        return args[0] <= args[1]
    if name == "and":
        result: Any = True
        for item in args:
            result = item
            if not _is_truthy(item):
                return item
        return result
    if name == "or":
        result = False
        for item in args:
            result = item
            if _is_truthy(item):
                return item
        return result
    if name == "index":
        curr = args[0]
        for key in args[1:]:
            if isinstance(curr, dict):
                curr = curr.get(key, "")
            elif isinstance(curr, (list, tuple)) and isinstance(key, int):
                curr = curr[key]
            else:
                curr = ""
        return curr
    if name == "html":
        return _go_html_escape("".join("" if a is None else str(a) for a in args))
    raise TemplateSyntaxError(f"Unsupported template function: {name!r}")


def _eval_pipeline(
    expr: str,
    dot: Any,
    root: Any,
    env: dict[str, Any],
) -> Any:
    stages = _split_pipeline(expr)
    piped: Any = None
    has_pipe = False
    for stage in stages:
        tokens = _tokenize_command(stage)
        if not tokens:
            continue
        head = tokens[0]
        if head in _FUNCTIONS:
            args = [_eval_atom(t, dot, root, env) for t in tokens[1:]]
            if has_pipe:
                args.append(piped)
            piped = _call_func(head, args)
        else:
            if len(tokens) != 1 or has_pipe:
                raise TemplateSyntaxError(f"Invalid pipeline stage: {stage!r}")
            piped = _eval_atom(head, dot, root, env)
        has_pipe = True
    return piped


def _render_nodes(
    nodes: list[_Node],
    dot: Any,
    root: Any,
    env: dict[str, Any],
    defines: dict[str, list[_Node]],
) -> str:
    out: list[str] = []
    for node in nodes:
        if node.kind == "text":
            out.append(node.value)
        elif node.kind == "template":
            tmpl_name, arg_expr = node.value
            if tmpl_name not in defines:
                raise TemplateSyntaxError(f"Undefined template invocation: {tmpl_name!r}")
            arg_val = _eval_pipeline(arg_expr, dot, root, env)
            out.append(_render_nodes(defines[tmpl_name], arg_val, arg_val, {}, defines))
        elif node.kind == "action":
            expr = node.value
            assign = re.match(r"^(\$[A-Za-z_][A-Za-z0-9_]*)\s*(:=|=)\s*(.+)$", expr)
            if assign:
                var_name, _op, rhs = assign.group(1), assign.group(2), assign.group(3)
                env[var_name] = _eval_pipeline(rhs, dot, root, env)
            else:
                val = _eval_pipeline(expr, dot, root, env)
                out.append("" if val is None else str(val))
        elif node.kind == "if":
            cond = _eval_pipeline(node.value, dot, root, env)
            branch = node.body if _is_truthy(cond) else node.else_body
            out.append(_render_nodes(branch, dot, root, env, defines))
        elif node.kind == "with":
            val = _eval_pipeline(node.value, dot, root, env)
            if _is_truthy(val):
                out.append(_render_nodes(node.body, val, root, env, defines))
            else:
                out.append(_render_nodes(node.else_body, dot, root, env, defines))
        elif node.kind == "range":
            items = _eval_pipeline(node.value, dot, root, env)
            if items:
                for item in items:
                    out.append(_render_nodes(node.body, item, root, env, defines))
            else:
                out.append(_render_nodes(node.else_body, dot, root, env, defines))
        else:
            raise TemplateSyntaxError(f"Unsupported AST node kind: {node.kind!r}")
    return "".join(out)


def render_go_template(
    source: str,
    data: dict[str, Any],
    define_name: str = "neucast.telegram.message",
) -> str:
    """Validate and execute a Grafana Go text/template against a notification payload."""
    defines = validate_go_template(source, expected_define=define_name)
    return _render_nodes(defines[define_name], data, data, {}, defines)


class _TelegramHTMLChecker(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in ALLOWED_TELEGRAM_TAGS:
            raise TelegramHTMLValidationError(f"Unsupported Telegram HTML tag <{tag}>")
        if tag == "a":
            attr_dict = dict(attrs)
            href = attr_dict.get("href")
            if not href:
                raise TelegramHTMLValidationError("<a> tag is missing a non-empty href attribute")
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            raise TelegramHTMLValidationError(
                f"Mismatched closing tag </{tag}> (open stack: {self.stack})"
            )
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if "<" in data or ">" in data:
            raise TelegramHTMLValidationError(f"Unescaped angle bracket in text: {data!r}")


def validate_telegram_html(message: str) -> None:
    """Ensure rendered Telegram message is valid Telegram HTML and within length limits."""
    if not message.strip():
        raise TelegramHTMLValidationError("Rendered Telegram message is empty")
    if len(message) > TELEGRAM_MAX_MESSAGE_LEN:
        raise TelegramHTMLValidationError(
            f"Rendered Telegram message exceeds {TELEGRAM_MAX_MESSAGE_LEN} chars ({len(message)})"
        )
    checker = _TelegramHTMLChecker()
    checker.feed(message)
    checker.close()
    if checker.stack:
        raise TelegramHTMLValidationError(f"Unclosed Telegram HTML tag(s): {checker.stack}")
    # Also verify unescaped plain text has no leftover raw template delimiters.
    plain = html_lib.unescape(re.sub(r"<[^>]+>", "", message))
    if "{{" in plain or "}}" in plain:
        raise TelegramHTMLValidationError(f"Unrendered Go template delimiter in output: {plain!r}")


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
        return val[1:-1]
    if val in {"true", "True"}:
        return True
    if val in {"false", "False"}:
        return False
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    return val


def _parse_grafana_templates_yaml(text: str) -> dict[str, Any]:
    """Minimal stdlib parser for Grafana alerting template YAML when PyYAML is absent."""
    lines = text.splitlines()
    result: dict[str, Any] = {}
    templates: list[dict[str, Any]] = []
    in_templates = False
    current: dict[str, Any] | None = None
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            in_templates = False
            current = None
            if ":" not in stripped:
                raise ValueError(f"Invalid top-level YAML line: {line!r}")
            key, rest = stripped.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if key == "templates" and not rest:
                in_templates = True
                result["templates"] = templates
            else:
                result[key] = _parse_yaml_scalar(rest)
            i += 1
            continue
        if not in_templates:
            raise ValueError(f"Unexpected indented YAML line outside templates: {line!r}")
        if stripped.startswith("- "):
            current = {}
            templates.append(current)
            item_body = stripped[2:].strip()
            if item_body:
                key, rest = item_body.split(":", 1)
                current[key.strip()] = _parse_yaml_scalar(rest)
            i += 1
            continue
        if current is None or ":" not in stripped:
            raise ValueError(f"Invalid template entry YAML line: {line!r}")
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if rest in {"|", "|-", "|+"}:
            chomp = rest[1:]
            i += 1
            block_indent: int | None = None
            raw_block: list[str] = []
            while i < n:
                bline = lines[i]
                if not bline.strip():
                    raw_block.append("")
                    i += 1
                    continue
                bindent = len(bline) - len(bline.lstrip(" "))
                if bindent <= indent:
                    break
                if block_indent is None:
                    block_indent = bindent
                raw_block.append(bline[block_indent:] if len(bline) >= block_indent else "")
                i += 1
            trailing_blanks = 0
            while raw_block and raw_block[-1] == "":
                raw_block.pop()
                trailing_blanks += 1
            content = "\n".join(raw_block)
            if chomp == "-":
                pass
            elif chomp == "+":
                content += "\n" * (1 + trailing_blanks)
            elif content or trailing_blanks:
                content += "\n"
            current[key] = content
            continue
        current[key] = _parse_yaml_scalar(rest)
        i += 1
    return result


def load_templates_file(path: Path = DEFAULT_TEMPLATES_PATH) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    data = (
        yaml.safe_load(raw_text)
        if yaml is not None
        else _parse_grafana_templates_yaml(raw_text)
    )
    if not isinstance(data, dict) or data.get("apiVersion") != 1:
        raise ValueError(f"{path}: expected apiVersion: 1 mapping")
    templates = data.get("templates")
    if not isinstance(templates, list) or not templates:
        raise ValueError(f"{path}: expected non-empty 'templates' list")
    for entry in templates:
        if not isinstance(entry, dict) or not entry.get("name") or not entry.get("template"):
            raise ValueError(f"{path}: invalid template entry {entry!r}")
        if entry.get("orgId") != 1:
            raise ValueError(f"{path}: expected orgId: 1 on template {entry.get('name')!r}")
    return data


def load_contact_point_file(path: Path = DEFAULT_CONTACT_POINT_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("apiVersion") != 1:
        raise ValueError(f"{path}: expected apiVersion: 1 object")
    if not isinstance(data.get("contactPoints"), list) or not data["contactPoints"]:
        raise ValueError(f"{path}: expected non-empty 'contactPoints'")
    if not isinstance(data.get("policies"), list) or not data["policies"]:
        raise ValueError(f"{path}: expected non-empty 'policies'")
    return data


def load_rules_file(path: Path = DEFAULT_RULES_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("apiVersion") != 1:
        raise ValueError(f"{path}: expected apiVersion: 1 object")
    groups = data.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"{path}: expected non-empty 'groups'")
    return data


def get_primary_template_source(path: Path = DEFAULT_TEMPLATES_PATH) -> str:
    data = load_templates_file(path)
    return str(data["templates"][0]["template"])


def get_rules_by_uid(path: Path = DEFAULT_RULES_PATH) -> dict[str, dict[str, Any]]:
    data = load_rules_file(path)
    by_uid: dict[str, dict[str, Any]] = {}
    for group in data["groups"]:
        for rule in group.get("rules", []):
            uid = rule["uid"]
            if uid in by_uid:
                raise ValueError(f"Duplicate alert rule UID: {uid!r}")
            by_uid[uid] = rule
    return by_uid


def build_alert_from_rule(
    rule: dict[str, Any],
    *,
    status: str = "firing",
    extra_labels: dict[str, str] | None = None,
    grafana_root_url: str = DEFAULT_GRAFANA_ROOT_URL,
) -> dict[str, Any]:
    """Construct a realistic Grafana Alert object for template previewing."""
    labels = {"alertname": rule["title"], **rule.get("labels", {})}
    if extra_labels:
        labels.update(extra_labels)
    annotations = dict(rule.get("annotations", {}))
    dashboard_uid = annotations.get("__dashboardUid__", "")
    dashboard_url = f"{grafana_root_url.rstrip('/')}/d/{dashboard_uid}" if dashboard_uid else ""
    return {
        "Status": status,
        "Labels": labels,
        "Annotations": annotations,
        "DashboardURL": dashboard_url,
        "PanelURL": "",
        "SilenceURL": f"{grafana_root_url.rstrip('/')}/alerting/silence/new",
    }


def build_notification_payload(
    *,
    firing: list[dict[str, Any]] | None = None,
    resolved: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a Grafana Alerting notification template context matching Grafana 13.3.2."""
    firing_list = list(firing or [])
    resolved_list = list(resolved or [])
    status = "firing" if firing_list else "resolved"

    class _AlertsList(list):
        def __init__(self, items: list[dict[str, Any]]) -> None:
            super().__init__(items)
            self.Firing = firing_list
            self.Resolved = resolved_list

    return {
        "Status": status,
        "Alerts": _AlertsList(firing_list + resolved_list),
    }


def validate_all_provisioning(
    templates_path: Path = DEFAULT_TEMPLATES_PATH,
    contact_point_path: Path = DEFAULT_CONTACT_POINT_PATH,
    rules_path: Path = DEFAULT_RULES_PATH,
) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
    """Validate all provisioning files and cross-file template references."""
    template_source = get_primary_template_source(templates_path)
    defines = validate_go_template(template_source)
    contact_point = load_contact_point_file(contact_point_path)
    receiver = contact_point["contactPoints"][0]["receivers"][0]
    message_ref = receiver.get("settings", {}).get("message", "")
    match = TEMPLATE_CALL_RE.fullmatch(message_ref)
    if not match:
        raise ValueError(f"Contact point settings.message must invoke a template; got {message_ref!r}")
    if match.group(1) not in defines:
        raise ValueError(f"Contact point references undefined template {match.group(1)!r}")
    if receiver.get("settings", {}).get("parse_mode") != "HTML":
        raise ValueError("Contact point settings.parse_mode must be 'HTML'")
    rules_by_uid = get_rules_by_uid(rules_path)
    for uid, rule in rules_by_uid.items():
        ann = rule.get("annotations", {})
        has_dash = "__dashboardUid__" in ann
        has_panel = "__panelId__" in ann
        if has_dash != has_panel:
            raise ValueError(
                f"Rule {uid!r} must pair __dashboardUid__ and __panelId__ (got dash={has_dash}, panel={has_panel})"
            )
        if has_dash:
            if not isinstance(ann["__dashboardUid__"], str) or not ann["__dashboardUid__"].strip():
                raise ValueError(f"Rule {uid!r} has empty __dashboardUid__")
            if not isinstance(ann["__panelId__"], str) or not ann["__panelId__"].strip():
                raise ValueError(f"Rule {uid!r} has empty __panelId__")
    return template_source, contact_point, rules_by_uid


def render_preview_for_rule(
    rule: dict[str, Any],
    template_source: str,
    *,
    state: str = "firing",
    extra_labels: dict[str, str] | None = None,
) -> str:
    """Render and validate Telegram HTML preview for a single rule."""
    alert = build_alert_from_rule(rule, status=state, extra_labels=extra_labels)
    payload = (
        build_notification_payload(firing=[alert])
        if state == "firing"
        else build_notification_payload(resolved=[alert])
    )
    rendered = render_go_template(template_source, payload)
    validate_telegram_html(rendered)
    return rendered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate NeuCast Grafana 13.3.2 Telegram alerting configs and preview HTML."
    )
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES_PATH)
    parser.add_argument("--contact-point", type=Path, default=DEFAULT_CONTACT_POINT_PATH)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--rule", help="Render only this alert rule UID.")
    parser.add_argument("--state", choices=("firing", "resolved", "both"), default="both")
    args = parser.parse_args(argv)

    template_source, _cp, rules_by_uid = validate_all_provisioning(
        args.templates, args.contact_point, args.rules
    )
    print(f"OK: Validated {len(rules_by_uid)} rules, Telegram template, and contact point.\n")

    if args.rule:
        if args.rule not in rules_by_uid:
            print(f"Unknown rule UID: {args.rule}", file=sys.stderr)
            return 2
        rule = rules_by_uid[args.rule]
        states = ("firing", "resolved") if args.state == "both" else (args.state,)
        for st in states:
            print(f"=== {args.rule} ({st.upper()}) ===")
            print(render_preview_for_rule(rule, template_source, state=st))
            print()
        return 0

    samples: list[tuple[str, str, str, dict[str, str] | None]] = [
        ("FIRING (Critical · Legacy Ingest)", "ingest-dead-rule", "firing", None),
        ("FIRING (Critical · V3 Kill Switch)", "v3-risk-kill-switch", "firing", None),
        (
            "FIRING (Warning · With Symbol Label)",
            "tokyo-minute-coverage",
            "firing",
            {"symbol": "BTCUSDT"},
        ),
        ("RESOLVED (Recovery)", "ingest-dead-rule", "resolved", None),
    ]
    for title, uid, state, extra in samples:
        if args.state != "both" and state != args.state:
            continue
        print(f"=== {title} ===")
        print(render_preview_for_rule(rules_by_uid[uid], template_source, state=state, extra_labels=extra))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
