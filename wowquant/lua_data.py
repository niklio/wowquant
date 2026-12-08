"""Parse Lua *data*, never execute Lua. Supports Blizzard SavedVariables tables.

All tables become dicts; array indices are 1-based. Reject expressions, calls,
functions and trailing garbage, so a damaged or malicious file fails closed.
"""
import re
from pathlib import Path

TOKEN = re.compile(
    r'(?P<space>\s+)|(?P<comment>--\[\[.*?\]\]|--[^\n]*)|'
    r'(?P<string>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|'
    r'(?P<number>-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|'
    r'(?P<ident>[A-Za-z_][A-Za-z_0-9]*)|(?P<punct>[{}\[\],;=])', re.S)

def unquote(value):
    s = value[1:-1]
    def sub(m):
        t = m.group(1)
        if t.isdigit():
            n = int(t)
            if n > 255:
                raise ValueError("Invalid Lua byte escape")
            return chr(n)
        return {"n": "\n", "r": "\r", "t": "\t", "a": "\a", "b": "\b",
                "f": "\f", "v": "\v", "\n": "\n"}.get(t, t)
    return re.sub(r'\\(\d{1,3}|.)', sub, s, flags=re.S)

class Parser:
    def __init__(self, source):
        self.tokens = []
        pos = 0
        for m in TOKEN.finditer(source):
            if m.start() != pos:
                raise ValueError(f"Unsupported Lua data at offset {pos}")
            pos = m.end()
            if m.lastgroup not in ("space", "comment"):
                self.tokens.append((m.lastgroup, m.group()))
        if pos != len(source):
            raise ValueError(f"Trailing invalid Lua at {pos}")
        self.i = 0

    def peek(self, offset=0):
        return self.tokens[self.i + offset][1] if self.i + offset < len(self.tokens) else None

    def take(self, expected=None):
        if self.i >= len(self.tokens):
            raise ValueError("Truncated Lua data")
        kind, v = self.tokens[self.i]
        self.i += 1
        if expected is not None and v != expected:
            raise ValueError(f"Expected {expected}, got {v}")
        return kind, v

    def value(self, depth=0):
        if depth > 80:
            raise ValueError("Excessive table nesting")
        kind, v = self.take()
        if kind == "string":
            return unquote(v)
        if kind == "number":
            return float(v) if any(c in v for c in ".eE") else int(v)
        if v in ("true", "false", "nil"):
            return {"true": True, "false": False, "nil": None}[v]
        if v != "{":
            raise ValueError(f"Not a data literal: {v}")
        result, index = {}, 1
        while self.peek() != "}":
            if self.peek() == "[":
                self.take("["); key = self.value(depth + 1); self.take("]"); self.take("=")
            elif self.peek(1) == "=":
                kind, key = self.take()
                if kind != "ident":
                    raise ValueError("Invalid table key")
                self.take("=")
            else:
                key, index = index, index + 1
            value = self.value(depth + 1)
            if key in result:
                raise ValueError(f"Duplicate table key {key}")
            result[key] = value
            if self.peek() in (",", ";"):
                self.take()
            elif self.peek() != "}":
                raise ValueError("Missing table separator")
        self.take("}")
        return result

    def parse(self):
        out = {}
        while self.peek() is not None:
            kind, name = self.take()
            if kind != "ident":
                raise ValueError("Expected assignment")
            self.take("=")
            out[name] = self.value()
            if self.peek() == ";":
                self.take()
        return out

def loads(source):
    return Parser(source).parse()

def read_source(path):
    path = Path(path)
    before = path.stat()
    source = path.read_text(encoding="utf-8-sig")
    after = path.stat()
    if before.st_mtime_ns != after.st_mtime_ns or before.st_size != after.st_size:
        raise ValueError(f"Source changed during read: {path}")
    return source

def load(path):
    return loads(read_source(path))

def array(table):
    return [table[k] for k in sorted(k for k in (table or {}) if isinstance(k, int))]
