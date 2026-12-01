"""Lexical-structural features of Verilog modules that do not depend on names.

Comments are removed. Features are counts of Verilog keywords, operators,
numeric literals, identifier uses, distinct identifiers, tokens, and non-empty
lines. The counts are unchanged when identifiers are renamed consistently, so
names such as "trojan_trigger" carry no information. masked_tokens() gives the
token stream with every identifier replaced by one placeholder; its SHA-256 is
recorded in the module manifest.
"""
from __future__ import annotations

import re

import numpy as np

KEYWORDS = [
    "module", "endmodule", "input", "output", "inout", "wire", "reg", "integer",
    "parameter", "localparam", "assign", "always", "initial", "begin", "end", "if",
    "else", "case", "casez", "casex", "endcase", "default", "for", "while", "posedge",
    "negedge", "function", "endfunction", "task", "endtask", "generate",
    "endgenerate", "genvar", "signed",
]
OPERATORS = [
    "<<<", ">>>", "===", "!==", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>",
    "~&", "~|", "~^", "^~", "+", "-", "*", "/", "%", "<", ">", "!", "~", "&",
    "|", "^", "?", ":", "=", "{", "}", "[", "]", "(", ")",
]
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_TOKEN = re.compile(
    r"\d*'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_?]+"      # based literal
    r"|\d+(?:\.\d+)?"                              # decimal literal
    r"|`?[A-Za-z_][A-Za-z0-9_$]*"                  # identifier, keyword, directive
    r"|<<<|>>>|===|!==|==|!=|<=|>=|&&|\|\||<<|>>|~&|~\||~\^|\^~"
    r"|[+\-*/%<>!~&|^?:={}\[\]();,.#@]")

FEATURE_NAMES = ([f"kw_{k}" for k in KEYWORDS] + [f"op_{o}" for o in OPERATORS]
                 + ["n_literals", "n_based_literals", "n_identifier_uses",
                    "n_distinct_identifiers", "n_tokens", "n_lines"])


def strip_comments(text):
    return _COMMENT.sub(" ", text)


def tokens(text):
    return _TOKEN.findall(strip_comments(text))


def masked_tokens(text):
    out = []
    for t in tokens(text):
        if t[0].isalpha() or t[0] == "_":
            out.append(t if t in KEYWORDS else "ID")
        elif t[0] == "`":
            out.append("DIRECTIVE")
        elif t[0].isdigit() or "'" in t:
            out.append("NUM")
        else:
            out.append(t)
    return out


def features(text):
    toks = tokens(text)
    kw = {k: 0 for k in KEYWORDS}
    ops = {o: 0 for o in OPERATORS}
    literals = based = ident_uses = 0
    idents = set()
    for t in toks:
        if t in kw:
            kw[t] += 1
        elif t in ops:
            ops[t] += 1
        elif t[0].isdigit() or "'" in t:
            literals += 1
            based += "'" in t
        elif t[0].isalpha() or t[0] == "_":
            ident_uses += 1
            idents.add(t)
    lines = sum(1 for line in strip_comments(text).splitlines() if line.strip())
    vec = ([kw[k] for k in KEYWORDS] + [ops[o] for o in OPERATORS]
           + [literals, based, ident_uses, len(idents), len(toks), lines])
    return np.asarray(vec, dtype=np.float64)
