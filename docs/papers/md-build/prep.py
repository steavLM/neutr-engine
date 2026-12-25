#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Make arxiv/main.tex readable by pandoc: simplify custom macros, the title block and table column specs.

Usage: prep.py <main.tex> <out.tex>. Used by build-md.sh; the arXiv source itself is never modified.
"""
import re, sys

def braced(s, i):
    """s[i] == '{'; return (content, index after closing brace)."""
    assert s[i] == "{", s[i:i+20]
    depth, j = 0, i
    while True:
        if s[j] == "{": depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0: return s[i+1:j], j + 1
        j += 1

def simple_spec(spec):
    out, i = [], 0
    while i < len(spec):
        ch = spec[i]
        if ch in " \t\n": i += 1
        elif ch in "@!>":
            _, i = braced(spec, i + 1)
        elif ch in "pmb":
            _, i = braced(spec, i + 1); out.append("l")
        elif ch == "X": out.append("l"); i += 1
        elif ch in "lrc": out.append(ch); i += 1
        elif ch == "|": i += 1
        else: raise SystemExit("unknown column spec char %r in %r" % (ch, spec))
    return "".join(out)

def simplify_tables(body):
    res, i = [], 0
    while True:
        a = body.find("\\begin{tabularx}", i); b = body.find("\\multicolumn", i)
        cands = [x for x in (a, b) if x >= 0]
        if not cands: res.append(body[i:]); break
        k = min(cands); res.append(body[i:k])
        if k == a:
            j = k + len("\\begin{tabularx}")
            _, j = braced(body, j)          # width
            spec, j = braced(body, j)
            res.append("\\begin{tabular}{%s}" % simple_spec(spec)); i = j
        else:
            j = k + len("\\multicolumn")
            n, j = braced(body, j); spec, j = braced(body, j)
            res.append("\\multicolumn{%s}{%s}" % (n, simple_spec(spec) or "l")); i = j
    return "".join(res).replace("\\end{tabularx}", "\\end{tabular}")
src = open(sys.argv[1], encoding="utf-8").read()
pre, body = src.split("\\begin{document}", 1)
pre = re.sub(r"\\DeclareRobustCommand\{\\code\}\[1\]\{.*?\n", r"\\newcommand{\\code}[1]{\\texttt{#1}}\n", pre)
pre = re.sub(r"\\DeclareRobustCommand\{\\fpath\}\[1\]\{.*?\n", r"\\newcommand{\\fpath}[1]{\\texttt{#1}}\n", pre)
pre = re.sub(r"\\newenvironment\{takeaway\}.*?\n\}\n", "", pre, flags=re.S)
pre = re.sub(r"\\newcommand\{\\neutr\}\{.*?\n", r"\\newcommand{\\neutr}{NeuTR}\n", pre)
pre = re.sub(r"\\newcommand\{\\(cmark|xmark|pmark)\}\{.*?\n", lambda m: "\\newcommand{\\%s}{%s}\n" % (m.group(1), {"cmark":"yes","xmark":"no","pmark":"partial"}[m.group(1)]), pre)
body = re.sub(r"\\begin\{center\}.*?\\end\{center\}", "", body, count=1, flags=re.S)
body = re.sub(r"\\begin\{takeaway\}(\[(.*?)\])?", lambda m: "\\begin{quote}\\textbf{%s.} " % (m.group(2) or "Key Takeaway"), body)
body = body.replace("\\end{takeaway}", "\\end{quote}")
body = simplify_tables(body)
body = body.replace("\\Cref{", "\\cref{")
body = re.sub(r"\\renewcommand\{\\code\}\[1\]\{.*?\n", "", body)
open(sys.argv[2], "w", encoding="utf-8").write(pre + "\\begin{document}" + body)
