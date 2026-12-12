"""Anchored temporal DSL and its deterministic interpreter.

A date expression is a small program that the LLM emits instead of an
absolute date. Its denotation is computed here, relative to an anchor
(today), so no calendar arithmetic is left to the language model.

Grammar (WD in MO..SU):
  E := TODAY | DAY(n) | WEEK(k,WD) | NEXT(WD)
     | DATE(M,D) | DATE(M,END) | DATE(Y,M,D)
     | MONTH(k,D) | MONTH(k,END) | NTH(k,n,WD)
     | MD(D) | NTHOF(Y,M,n,WD) | ADD(E,n,D|W|M|Y) | FIRST | YYYY-MM-DD
MD(D) is the nearest date on/after today whose day-of-month is D.
FIRST is only meaningful for the first occurrence of a recurrence and is
resolved by the frame builder, not here.
"""
from __future__ import annotations

import calendar
import datetime as dt
import re

WD = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]
WD_IDX = {w: i for i, w in enumerate(WD)}


class DSLError(ValueError):
    pass


# ---------------------------------------------------------------- tokenizer
_TOKEN = re.compile(r"\s*(?:(\d{4}-\d{2}-\d{2})|([A-Za-z_]+)|([+-]?\d+)|([(),]))")


def _tokenize(s: str) -> list[str]:
    s = s.strip()
    pos, out = 0, []
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise DSLError(f"bad token at {pos} in {s!r}")
        out.append(next(g for g in m.groups() if g is not None))
        pos = m.end()
    return out


class _Parser:
    def __init__(self, toks: list[str]):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def eat(self, want=None):
        tok = self.peek()
        if tok is None or (want is not None and tok != want):
            raise DSLError(f"expected {want!r}, got {tok!r}")
        self.i += 1
        return tok

    def int_(self):
        tok = self.eat()
        try:
            return int(tok)
        except ValueError as e:
            raise DSLError(f"expected int, got {tok!r}") from e

    def wd(self):
        tok = self.eat().upper()
        if tok not in WD_IDX:
            raise DSLError(f"bad weekday {tok!r}")
        return tok

    def args(self, *kinds):
        self.eat("(")
        out = []
        for j, k in enumerate(kinds):
            if j:
                self.eat(",")
            out.append(k())
        self.eat(")")
        return out

    def day_or_end(self):
        tok = self.peek()
        if tok and tok.upper() == "END":
            self.eat()
            return "END"
        return self.int_()

    def unit(self):
        tok = self.eat().upper()
        if tok not in ("D", "W", "M", "Y"):
            raise DSLError(f"bad unit {tok!r}")
        return tok

    def expr(self):
        tok = self.eat()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", tok):
            return ("LIT", tok)
        name = tok.upper()
        if name in ("TODAY", "FIRST"):
            return (name,)
        if name == "DAY":
            return ("DAY", *self.args(self.int_))
        if name == "WEEK":
            return ("WEEK", *self.args(self.int_, self.wd))
        if name == "NEXT":
            return ("NEXT", *self.args(self.wd))
        if name == "DATE":
            self.eat("(")
            a = self.int_()
            self.eat(",")
            b = self.day_or_end()
            if self.peek() == ",":  # DATE(Y,M,D)
                self.eat(",")
                c = self.day_or_end()
                self.eat(")")
                return ("DATEY", a, b, c)
            self.eat(")")
            return ("DATE", a, b)
        if name == "MONTH":
            return ("MONTH", *self.args(self.int_, self.day_or_end))
        if name == "MD":
            return ("MD", *self.args(self.int_))
        if name == "NTH":
            return ("NTH", *self.args(self.int_, self.int_, self.wd))
        if name == "NTHOF":
            return ("NTHOF", *self.args(self.int_, self.int_, self.int_, self.wd))
        if name == "ADD":
            return ("ADD", *self.args(self.expr, self.int_, self.unit))
        raise DSLError(f"unknown operator {tok!r}")


def parse(s: str):
    p = _Parser(_tokenize(s))
    e = p.expr()
    if p.peek() is not None:
        raise DSLError(f"trailing tokens in {s!r}")
    return e


# ---------------------------------------------------------------- semantics
def add_months(y: int, m: int, k: int) -> tuple[int, int]:
    z = y * 12 + (m - 1) + k
    return z // 12, z % 12 + 1


def month_day(y: int, m: int, d):
    last = calendar.monthrange(y, m)[1]
    if d == "END":
        return dt.date(y, m, last)
    if not 1 <= d <= last:
        raise DSLError(f"day {d} out of range for {y}-{m}")
    return dt.date(y, m, d)


def nth_weekday(y: int, m: int, n: int, wd: int) -> dt.date:
    if n > 0:
        first = dt.date(y, m, 1)
        d = first + dt.timedelta(days=(wd - first.weekday()) % 7 + 7 * (n - 1))
        if d.month != m:
            raise DSLError("nth weekday out of month")
        return d
    if n == -1:
        last = dt.date(y, m, calendar.monthrange(y, m)[1])
        return last - dt.timedelta(days=(last.weekday() - wd) % 7)
    raise DSLError(f"bad n={n}")


def evaluate(e, today: dt.date) -> dt.date:
    op = e[0]
    if op == "LIT":
        return dt.date.fromisoformat(e[1])
    if op == "TODAY":
        return today
    if op == "FIRST":
        raise DSLError("FIRST must be resolved by the frame builder")
    if op == "DAY":
        return today + dt.timedelta(days=e[1])
    if op == "WEEK":
        monday = today - dt.timedelta(days=today.weekday())
        return monday + dt.timedelta(days=7 * e[1] + WD_IDX[e[2]])
    if op == "NEXT":
        return today + dt.timedelta(days=(WD_IDX[e[1]] - today.weekday()) % 7)
    if op == "DATE":  # nearest on/after today
        m, d = e[1], e[2]
        if not 1 <= m <= 12:
            raise DSLError("bad month")
        cand = month_day(today.year, m, d)
        return cand if cand >= today else month_day(today.year + 1, m, d)
    if op == "DATEY":
        return month_day(e[1], e[2], e[3])
    if op == "MONTH":
        y, m = add_months(today.year, today.month, e[1])
        return month_day(y, m, e[2])
    if op == "NTH":
        y, m = add_months(today.year, today.month, e[1])
        return nth_weekday(y, m, e[2], WD_IDX[e[3]])
    if op == "NTHOF":
        if not 1 <= e[2] <= 12:
            raise DSLError("bad month")
        return nth_weekday(e[1], e[2], e[3], WD_IDX[e[4]])
    if op == "MD":
        if not 1 <= e[1] <= 31:
            raise DSLError("bad day")
        y, m = today.year, today.month
        for _ in range(13):
            if e[1] <= calendar.monthrange(y, m)[1]:
                cand = dt.date(y, m, e[1])
                if cand >= today:
                    return cand
            y, m = add_months(y, m, 1)
        raise DSLError("MD unresolved")
    if op == "ADD":
        base = evaluate(e[1], today)
        n, u = e[2], e[3]
        if u == "D":
            return base + dt.timedelta(days=n)
        if u == "W":
            return base + dt.timedelta(days=7 * n)
        y, m = add_months(base.year, base.month, 12 * n if u == "Y" else n)
        return month_day(y, m, min(base.day, calendar.monthrange(y, m)[1]))
    raise DSLError(f"unknown op {op}")


def eval_str(s: str, today: dt.date) -> dt.date:
    return evaluate(parse(s), today)
