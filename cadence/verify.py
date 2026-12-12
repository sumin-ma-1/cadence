"""Lexical-evidence verifiers v_j(x, d).

Each verifier extracts explicit evidence from the utterance with a regular
expression and checks that the candidate frame is consistent with it. They
never propose a value; they only veto. On reference frames they must accept
everything (checked in tests/test_consistency.py).
"""
from __future__ import annotations

import datetime as dt
import re

from . import frame as F

KO_WD = "월화수목금토일"
WD = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]

_RE_WD = re.compile(r"((?:[월화수목금토일]\s*[,·/]\s*)*[월화수목금토일])요일")
_RE_CLOCK = re.compile(
    r"(오전|오후|저녁|밤|아침|새벽)?\s*(\d{1,2})시(?!간)(?:\s*(반|(\d{1,2})분))?|(정오)|(\d{1,2}):(\d{2})")
_RE_DAY = re.compile(r"(?:(\d{1,2})월\s*)?(\d{1,2})일(?!\s*(?:간|뒤|후|전))")
_RE_MEND = re.compile(r"(\d{1,2})월\s*말")


def _dates(f):
    s, _, d, _, rec, _ = f
    out = [dt.date.fromisoformat(d)]
    if s:
        out.append(dt.date.fromisoformat(s))
    if rec and rec[3]:
        out.append(dt.date.fromisoformat(rec[3]))
    return out


def v_weekday(text, f):
    mentioned = set()
    for m in _RE_WD.finditer(text):
        mentioned |= {WD[KO_WD.index(c)] for c in m.group(1) if c in KO_WD}
    if not mentioned:
        return True
    have = {WD[d.weekday()] for d in _dates(f)}
    if f[4]:
        have |= set(f[4][2])
    return mentioned <= have


def _acceptable(mer, h, mi):
    if mer in ("오후", "저녁", "밤"):
        return {f"{(h % 12) + 12 if h % 12 + 12 < 24 else 0:02d}:{mi:02d}"}
    if mer in ("오전", "아침", "새벽"):
        return {f"{h % 12:02d}:{mi:02d}", f"{h:02d}:{mi:02d}"} if h == 12 else {f"{h:02d}:{mi:02d}"}
    if h >= 12:
        return {f"{h:02d}:{mi:02d}"} if h < 24 else set()
    return {f"{h:02d}:{mi:02d}", f"{h + 12:02d}:{mi:02d}"}


def v_clock(text, f):
    times = {t for t in (f[1], f[3]) if t}
    for m in _RE_CLOCK.finditer(text):
        if m.group(5):
            acc = {"12:00"}
        elif m.group(6):
            acc = {f"{int(m.group(6)):02d}:{m.group(7)}"}
        else:
            h = int(m.group(2))
            mi = 30 if m.group(3) == "반" else int(m.group(4) or 0)
            acc = _acceptable(m.group(1), h, mi)
        if not (acc & times):
            return False
    return True


def v_day(text, f):
    ds = _dates(f)
    for m in _RE_DAY.finditer(text):
        mo, day = m.group(1), int(m.group(2))
        if not any(d.day == day and (mo is None or d.month == int(mo)) for d in ds):
            return False
    for m in _RE_MEND.finditer(text):
        mo = int(m.group(1))
        if not any(d.month == mo and (d + dt.timedelta(days=1)).month != mo for d in ds):
            return False
    return True


VERIFIERS = {"weekday": v_weekday, "clock": v_clock, "day": v_day}


def report(text, f):
    if f is None or f == F.ASK:
        return []
    return [name for name, v in VERIFIERS.items() if not v(text, f)]


def passes(text, f):
    if f is None:
        return False
    return not report(text, f)
