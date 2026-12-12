"""Clarification by contrast: when CADENCE abstains, the question is built from
the two strongest competing denotations instead of a generic "when?"."""
from __future__ import annotations

import calendar
import datetime as dt
import re
from collections import Counter

from . import frame as F
from . import verify

KO_WD = "월화수목금토일"


def _label(fr):
    s, st, d, dtm, rec, _ = fr
    day = dt.date.fromisoformat(d)
    txt = f"{day.month}월 {day.day}일({KO_WD[day.weekday()]})"
    if dtm:
        txt += f" {dtm}"
    if s:
        sd = dt.date.fromisoformat(s)
        txt = f"{sd.month}월 {sd.day}일({KO_WD[sd.weekday()]})" + (f" {st}" if st else "") + " ~ " + txt
    if rec:
        txt += f", {rec[0].lower()} 반복"
    return txt


_RE_MD = re.compile(r"(\d{1,2})월\s*(\d{1,2})일")
_RE_WD1 = re.compile(r"([월화수목금토일])요일")


def _conflict(text, frames):
    """Name the explicit cue that no candidate could satisfy (all candidates vetoed)."""
    for m in _RE_MD.finditer(text):
        mo, d = int(m.group(1)), int(m.group(2))
        if not 1 <= mo <= 12 or d > calendar.monthrange(2028, mo)[1] or d < 1:
            return f"{mo}월에는 {d}일이 없습니다. 날짜를 다시 알려주시겠어요?"
    cand = [f for f in frames if f not in (None, F.ASK)]
    wd = _RE_WD1.search(text)
    for f in cand:
        if wd and verify.v_day(text, f) and not verify.v_weekday(text, f):
            day = dt.date.fromisoformat(f[2])
            return (f"{day.month}월 {day.day}일은 {KO_WD[day.weekday()]}요일입니다. "
                    f"{day.month}월 {day.day}일과 {wd.group(1)}요일 중 어느 쪽으로 등록할까요?")
    return None


def question(text, frames):
    """frames: canonical frames d_1..d_K (None for invalid). Returns a Korean follow-up question:
    a contrast between the two strongest verified denotations, a confirmation of a single one, or,
    when every candidate was vetoed, a question that names the contradictory cue."""
    cnt = Counter(f for f in frames if f not in (None, F.ASK) and verify.passes(text, f))
    top = [f for f, _ in cnt.most_common(2)]
    if len(top) == 2:
        return f"{_label(top[0])}, {_label(top[1])} 중 어느 쪽인가요?"
    if len(top) == 1:
        return f"{_label(top[0])}: 이대로 등록할까요?"
    return _conflict(text, frames) or "언제까지 해야 하는 일인가요? 날짜를 알려주세요."
