"""Canonical schedule frames.

Both the absolute-date output (baselines) and the DSL output (ours) are
mapped to the same canonical, hashable frame. Two outputs are considered
equivalent iff their canonical frames are identical; this is the
denotation equivalence used for voting and for evaluation.

Frame = ("ASK",)
      | (start_date, start_time, due_date, due_time, rrule, reminder)
rrule    = None | (freq, interval, byday_tuple, until, count)
reminder = "DEFAULT" | tuple(sorted minutes_before)
Dates are ISO strings, times "HH:MM".
"""
from __future__ import annotations

import datetime as dt
import json
import re

from . import dsl

ASK = ("ASK",)
FREQS = ("DAILY", "WEEKLY", "MONTHLY")


class FrameError(ValueError):
    pass


def norm_time(t):
    if t is None or (isinstance(t, str) and not t.strip()):
        return None
    if not isinstance(t, str):
        raise FrameError(f"bad time {t!r}")
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", t)
    if not m:
        raise FrameError(f"bad time {t!r}")
    h, mi = int(m.group(1)), int(m.group(2))
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        raise FrameError(f"bad time {t!r}")
    return f"{h:02d}:{mi:02d}"


def _empty(v):
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none"))


def _date(expr, today: dt.date, mode: str):
    if _empty(expr):
        return None
    if not isinstance(expr, str):
        raise FrameError(f"bad date {expr!r}")
    s = expr.strip()
    if mode == "abs":
        try:
            return dt.date.fromisoformat(s)
        except ValueError as e:
            raise FrameError(f"bad abs date {s!r}") from e
    try:
        return dsl.eval_str(s, today)
    except dsl.DSLError as e:
        raise FrameError(str(e)) from e


def _first_occurrence(rec, today: dt.date) -> dt.date:
    freq, _, byday, _, _ = rec
    if freq == "DAILY":
        return today
    if freq == "WEEKLY" and byday:
        return min(
            today + dt.timedelta(days=(dsl.WD_IDX[w] - today.weekday()) % 7) for w in byday
        )
    raise FrameError("FIRST needs DAILY or WEEKLY with by_day")


def _reminder(r):
    if r is None:
        return "DEFAULT"
    if isinstance(r, dict):
        if "minutes_before" in r:
            vals = r["minutes_before"]
        else:  # tolerate days/hours/minutes style
            vals = []
            for item in r.get("before", []) or []:
                vals.append(
                    int(item.get("days", 0)) * 1440
                    + int(item.get("hours", 0)) * 60
                    + int(item.get("minutes", 0))
                )
    elif isinstance(r, list):
        vals = r
    else:
        raise FrameError(f"bad reminder {r!r}")
    if vals is None:
        vals = []
    out = set()
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise FrameError(f"bad reminder value {v!r}")
        out.add(int(v))
    return tuple(sorted(out))


def build(out: dict, today: dt.date, mode: str):
    """Map one parsed LLM output (dict) to a canonical frame. Raises FrameError."""
    if not isinstance(out, dict):
        raise FrameError("output is not an object")
    if out.get("ask") is True:
        return ASK

    rec_raw = out.get("recurrence")
    rec = None
    if isinstance(rec_raw, dict) and not _empty(rec_raw.get("freq")):
        freq = str(rec_raw["freq"]).upper()
        if freq not in FREQS:
            raise FrameError(f"bad freq {freq}")
        interval = rec_raw.get("interval") or 1
        if not isinstance(interval, int) or interval < 1:
            raise FrameError("bad interval")
        byday = rec_raw.get("by_day") or []
        if not isinstance(byday, list) or any(str(w).upper() not in dsl.WD_IDX for w in byday):
            raise FrameError("bad by_day")
        byday = tuple(sorted({str(w).upper() for w in byday}, key=dsl.WD_IDX.get))
        count = rec_raw.get("count")
        if _empty(count):
            count = None
        elif not isinstance(count, int) or count < 1:
            raise FrameError("bad count")
        until = None if count else _date(rec_raw.get("until"), today, mode)
        rec = [freq, interval, byday, until.isoformat() if until else None, count]
    elif rec_raw not in (None, {}, "") and not isinstance(rec_raw, dict):
        raise FrameError("bad recurrence")

    due_raw = out.get("due")
    if isinstance(due_raw, str) and due_raw.strip().upper() == "FIRST":
        if rec is None:
            raise FrameError("FIRST without recurrence")
        due = _first_occurrence(rec, today)
    else:
        due = _date(due_raw, today, mode)
    if due is None:
        return ASK  # no due date -> the system must ask (same as deployed system)

    due_time = norm_time(out.get("due_time"))
    start_time = norm_time(out.get("start_time"))
    start = _date(out.get("start"), today, mode)
    if start_time and start is None:
        start = due
    if start == due and not start_time:
        start = None
    if start is not None:
        s_key = (start, start_time or "00:00")
        d_key = (due, due_time or "23:59")
        if s_key > d_key:
            raise FrameError("start after due")

    if rec is not None:
        if rec[0] == "WEEKLY" and len(rec[2]) == 1 and rec[2][0] == dsl.WD[due.weekday()]:
            rec[2] = ()
        if rec[0] != "WEEKLY":
            rec[2] = ()
        if rec[3] is not None and rec[3] < due.isoformat():
            raise FrameError("until before first occurrence")
        rec = tuple(rec)

    return (
        start.isoformat() if start else None,
        start_time if start else None,
        due.isoformat(),
        due_time,
        rec,
        _reminder(out.get("reminder")),
    )


# ---------------------------------------------------------------- parsing raw LLM text
def extract_json(text: str):
    if text is None:
        return None
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    a, b = s.find("{"), s.rfind("}")
    if a >= 0 and b > a:
        try:
            return json.loads(s[a : b + 1])
        except json.JSONDecodeError:
            return None
    return None


def from_text(text: str, today: dt.date, mode: str):
    """Raw LLM text -> canonical frame, or None if unparseable/invalid (bottom)."""
    obj = extract_json(text)
    if obj is None:
        return None
    try:
        return build(obj, today, mode)
    except (FrameError, TypeError, ValueError, KeyError):
        return None


# ---------------------------------------------------------------- (de)serialisation
def to_json(f):
    if f is None:
        return None
    return json.loads(json.dumps(f))


def from_json(x):
    if x is None:
        return None
    if x == ["ASK"]:
        return ASK
    s, st, d, dtm, rec, rem = x
    rec = tuple(rec[:2]) + (tuple(rec[2]),) + tuple(rec[3:]) if rec else None
    rem = rem if rem == "DEFAULT" else tuple(rem)
    return (s, st, d, dtm, rec, rem)


def to_abs_output(f, title="업무") -> dict:
    """Canonical frame -> absolute-date output dict (used by the mock model)."""
    if f == ASK:
        return {"ask": True}
    s, st, d, dtm, rec, rem = f
    out = {"ask": False, "title": title, "due": d, "due_time": dtm, "start": s,
           "start_time": st, "recurrence": None, "reminder": None}
    if rec:
        out["recurrence"] = {"freq": rec[0], "interval": rec[1], "by_day": list(rec[2]),
                             "until": rec[3], "count": rec[4]}
    if rem != "DEFAULT":
        out["reminder"] = {"minutes_before": list(rem)}
    return out


FIELDS = ("date", "time", "recurrence", "reminder")


def field_view(f):
    """Split a frame into the fields reported separately in the paper."""
    if f is None or (f != ASK and len(f) != 6):
        return {k: None for k in FIELDS}
    if f == ASK:
        return {k: "ASK" for k in FIELDS}
    s, st, d, dtm, rec, rem = f
    return {"date": (s, d), "time": (st, dtm), "recurrence": rec, "reminder": rem}
