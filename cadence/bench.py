"""KoSched benchmark generator.

Every utterance is assembled from components. Each component carries
  * its Korean surface text,
  * a reference DSL program (used only to cross-check the interpreter and
    by the mock model; never shown to the LLM), and
  * a gold function computing the date directly with day-by-day search.
The gold functions intentionally do not call the DSL interpreter, so the
two implementations check each other (see tests/test_consistency.py).
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import random
from dataclasses import dataclass
from typing import Callable

from . import frame as F

KO_WD = "월화수목금토일"
WD = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]

ANCHORS = ["2026-12-11", "2026-12-30", "2027-01-31", "2027-02-26"]

TITLES = [
    "3호기 설비 점검", "예방정비 작업", "안전교육 이수", "협력사 납품 검수", "품질 감사 대응",
    "라인 정기 점검", "생산회의", "교대 근무 인수인계", "작업허가서 제출", "소방 설비 점검",
    "월간 보고서 제출", "고객사 미팅", "변압기 절연 점검", "PLC 펌웨어 업데이트", "공정 개선 회의",
    "자재 발주", "설비 셧다운", "현장 출장", "ESG 보고서 초안", "배터리 팩 시험",
]


# ------------------------------------------------------------------ gold helpers (search based)
def _scan(today: dt.date, pred, limit=800) -> dt.date:
    d = today
    for _ in range(limit):
        if pred(d):
            return d
        d += dt.timedelta(days=1)
    raise RuntimeError("scan failed")


def _month_shift(today: dt.date, k: int) -> tuple[int, int]:
    d = today.replace(day=1)
    for _ in range(k):
        d = (d + dt.timedelta(days=32)).replace(day=1)
    return d.year, d.month


def _days_of(y: int, m: int):
    return [dt.date(y, m, i) for i in range(1, calendar.monthrange(y, m)[1] + 1)]


@dataclass
class DateC:
    text: str
    prog: str
    gold: Callable[[dt.date], dt.date]


def rel_day(n: int, text: str) -> DateC:
    return DateC(text, f"DAY({n})" if n else "TODAY", lambda t: t + dt.timedelta(days=n))


def rel_week(n: int) -> DateC:
    return DateC(f"{n}주 뒤", f"ADD(TODAY,{n},W)", lambda t: t + dt.timedelta(weeks=n))


def week(k: int, w: int) -> DateC:
    word = ["이번 주", "다음 주", "다다음 주"][k]

    def g(t):
        mon = t
        while mon.weekday() != 0:
            mon -= dt.timedelta(days=1)
        return _scan(mon + dt.timedelta(weeks=k), lambda d: d.weekday() == w)

    return DateC(f"{word} {KO_WD[w]}요일", f"WEEK({k},{WD[w]})", g)


def bare_wd(w: int) -> DateC:
    return DateC(f"{KO_WD[w]}요일", f"NEXT({WD[w]})", lambda t: _scan(t, lambda d: d.weekday() == w))


def abs_md(m: int, d: int) -> DateC:
    return DateC(f"{m}월 {d}일", f"DATE({m},{d})",
                 lambda t: _scan(t, lambda x: x.month == m and x.day == d))


def month_end(m: int) -> DateC:
    def g(t):
        return _scan(t, lambda x: x.month == m and (x + dt.timedelta(days=1)).month != m)
    return DateC(f"{m}월 말", f"DATE({m},END)", g)


def rel_month_day(k: int, d) -> DateC:
    word = ["이번 달", "다음 달", "다다음 달"][k]
    if d == "END":
        return DateC(f"{word} 말", f"MONTH({k},END)", lambda t: _days_of(*_month_shift(t, k))[-1])
    return DateC(f"{word} {d}일", f"MONTH({k},{d})", lambda t: _days_of(*_month_shift(t, k))[d - 1])


def nth(k: int, n: int, w: int) -> DateC:
    word = ["이번 달", "다음 달"][k]
    ord_ = {1: "첫째 주", 2: "둘째 주", 3: "셋째 주", -1: "마지막"}[n]

    def g(t):
        days = [x for x in _days_of(*_month_shift(t, k)) if x.weekday() == w]
        return days[n - 1] if n > 0 else days[-1]

    return DateC(f"{word} {ord_} {KO_WD[w]}요일", f"NTH({k},{n},{WD[w]})", g)


def md(d: int) -> DateC:  # used for monthly recurrence first occurrence
    return DateC(f"{d}일", f"MD({d})", lambda t: _scan(t, lambda x: x.day == d))


TIMES = [
    ("오전 9시", "09:00"), ("오전 10시 반", "10:30"), ("오전 11시", "11:00"), ("오후 1시", "13:00"),
    ("오후 2시", "14:00"), ("오후 3시 30분", "15:30"), ("오후 4시", "16:00"), ("저녁 6시", "18:00"),
    ("저녁 7시", "19:00"), ("밤 9시", "21:00"), ("정오", "12:00"), ("14시", "14:00"),
    ("16시 30분", "16:30"), ("아침 8시", "08:00"), ("아침 7시 반", "07:30"),
]
RANGES = [
    ("오후 2시부터 4시까지", "14:00", "16:00"), ("오전 9시부터 11시까지", "09:00", "11:00"),
    ("오후 1시부터 3시 반까지", "13:00", "15:30"), ("오전 10시부터 오후 1시까지", "10:00", "13:00"),
    ("13시부터 15시까지", "13:00", "15:00"), ("오후 3시부터 4시 30분까지", "15:00", "16:30"),
    ("아침 8시부터 10시까지", "08:00", "10:00"), ("오후 5시부터 7시까지", "17:00", "19:00"),
]
REMINDERS = [
    ("하루 전에 알려줘", (1440,)), ("1시간 전에 알림 줘", (60,)), ("30분 전에 알려줘", (30,)),
    ("이틀 전에 알려줘", (2880,)), ("알림은 필요 없어", ()), ("하루 전이랑 1시간 전에 알려줘", (60, 1440)),
    ("10분 전에 한 번 알려줘", (10,)),
]
UNDER = [
    "{t} 해야 해", "{t} 챙겨야 하는데 언제 할지 아직 몰라", "조만간 {t} 하자", "{t} 일정 등록해줘",
    "나중에 {t} 잊지 않게 해줘", "{t} 관련해서 메모해줘",
]


# ------------------------------------------------------------------ utterance specs
@dataclass
class Spec:
    category: str
    text: str
    prog: dict                      # reference program in the DSL output format
    gold: Callable[[dt.date], tuple]  # today -> canonical frame


def _frame(due, due_time=None, start=None, start_time=None, rec=None, rem="DEFAULT"):
    if start_time and start is None:
        start = due
    if start == due and not start_time:
        start = None
    return (start.isoformat() if start else None, start_time if start else None,
            due.isoformat(), due_time, rec, rem)


def _prog(title, due, due_time=None, start=None, start_time=None, rec=None, rem=None):
    return {"ask": False, "title": title, "due": due, "due_time": due_time, "start": start,
            "start_time": start_time, "recurrence": rec,
            "reminder": None if rem is None else {"minutes_before": list(rem)}}


class Gen:
    def __init__(self, seed: int):
        self.r = random.Random(seed)

    def wd(self, lo=0, hi=4):
        return self.r.randint(lo, hi)

    def date_any(self) -> DateC:
        kind = self.r.choice(["rel", "week", "bare", "abs", "month"])
        return getattr(self, f"d_{kind}")()

    def d_rel(self):
        return self.r.choice([rel_day(0, "오늘"), rel_day(1, "내일"), rel_day(2, "모레"), rel_day(3, "글피"),
                              rel_day(n := self.r.randint(4, 10), f"{n}일 뒤"), rel_week(self.r.randint(1, 3))])

    def d_week(self):
        return week(self.r.choice([0, 1, 1, 2]), self.wd())

    def d_bare(self):
        return bare_wd(self.wd(0, 5))

    def d_abs(self):
        return abs_md(self.r.randint(1, 12), self.r.randint(1, 28))

    def d_month(self):
        return self.r.choice([
            rel_month_day(0, "END"), rel_month_day(1, "END"), rel_month_day(1, self.r.randint(1, 28)),
            nth(1, 1, self.wd()), nth(1, 2, self.wd()), nth(1, -1, self.wd()), nth(0, -1, self.wd()),
        ])

    def title(self):
        return self.r.choice(TITLES)

    # ---------------------------------------------------------- categories
    def due_only(self, cat, dc: DateC):
        t = self.title()
        return Spec(cat, f"{dc.text}까지 {t}", _prog(t, dc.prog), lambda a: _frame(dc.gold(a)))

    def timed(self, cat="time", rem=None):
        dc, (tt, tv), t = self.date_any(), self.r.choice(TIMES), self.title()
        text = f"{dc.text} {tt}에 {t}"
        remv = "DEFAULT"
        if rem:
            text += f", {rem[0]}"
            remv = rem[1]
        return Spec(cat, text, _prog(t, dc.prog, tv, rem=None if rem is None else rem[1]),
                    lambda a: _frame(dc.gold(a), tv, rem=remv))

    def range_(self):
        dc, (rt, s, e), t = self.date_any(), self.r.choice(RANGES), self.title()
        return Spec("range", f"{dc.text} {rt} {t}", _prog(t, dc.prog, e, None, s),
                    lambda a: _frame(dc.gold(a), e, None, s))

    def multiday(self):
        t = self.r.choice(["현장 출장", "설비 셧다운", "품질 감사 대응", "안전교육 이수", "배터리 팩 시험"])
        kind = self.r.randint(0, 3)
        if kind == 0:  # 다음 주 월요일부터 수요일까지
            k, w1 = self.r.choice([1, 2]), self.wd(0, 2)
            w2 = self.r.randint(w1 + 1, 4)
            a, b = week(k, w1), week(k, w2)
            text = f"{a.text}부터 {KO_WD[w2]}요일까지 {t}"
            return Spec("multiday", text, _prog(t, b.prog, start=a.prog),
                        lambda x: _frame(b.gold(x), start=a.gold(x)))
        if kind == 1:  # M월 D일부터 D2일까지
            m, d = self.r.randint(1, 12), self.r.randint(1, 24)
            d2 = d + self.r.randint(1, 4)
            a, b = abs_md(m, d), abs_md(m, d2)
            text = f"{m}월 {d}일부터 {d2}일까지 {t}"
            return Spec("multiday", text, _prog(t, f"ADD({a.prog},{d2 - d},D)", start=a.prog),
                        lambda x: _frame(a.gold(x) + dt.timedelta(days=d2 - d), start=a.gold(x)))
        if kind == 2:  # X부터 N일간
            a = self.r.choice([self.d_week(), self.d_abs(), rel_day(1, "내일"), self.d_bare()])
            n = self.r.randint(2, 5)
            text = f"{a.text}부터 {n}일간 {t}"
            return Spec("multiday", text, _prog(t, f"ADD({a.prog},{n - 1},D)", start=a.prog),
                        lambda x: _frame(a.gold(x) + dt.timedelta(days=n - 1), start=a.gold(x)))
        # 내일부터 모레까지 / 이번 주 목요일부터 다음 주 화요일까지
        w1, w2 = self.r.randint(2, 4), self.r.randint(0, 2)
        a, b = week(0, w1), week(1, w2)
        text = f"{a.text}부터 {b.text}까지 {t}"
        return Spec("multiday", text, _prog(t, b.prog, start=a.prog),
                    lambda x: _frame(b.gold(x), start=a.gold(x)))

    def until_c(self, daily=False):
        opts = [month_end(self.r.randint(3, 6)), rel_month_day(1, "END")]
        if daily:
            opts.append(week(1, 4))
        return self.r.choice(opts)

    def recur(self):
        kind = self.r.randint(0, 5)
        t = self.r.choice(["생산회의", "라인 정기 점검", "교대 근무 인수인계", "예방정비 작업",
                           "소방 설비 점검", "공정 개선 회의", "안전 순회"])
        tt, tv = self.r.choice(TIMES)
        if kind in (0, 1):  # weekly / biweekly with until
            w, u = self.wd(), self.until_c()
            iv = 1 if kind == 0 else 2
            word = "매주" if iv == 1 else "격주"
            text = f"{word} {KO_WD[w]}요일 {tt} {t}, {u.text}까지"
            first = bare_wd(w)
            return Spec("recur", text,
                        _prog(t, first.prog, tv, rec={"freq": "WEEKLY", "interval": iv, "by_day": [],
                                                      "until": u.prog, "count": None}),
                        lambda a: _frame(first.gold(a), tv, rec=("WEEKLY", iv, (), u.gold(a).isoformat(), None)))
        if kind == 2:  # multiple weekdays with count
            w1 = self.wd(0, 2)
            w2 = self.r.randint(w1 + 2, 4)
            n = self.r.choice([4, 6, 8, 10])
            text = f"매주 {KO_WD[w1]}, {KO_WD[w2]}요일 {tt} {t} {n}회"
            days = (WD[w1], WD[w2])
            return Spec("recur", text,
                        _prog(t, "FIRST", tv, rec={"freq": "WEEKLY", "interval": 1, "by_day": list(days),
                                                   "until": None, "count": n}),
                        lambda a: _frame(_scan(a, lambda d: d.weekday() in (w1, w2)), tv,
                                         rec=("WEEKLY", 1, days, None, n)))
        if kind == 3:  # daily until
            u = self.until_c(daily=True)
            start_tomorrow = self.r.random() < 0.5
            pre = "내일부터 매일" if start_tomorrow else "매일"
            text = f"{pre} {tt} {t}, {u.text}까지"
            first = rel_day(1, "내일") if start_tomorrow else rel_day(0, "오늘")
            return Spec("recur", text,
                        _prog(t, first.prog, tv, rec={"freq": "DAILY", "interval": 1, "by_day": [],
                                                      "until": u.prog, "count": None}),
                        lambda a: _frame(first.gold(a), tv, rec=("DAILY", 1, (), u.gold(a).isoformat(), None)))
        # monthly on day D, count or until
        d = self.r.randint(1, 28)
        first = md(d)
        if kind == 4:
            n = self.r.choice([3, 6, 12])
            text = f"매달 {d}일 {t} {n}회"
            return Spec("recur", text,
                        _prog(t, first.prog, rec={"freq": "MONTHLY", "interval": 1, "by_day": [],
                                                  "until": None, "count": n}),
                        lambda a: _frame(first.gold(a), rec=("MONTHLY", 1, (), None, n)))
        u = month_end(self.r.randint(5, 8))
        text = f"매달 {d}일 {tt} {t}, {u.text}까지"
        return Spec("recur", text,
                    _prog(t, first.prog, tv, rec={"freq": "MONTHLY", "interval": 1, "by_day": [],
                                                  "until": u.prog, "count": None}),
                    lambda a: _frame(first.gold(a), tv, rec=("MONTHLY", 1, (), u.gold(a).isoformat(), None)))

    def underspec(self):
        t = self.title()
        return Spec("underspec", self.r.choice(UNDER).format(t=t), {"ask": True}, lambda a: F.ASK)


COUNTS = {"abs": 10, "relday": 10, "week": 12, "bare": 8, "month": 14, "time": 14, "range": 10,
          "multiday": 12, "recur": 16, "remind": 8, "underspec": 6}


def generate(seed: int = 7, scale: float = 1.0, anchors=ANCHORS, uid_offset: int = 0):
    g = Gen(seed)
    specs: list[Spec] = []
    for cat, n in COUNTS.items():
        for _ in range(max(1, round(n * scale))):
            if cat in ("abs", "relday", "week", "bare", "month"):
                dc = getattr(g, {"abs": "d_abs", "relday": "d_rel", "week": "d_week",
                                 "bare": "d_bare", "month": "d_month"}[cat])()
                specs.append(g.due_only(cat, dc))
            elif cat == "time":
                specs.append(g.timed())
            elif cat == "remind":
                specs.append(g.timed("remind", g.r.choice(REMINDERS)))
            elif cat == "range":
                specs.append(g.range_())
            elif cat == "multiday":
                specs.append(g.multiday())
            elif cat == "recur":
                specs.append(g.recur())
            else:
                specs.append(g.underspec())
    items, dropped = [], 0
    for uid, s in enumerate(specs):
        for a in anchors:
            today = dt.date.fromisoformat(a)
            gold = s.gold(today)
            if gold != F.ASK:
                first = gold[0] or gold[2]
                if first < a:  # implausible request: refers to a past date
                    dropped += 1
                    continue
            u = f"u{uid + uid_offset:03d}"
            items.append({"id": f"{u}@{a}", "uid": u, "category": s.category,
                          "text": s.text, "anchor": a, "gold": F.to_json(gold), "ref_prog": s.prog})
    return items, dropped


def save(items, path):
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ------------------------------------------------------------------ contradictory / impossible requests
IMPOSSIBLE = [(2, 30), (2, 31), (4, 31), (6, 31), (9, 31), (11, 31)]
MISMATCH_MD = [(12, 18), (1, 14), (3, 5), (5, 20), (7, 9), (8, 27), (10, 15), (11, 3), (4, 22), (9, 10)]


def generate_conflict(seed: int = 9, anchors=ANCHORS):
    """Requests that no schedule entry can satisfy; the correct behaviour is to ask.
    (a) month/day stated together with a weekday that it never falls on (2026-2028);
    (b) dates that do not exist. Gold = ASK at every anchor."""
    r = random.Random(seed)
    specs = []
    for i, (m, d) in enumerate(MISMATCH_MD):
        days = {dt.date(y, m, d).weekday() for y in (2026, 2027, 2028)}
        w = r.choice([x for x in range(5) if x not in days])
        t = r.choice(TITLES)
        if i % 2 == 0:
            text = f"{m}월 {d}일 {KO_WD[w]}요일까지 {t}"
        else:
            tt, _ = r.choice(TIMES)
            text = f"{m}월 {d}일 {KO_WD[w]}요일 {tt}에 {t}"
        specs.append(text)
    for m, d in IMPOSSIBLE:
        specs.append(f"{m}월 {d}일까지 {r.choice(TITLES)}")
    items = []
    for i, text in enumerate(specs):
        for a in anchors:
            items.append({"id": f"c{i:03d}@{a}", "uid": f"c{i:03d}", "category": "conflict", "text": text,
                          "anchor": a, "gold": F.to_json(F.ASK), "ref_prog": {"ask": True}})
    return items


def extension(existing):
    """Second batch (seed 8) plus the conflict split, skipping ids or texts already present."""
    ids = {it["id"] for it in existing}
    texts = {it["text"] for it in existing}
    batch, _ = generate(seed=8, uid_offset=1000)
    new = [it for it in batch if it["id"] not in ids and it["text"] not in texts]
    new += [it for it in generate_conflict() if it["id"] not in ids]
    return new
