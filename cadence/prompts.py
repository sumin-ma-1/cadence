"""Prompts. The absolute-date prompt ("abs") mirrors the deployed single-prompt
assistant; the DSL prompt ("dsl") differs ONLY in how date fields are written.
Shared rules, schema and few-shot utterances are identical in both."""
from __future__ import annotations

import datetime as dt
import json

KO_WD = "월화수목금토일"

RULES = """[해석 규칙]
- '이번 주/다음 주/다다음 주 X요일'은 해당 주(월~일)의 X요일입니다.
- 연도 없는 'M월 D일', 주를 말하지 않은 'X요일'은 오늘 또는 그 이후 가장 가까운 날짜입니다.
- 'N일 뒤'는 오늘+N일, '모레'는 오늘+2일, '글피'는 오늘+3일, 'N주 뒤'는 오늘+7N일입니다.
- 'M월 말', '이번 달 말'은 그 달의 마지막 날입니다. '첫째 주 X요일'은 그 달의 첫 번째 X요일, '마지막 X요일'은 그 달의 마지막 X요일입니다.
- 'A부터 N일간'은 A부터 A+(N-1)일까지입니다.
- 시각은 24시간제 HH:MM입니다. 저녁·밤은 오후, 아침은 오전, 정오는 12:00입니다. '오후 2시부터 4시까지'처럼 뒤쪽의 오전/오후가 생략되면 앞쪽을 따릅니다.
- 마감만 있으면 due(+due_time)만 씁니다. 같은 날 시작~끝이면 start_time과 due_time을 씁니다. 여러 날에 걸치면 start와 due를 씁니다.
- 반복 일정: due는 첫 회차(오늘 또는 그 이후 첫 발생일), until은 시리즈 마지막 날, count는 횟수입니다. by_day는 여러 요일일 때만 씁니다.
- 알림: 언급이 없으면 reminder=null. 알림을 원하지 않으면 {"minutes_before": []}. 'N일/N시간/N분 전'은 minutes_before에 분 단위 정수로 씁니다(하루=1440).
- 마감 날짜를 알 수 없으면 ask=true로 하고 다른 필드는 비웁니다. 날짜를 추측하지 마세요."""

SCHEMA = """JSON 객체 하나만 출력하세요. 키: ask, title, due, due_time, start, start_time, recurrence, reminder.
recurrence는 null 또는 {"freq": "DAILY"|"WEEKLY"|"MONTHLY", "interval": 정수, "by_day": ["MO",...], "until": 날짜|null, "count": 정수|null}."""

DATE_ABS = "날짜 필드(due, start, recurrence.until)는 YYYY-MM-DD 절대 날짜로 씁니다."

DATE_DSL = """날짜 필드(due, start, recurrence.until)는 직접 계산하지 말고 아래 날짜 표현식으로 씁니다. 날짜 계산은 시스템이 합니다.
- TODAY, DAY(n): 오늘+n일
- WEEK(k,WD): k주 뒤 주(이번 주 k=0)의 WD요일
- NEXT(WD): 오늘 또는 그 이후 가장 가까운 WD요일
- DATE(M,D), DATE(M,END): 오늘 또는 그 이후 가장 가까운 M월 D일 / M월 말일
- MONTH(k,D), MONTH(k,END): k달 뒤 달(이번 달 k=0)의 D일 / 말일
- NTH(k,n,WD): k달 뒤 달의 n번째 WD요일 (n=-1은 마지막)
- MD(D): 오늘 또는 그 이후 가장 가까운 D일
- ADD(식,n,D|W|M): 식에 n일/주/달을 더함
- FIRST: 반복 규칙의 첫 회차 (due에만, 여러 요일 반복일 때)
WD는 MO TU WE TH FR SA SU 중 하나입니다."""

# few-shot (오늘 = 2026-03-04 수요일)
EXAMPLES = [
    ("다음 주 목요일 오후 3시에 공급사 미팅, 1시간 전에 알려줘",
     {"due": ("2026-03-12", "WEEK(1,TH)"), "due_time": "15:00", "reminder": {"minutes_before": [60]},
      "title": "공급사 미팅"}),
    ("매주 화요일 오전 9시 반 라인 조회, 4월 말까지",
     {"due": ("2026-03-10", "NEXT(TU)"), "due_time": "09:30", "title": "라인 조회",
      "recurrence": {"freq": "WEEKLY", "interval": 1, "by_day": [], "until": ("2026-04-30", "DATE(4,END)"),
                     "count": None}}),
    ("4월 2일부터 4일까지 전시회 참가",
     {"start": ("2026-04-02", "DATE(4,2)"), "due": ("2026-04-04", "ADD(DATE(4,2),2,D)"), "title": "전시회 참가"}),
    ("협력사 감사 준비 해야 함", {"ask": True}),
]


def _render(spec: dict, mode: str) -> dict:
    pick = 0 if mode == "abs" else 1
    if spec.get("ask"):
        return {"ask": True, "title": None, "due": None, "due_time": None, "start": None,
                "start_time": None, "recurrence": None, "reminder": None}
    out = {"ask": False, "title": spec["title"], "due": spec["due"][pick], "due_time": spec.get("due_time"),
           "start": spec["start"][pick] if "start" in spec else None, "start_time": None,
           "recurrence": None, "reminder": spec.get("reminder")}
    if "recurrence" in spec:
        r = dict(spec["recurrence"])
        r["until"] = r["until"][pick] if r["until"] else None
        out["recurrence"] = r
    return out


def system_prompt(mode: str, anchor: str, no_anchor: bool = False) -> str:
    """no_anchor=True (logical-form ablation): the prompt does not reveal today's date, so the
    logical form cannot depend on the anchor."""
    head = ["당신은 개인 업무 비서입니다. 사용자의 한 문장을 업무 일정 하나로 구조화합니다.",
            "타임존: Asia/Seoul"]
    if not no_anchor:
        today = dt.date.fromisoformat(anchor)
        head.append(f"오늘(절대 기준): {anchor} ({KO_WD[today.weekday()]}요일)")
    head += ["주는 월요일 시작입니다.", "", RULES, "",
             DATE_ABS if mode == "abs" else DATE_DSL, "", SCHEMA, "",
             "예시:" if no_anchor else "예시 (아래 예시는 오늘이 2026-03-04 수요일일 때입니다):"]
    for text, spec in EXAMPLES:
        head.append(f"입력: {text}")
        head.append("출력: " + json.dumps(_render(spec, mode), ensure_ascii=False))
    return "\n".join(head)


def messages(mode: str, text: str, anchor: str, no_anchor: bool = False):
    return [{"role": "system", "content": system_prompt(mode, anchor, no_anchor)},
            {"role": "user", "content": text}]
