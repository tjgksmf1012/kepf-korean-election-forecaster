import re
from datetime import date


# =========================
# 조사일자 파서
# =========================
def _yy(y: int) -> int:
    return 2000 + int(y)


def _nums(token: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", token)]


def _parse_full(token: str) -> date:
    n = _nums(token)
    return date(_yy(n[0]), n[1], n[2])


def _parse_partial(token: str, start: date) -> date:
    n = _nums(token)
    if len(n) >= 3:
        return date(_yy(n[0]), n[1], n[2])
    if len(n) == 2:
        m, d = n
        y = start.year + (1 if m < start.month else 0)
        return date(y, m, d)
    d = n[0]
    m, y = start.month, start.year
    if d < start.day:
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return date(y, m, d)


def parse_field_dates(raw: str) -> tuple[date, date]:
    """조사일자 문자열 → (시작일, 종료일). 단일일자는 (d, d).

    '~'와 '/'는 모두 시작/종료 구분자로 쓰인다(데이터상 '/'가 연도경계
    완전날짜뿐 아니라 부분 종료일도 구분함). 종료 토큰은 _parse_partial로
    처리하여 숫자 3개면 완전날짜, 그 이하면 시작일 기준 부분날짜로 본다.
    """
    s = str(raw).strip().replace("..", ".")
    sep = "/" if "/" in s else ("~" if "~" in s else None)
    if sep is None:
        d = _parse_full(s)
        return d, d
    a, b = s.split(sep, 1)
    start = _parse_full(a)
    return start, _parse_partial(b, start)


# =========================
# 조사방법(mode-mix) 파서
# =========================
_MODE_RE = re.compile(r"(유선|무선)?\s*(ARS|전화면접)\s*\(\s*([\d.]+)\s*\)")


def parse_mode(raw: str) -> dict[str, float | None]:
    """조사방법 문자열 → mode-mix 비율(0~1). 파싱 실패 시 None."""
    comps = _MODE_RE.findall(str(raw))
    ars = interview = wired = wireless = total = 0.0
    for line, method, pct in comps:
        p = float(pct)
        total += p
        if method == "ARS":
            ars += p
        else:
            interview += p
        if line == "유선":
            wired += p
        elif line == "무선":
            wireless += p
    if total <= 0:
        return {"ars_share": None, "interview_share": None,
                "wired_share": None, "wireless_share": None}
    return {
        "ars_share": ars / total,
        "interview_share": interview / total,
        "wired_share": wired / total,
        "wireless_share": wireless / total,
    }


# =========================
# MoE / 숫자 파서
# =========================
def parse_number(raw) -> float | None:
    """'-'/공백/None → None, 그 외 숫자로."""
    if raw is None:
        return None
    s = str(raw).strip()
    if s in ("", "-", "—", "–"):
        return None
    cleaned = re.sub(r"[^\d.\-]", "", s)
    if cleaned in ("", "-", ".", "-."):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_moe(raw) -> float | None:
    """'±3.1' → 3.1."""
    val = parse_number(raw)
    return abs(val) if val is not None else None
