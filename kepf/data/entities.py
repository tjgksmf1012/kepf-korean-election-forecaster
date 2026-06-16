import re

# 같은 회사의 표기 변형 → 표준명. 데이터에서 발견될 때마다 추가.
_ALIAS: dict[str, str] = {
    "케이에스오아이": "KSOI(한국사회여론연구소)",
    "입소스 주식회사": "입소스",
}


def _canon_one(s: str) -> str:
    s = re.sub(r"^\(주\)\s*", "", s)
    s = re.sub(r"\s*\(주\)$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return _ALIAS.get(s, s)


def normalize_pollster(raw: str) -> str:
    """기관명 표기 정규화: '(주)' 제거, 공백 정리, 별칭 통일.

    공동조사(컨소시엄, 'A, B')는 멤버를 각각 정규화 후 정렬·재결합해 표기·순서
    차이를 통합한다(예: 'A,B'/'A, B'/'B, A' → 동일).
    """
    s = str(raw).strip()
    if "," in s:
        members = sorted(_canon_one(p) for p in s.split(",") if p.strip())
        return ", ".join(members)
    return _canon_one(s)
