import re

# 표기 변형 → 표준명. 데이터에서 발견될 때마다 추가.
_ALIAS: dict[str, str] = {}


def normalize_pollster(raw: str) -> str:
    """기관명 표기 정규화: 선행/후행 '(주)' 제거, 공백 정리, 별칭 통일."""
    s = str(raw).strip()
    s = re.sub(r"^\(주\)\s*", "", s)
    s = re.sub(r"\s*\(주\)$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return _ALIAS.get(s, s)
