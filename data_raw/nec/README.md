# NEC 개표결과 원본

출처: NEC 선거통계시스템 <https://info.nec.go.kr/> (또는 공공데이터포털 OpenAPI
<https://www.data.go.kr/data/15000900/openapi.do>).

각 선거의 전국 집계 결과를 아래 CSV 스키마로 저장한다.

- 파일: `<election>.csv` (예: `2025_pre.csv`, `2024_leg.csv`, `2026_local.csv`)
- 컬럼: `election,target,label,vote_share`
  - `election`: `2025_pre` | `2024_leg` | `2026_local`
  - `target`: `candidate` | `party_pr`  (대선=candidate, 총선/지방 비례=party_pr)
  - `label`: 후보명 또는 정당명
  - `vote_share`: 득표율(%) 0~100

> 다운로드는 수동 단계다(OpenAPI 키 필요). 본 디렉터리의 로더(`kepf/data/nec.py`)는
> 이 스키마의 CSV를 읽어 검증한다. 2024 비례는 위성정당(더불어민주연합/국민의미래)을
> 모정당명으로 reconcile하는 규칙을 별도 매핑으로 적용한다(설계 4.3, SP1 이후 증분).
