from datetime import date

from pydantic import BaseModel, Field, model_validator


class PollObs(BaseModel):
    """한 여론조사의 한 정당 관측치(long-format 한 행)."""
    reg_no: int
    pollster: str
    pollster_raw: str
    client: str
    field_start: date
    field_end: date
    field_mid: date
    mode_raw: str
    ars_share: float | None
    interview_share: float | None
    wired_share: float | None
    wireless_share: float | None
    frame: str
    n: int = Field(gt=0)
    contact_rate: float | None
    response_rate: float | None
    moe: float | None
    source_sheet: str
    party: str
    support: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_dates(self):
        if self.field_end < self.field_start:
            raise ValueError("field_end < field_start")
        return self


class ElectionResult(BaseModel):
    """NEC 개표결과 한 행."""
    election: str        # e.g. "2025_pre", "2024_leg", "2026_local"
    target: str          # "candidate" | "party_pr"
    label: str           # 후보명 또는 정당명
    vote_share: float = Field(ge=0, le=100)
