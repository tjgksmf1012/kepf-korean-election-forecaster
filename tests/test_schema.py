from datetime import date

import pytest
from pydantic import ValidationError

from kepf.data.schema import ElectionResult, PollObs


def _valid_obs_kwargs():
    return dict(
        reg_no=11704, pollster="미디어리서치", pollster_raw="미디어리서치",
        client="뉴스핌", field_start=date(2023, 10, 30), field_end=date(2023, 10, 31),
        field_mid=date(2023, 10, 30), mode_raw="무선ARS(100)",
        ars_share=1.0, interview_share=0.0, wired_share=0.0, wireless_share=1.0,
        frame="무선RDD", n=1000, contact_rate=21.2, response_rate=3.0, moe=3.1,
        source_sheet="정당지지도(23.10.30~24.4.10)", party="더불어민주당", support=44.0,
    )


def test_pollobs_valid():
    obs = PollObs(**_valid_obs_kwargs())
    assert obs.field_start <= obs.field_end
    assert obs.party == "더불어민주당"


def test_pollobs_rejects_negative_n():
    kw = _valid_obs_kwargs(); kw["n"] = -5
    with pytest.raises(ValidationError):
        PollObs(**kw)


def test_pollobs_rejects_end_before_start():
    kw = _valid_obs_kwargs(); kw["field_end"] = date(2023, 10, 29)
    with pytest.raises(ValidationError):
        PollObs(**kw)


def test_election_result_valid():
    r = ElectionResult(election="2025_pre", target="candidate",
                       label="이재명", vote_share=49.4)
    assert r.vote_share == pytest.approx(49.4)
