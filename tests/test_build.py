from kepf.data.build import build_party_support


def test_build_writes_parquet(nesdc_sheet_path, tmp_path):
    out = tmp_path / "party_support.parquet"
    result = build_party_support(nesdc_sheet_path, out)
    assert out.exists()
    assert result["n_polls"] == 2
    assert result["n_rows"] == 12
