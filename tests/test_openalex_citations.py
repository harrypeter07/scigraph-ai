"""Contract checks for external OpenAlex historical citation verification."""
import asyncio

from api.openalex_client import OpenAlexClient, OpenAlexValidationError


def test_grouped_citation_lookup_returns_explicit_zero_years(tmp_path, monkeypatch):
    captured = {}

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"group_by": [{"key": "2019", "count": 4}, {"key": "2021", "count": 2}]}

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def get(self, url, *, params, headers):
            captured.update(url=url, params=params, headers=headers)
            return Response()

    monkeypatch.setattr("api.openalex_client.httpx.AsyncClient", lambda **_: Client())
    client = OpenAlexClient(cache_dir=tmp_path)
    actual = asyncio.run(client.get_citation_counts_by_year("https://openalex.org/W123", 2019, 2021))

    assert actual == [
        {"year": 2019, "cited_by_count": 4},
        {"year": 2020, "cited_by_count": 0},
        {"year": 2021, "cited_by_count": 2},
    ]
    assert captured["url"].endswith("/works")
    assert captured["params"] == {
        "filter": "cites:W123,from_publication_date:2019-01-01,to_publication_date:2021-12-31",
        "group_by": "publication_year",
        "per_page": 100,
    }


def test_grouped_citation_lookup_rejects_invalid_ranges(tmp_path):
    client = OpenAlexClient(cache_dir=tmp_path)
    try:
        asyncio.run(client.get_citation_counts_by_year("W123", 2021, 2019))
    except OpenAlexValidationError:
        pass
    else:
        raise AssertionError("Invalid citation-year range should be rejected")
