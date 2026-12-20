import json

import pytest

from stroke_ai.openneuro.client import OpenNeuroClient, OpenNeuroError


class Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_graphql_returns_partial_data_with_errors(monkeypatch) -> None:
    payload = {"data": {"datasets": {"edges": []}}, "errors": [{"message": "snapshot missing"}]}
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: Response(payload))
    assert OpenNeuroClient().graphql("query") == {"datasets": {"edges": []}}


def test_graphql_raises_when_errors_have_no_data(monkeypatch) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: Response({"errors": [{"message": "failed"}]}),
    )
    with pytest.raises(OpenNeuroError, match="failed"):
        OpenNeuroClient(retries=0).graphql("query")


def test_datasets_skips_null_partial_edges(monkeypatch) -> None:
    payload = {
        "data": {
            "datasets": {
                "edges": [None, {"node": {"id": "ds000001", "latestSnapshot": {}}}],
                "pageInfo": {"hasNextPage": False, "endCursor": None},
            }
        },
        "errors": [{"message": "snapshot missing"}],
    }
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: Response(payload))
    assert [node["id"] for node in OpenNeuroClient().datasets()] == ["ds000001"]
