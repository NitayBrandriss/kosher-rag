"""Check request limits and OpenAI error messages without spending quota."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import main as api  # noqa: E402
from answer import QUOTA_MESSAGE, RATE_LIMIT_MESSAGE, classify_openai_error  # noqa: E402


class FakeError(Exception):
    def __init__(self, message: str, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.body = {"error": {"code": code, "message": message}}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    assert classify_openai_error(FakeError("Rate limit reached", 429, "rate_limit_exceeded")) == "rate_limit"
    assert classify_openai_error(FakeError("You exceeded your current quota", 429, "insufficient_quota")) == "quota"

    client = TestClient(api.app)
    empty = client.post("/api/ask", json={"question": "  "})
    assert empty.status_code == 400

    too_long = client.post("/api/ask", json={"question": "א" * 501})
    assert too_long.status_code == 400

    history = [{"question": "שאלה", "answer": "תשובה"}] * 7
    too_much = client.post("/api/ask", json={"question": "ומה עם זה?", "history": history})
    assert too_much.status_code == 400

    original = api.get_answerer

    def boom(kind: str):
        def _raise(*_args, **_kwargs):
            if kind == "quota":
                raise FakeError("insufficient_quota", 429, "insufficient_quota")
            raise FakeError("rate_limit_exceeded", 429, "rate_limit_exceeded")

        return SimpleNamespace(answer=_raise)

    api.get_answerer = lambda: boom("rate_limit")  # type: ignore[method-assign]
    rate = client.post("/api/ask", json={"question": "איך מכשירים כלים?"})
    assert rate.status_code == 429
    assert rate.json()["error"] == RATE_LIMIT_MESSAGE

    api.get_answerer = lambda: boom("quota")  # type: ignore[method-assign]
    quota = client.post("/api/ask", json={"question": "איך מכשירים כלים?"})
    assert quota.status_code == 503
    assert quota.json()["error"] == QUOTA_MESSAGE

    api.get_answerer = original
    print("api error checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
