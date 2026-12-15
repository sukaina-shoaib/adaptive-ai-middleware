import pytest


@pytest.fixture(autouse=True)
def isolate_optional_model(monkeypatch):
    # Unit tests use dictionary mode or an explicit test double.
    # Real ONNX accuracy is measured separately by benchmark_spelling.py.
    monkeypatch.delenv('ASKLY_SPELL_MODEL', raising=False)
