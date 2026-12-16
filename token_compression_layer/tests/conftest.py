import pytest

@pytest.fixture(autouse=True)
def no_checkpoint_download_during_unit_tests(monkeypatch):
    """Unit tests are reproducible without network or a GPU. Real inference is
    measured separately by kaggle_benchmark.py."""
    import askly_layer.neural_factoring as neural
    def not_available():
        raise ImportError('unit test checkpoint loading disabled')
    monkeypatch.setattr(neural, '_models', not_available)
