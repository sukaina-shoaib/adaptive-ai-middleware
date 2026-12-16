
import asyncio
import pytest

from model_routing_layer.router import ModelRouter
from parallel_dispatch_layer.dispatcher import ParallelDispatcher


class TestAdapter:

    async def generate(self, route, prompt):

        if prompt == "FAIL":
            raise RuntimeError("Simulated failure")

        await asyncio.sleep(0.01)

        return {
            "text": "Generated: " + prompt,
            "usage": {}
        }


def make_unit(uid, prompt="Test", types=None, deps=None):

    return {
        "unit_id": uid,
        "prompt": prompt,
        "output_types": types or ["text"],
        "atomic": False,
        "dependencies": deps or []
    }


def make_packet(units):

    return {
        "contract_version": "3.0",
        "request_id": "TEST",
        "compression_units": units
    }


def dispatch(units):

    packet = ModelRouter().route(make_packet(units))

    return asyncio.run(
        ParallelDispatcher(TestAdapter()).dispatch(packet)
    )


def test_model_routing():

    packet = make_packet([
        make_unit("G1", types=["code", "text"]),
        make_unit("G2", types=["text"]),
        make_unit("G3", types=["image"]),
        make_unit("G4", types=["diagram"]),
        make_unit("G5", types=["chart"])
    ])

    result = ModelRouter().route(packet)

    providers = [
        u["route"]["provider"]
        for u in result["compression_units"]
    ]

    assert providers == [
        "groq", "gemini", "cloudflare", "groq", "gemini"
    ]


def test_independent_groups():

    result = dispatch([
        make_unit("G1"),
        make_unit("G2"),
        make_unit("G3")
    ])

    assert all(
        r["status"] == "completed"
        for r in result["results"]
    )


def test_dependency_context():

    result = dispatch([
        make_unit("G1", "Parent"),
        make_unit("G2", "Child", deps=["G1"])
    ])

    assert "Generated: Parent" in (
        result["results"][1]["output"]["text"]
    )


def test_unknown_dependency():

    with pytest.raises(ValueError):
        dispatch([
            make_unit("G1", deps=["G99"])
        ])


def test_cyclic_dependency():

    with pytest.raises(ValueError):
        dispatch([
            make_unit("G1", deps=["G2"]),
            make_unit("G2", deps=["G1"])
        ])


def test_failure_isolation():

    result = dispatch([
        make_unit("G1", "FAIL"),
        make_unit("G2", deps=["G1"]),
        make_unit("G3")
    ])

    statuses = [
        r["status"] for r in result["results"]
    ]

    assert statuses == [
        "failed", "blocked", "completed"
    ]


def test_duplicate_ids():

    with pytest.raises(ValueError):
        dispatch([
            make_unit("G1"),
            make_unit("G1")
        ])


def test_invalid_contract():

    with pytest.raises(ValueError):
        ModelRouter().route({
            "contract_version": "1.0"
        })
