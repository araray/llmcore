"""Read-only OpenAI contract check. No generation, uploads, or resource changes."""

import os

import pytest

from llmcore.providers.openai_provider import OpenAIProvider

pytestmark = [pytest.mark.integration, pytest.mark.live]


async def test_openai_catalog_matches_typed_and_raw_clients():
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    provider = OpenAIProvider({"max_retries": 0, "timeout": 30})
    try:
        api = provider.openapi
        models = await provider.sdk.models.list()
        response = await api.request("listModels")
        api.validate_response("listModels", response)
        typed = {entry.id for entry in models.data}
        raw = {entry["id"] for entry in response.json()["data"]}
        assert typed and raw
        if typed != raw:
            pytest.fail("The SDK and REST model catalogs differ", pytrace=False)
        # Avoid project-specific models in the retrieve request.
        if "gpt-4o" in typed:
            model = await provider.sdk.models.retrieve("gpt-4o")
            response = await api.request("retrieveModel", path={"model": "gpt-4o"})
            api.validate_response("retrieveModel", response)
            assert model.id == response.json()["id"] == "gpt-4o"
    except Exception as exc:
        # SDK error messages can contain parts of credentials or account details.
        status = getattr(exc, "status_code", None)
        pytest.fail(
            f"OpenAI catalog check failed ({type(exc).__name__}, status {status})", pytrace=False
        )
    finally:
        await provider.close()
