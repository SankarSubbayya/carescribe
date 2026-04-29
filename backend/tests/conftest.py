"""Pytest bootstrap for the agent-wiki backend tests.

The `librarian` Pydantic AI agent in `servicers/wiki.py` is
constructed at module import time and instantiates an OpenAI
provider pointed at the TokenRouter gateway. `OpenAIProvider`
tolerates an empty API key at construction time, but to mirror
the production environment we still set placeholders here.
Tests replace the model with a scripted `FunctionModel` before
any real network call is made.

We also set placeholders for the RunPod / MedGemma reviewer
configuration so the `clinical_reviewer` tool's "missing env
var" branch isn't accidentally exercised in tests that meant
to mock the HTTP call.
"""
import os

os.environ.setdefault("TOKEN_ROUTER_API_KEY", "test-placeholder")
os.environ.setdefault("RUNPOD_API_KEY", "test-placeholder")
os.environ.setdefault(
    "RUNPOD_MEDGEMMA_ENDPOINT_ID", "test-endpoint"
)
os.environ.setdefault(
    "RUNPOD_MEDGEMMA_MODEL", "google/medgemma-4b-it"
)
