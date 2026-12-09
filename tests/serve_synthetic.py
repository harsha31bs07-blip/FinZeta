"""Serve the web app on the SYNTHETIC test market with the offline stand-in model (UI development only)."""

from desk.app import serve
from desk.llm import LLM
from desk.pipeline import Desk

from .synthetic import fake_llm, market

if __name__ == "__main__":
    d = Desk(market(), LLM(fake=fake_llm), workers=2)
    d.run_all(emit=lambda m: None)
    serve(d, port=7861)
