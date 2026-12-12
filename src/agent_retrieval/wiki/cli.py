"""Standalone CLI entry point for the Hippocampal Entity-Wiki compiler (`python -m agent_retrieval.wiki.cli`)."""

from __future__ import annotations

from agent_retrieval.wiki.compiler import main

if __name__ == "__main__":
    raise SystemExit(main())
