"""4-Pass Wiki compilation passes & backfill subpackage."""

from agent_retrieval.wiki.passes.pass1_extract import (
    PASS1_PROMPT_SHA,
    PASS1_SYSTEM_PROMPT,
    run_pass1_extraction,
)
from agent_retrieval.wiki.passes.pass2_compile import (
    PASS2_PROMPT_SHA,
    PASS2_SYSTEM_PROMPT,
    run_pass2_partition_compilation,
)
from agent_retrieval.wiki.passes.pass3_resolve import (
    PASS3_RESOLVE_SHA,
    PASS3_RESOLVE_SYSTEM_PROMPT,
    run_pass3_cross_doc_resolution,
)
from agent_retrieval.wiki.passes.pass4_verify import (
    PASS4_REVISE_SHA,
    PASS4_REVISE_SYSTEM_PROMPT,
    PASS4_VERIFY_SHA,
    PASS4_VERIFY_SYSTEM_PROMPT,
    run_pass4_deterministic_and_adversarial_verifier,
)

__all__ = [
    "PASS1_PROMPT_SHA",
    "PASS1_SYSTEM_PROMPT",
    "PASS2_PROMPT_SHA",
    "PASS2_SYSTEM_PROMPT",
    "PASS3_RESOLVE_SHA",
    "PASS3_RESOLVE_SYSTEM_PROMPT",
    "PASS4_REVISE_SHA",
    "PASS4_REVISE_SYSTEM_PROMPT",
    "PASS4_VERIFY_SHA",
    "PASS4_VERIFY_SYSTEM_PROMPT",
    "run_pass1_extraction",
    "run_pass2_partition_compilation",
    "run_pass3_cross_doc_resolution",
    "run_pass4_deterministic_and_adversarial_verifier",
]
