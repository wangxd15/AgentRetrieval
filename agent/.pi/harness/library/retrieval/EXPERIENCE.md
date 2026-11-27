# Harness² & Pi-Harness-RSI Experience Library (`retrieval` domain)

> Managed by the outer-loop `Propose (INV/DOM) -> Probe -> Compose -> Select -> Reflect` pipeline.
> New `<experience>` rules matching an existing `cue` automatically supersede older entries. Multi-component non-isolated edits are marked `confounded` and excluded from lesson extraction.

<edits>
<!-- Component-level diff attribution ledger: helped | hurt | no_observed_effect | confounded -->
- [baseline-init] component=`AGENTS.md + .pi/skills/*` status=`helped` note="Decoupled monolithic prompt into thin AGENTS.md kernel (<=250 tokens) + 3 on-demand skills with post-phase context folding."
</edits>

<experience>
- cue: "Question asks WHY a transition, architectural switch (Plan A -> Plan B), or persona preference shift occurred"
  lesson: "Load `.pi/skills/query-decomposition/SKILL.md` at Turn 1 to instantiate upstream definition slots (?def_A, ?def_B) before searching causal keywords."
  evidence: "Prevents [F1] lexical zero-hit caused by unverified causal keyword guessing."
- cue: "Retrieved chunks contain homonym project/entity names across multiple documents or conflicting historical values across sessions"
  lesson: "Load `.pi/skills/entity-wiki-card/SKILL.md` to enforce LINK/ADD/UNRESOLVED resolution and tag timeline states as CURRENT_ACTIVE vs SUPERSEDED."
  evidence: "Eliminates [F4] homonym entity conflation and [F5] outdated state overwrite."
</experience>
