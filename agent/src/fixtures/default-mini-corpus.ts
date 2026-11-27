/**
 * Deterministic Default Mini-Corpus Fixture (`NormalizedCorpusDoc[]`)
 *
 * Exercises all core architectural scenarios out of the box (zero external network/DB needed):
 * 1. Multi-byte UTF-8 Chinese + Emoji (`🚀`, `⚠️`) + nested Markdown `self` vs `subtree` sections.
 * 2. Multi-hop bridge (`DOC_ORIN_OVERVIEW` -> `INC-42` -> `DOC_INC_42`, where `DOC_INC_42` NEVER mentions `Orin`).
 * 3. RAGFlow `deepdoc`-style multi-row Markdown table continuation (`DOC_INC_42`).
 * 4. Counter-evidence & temporal supersession (`Plan A` approved at `2026-03-10`, retracted & superseded by `Plan B` at `2026-06-18`).
 * 5. Tri-state metadata (`DOC_GOVERNANCE_RETRACT` has `env: "prod"`, `DOC_STAGING_NOISE` has `env: "staging"`, `DOC_INC_42` omits `env`).
 * 6. `AI_CONVERSATION` lineage with `[PROPOSAL_ONLY]` vs `[CONFIRMED_FACT]`.
 */

import type { NormalizedCorpusDoc } from "../contracts/core-schemas.ts";

export const DEFAULT_MINI_CORPUS_DOCS: readonly NormalizedCorpusDoc[] = [
  {
    benchmark_id: "entqabench",
    doc_id: "DOC_ORIN_OVERVIEW",
    source_uri: "corpus://orin/project_overview.md",
    doc_type: "MARKDOWN",
    title: "Orin项目立项与网关演进纪要.md",
    native_metadata: { timestamp: "2026-05-12", department: "core-platform" },
    raw_utf8_text: [
      "# Orin 项目全局纪要 🚀",
      "本项目代号 Orin（曾用内部简称 Project-O），负责核心支付网关升级。",
      "",
      "## 1. 架构方案初审记录",
      "2026-03-10 架构评审会正式批准采用 **Plan A（Nginx Lua 动态网关）** 作为一期上线方案。",
      "",
      "### 1.1 选型背景",
      "早期团队熟悉 OpenResty 脚本生态，因此优先批准 Plan A 进入灰度。",
      "",
      "### 1.2 延期与关联事故工单",
      "⚠️ Orin 项目原定 2026 Q2 全量发布，但灰度期间关联线上严重事故工单 **INC-42** 触发紧急回滚，上线计划被迫延期两周。",
      "",
      "## 2. 待办跟踪",
      "需结合事故工单排查连接池隐患并复审网关路线。",
      "",
    ].join("\n"),
  },
  {
    benchmark_id: "entqabench",
    doc_id: "DOC_INC_42",
    source_uri: "corpus://incidents/INC-42.md",
    doc_type: "MARKDOWN",
    title: "基础设施线上事故复盘报告_INC-42.md",
    // Intentionally omits `env` metadata to verify tri-state `include_missing_metadata: true`!
    // Intentionally NEVER mentions "Orin" to verify Hop-2 LocalWindow never locks onto Hop-1 Q0 entities!
    native_metadata: { timestamp: "2026-05-09" },
    raw_utf8_text: [
      "# 事故编号 INC-42 深度复盘",
      "",
      "## 1. 故障根因分析",
      "事故 INC-42 的直接根因为：Nginx Lua 共享字典与上游连接池在每秒 8 万并发压测下触发互斥锁死锁（Connection Pool Mutex Deadlock），最终由基础网关组王工（Wang Gong）定位并紧急热修回滚。",
      "",
      "## 2. 压测分片延迟明细表",
      "| 分片节点 | 并发QPS | P99延迟(ms) | 状态备注 |",
      "| --- | --- | --- | --- |",
      "| shard-ap-01 | 20000 | 14 | 正常基线 |",
      "| shard-ap-02 | 45000 | 38 | 轻度排队 |",
      "| shard-ap-03 | 65000 | 410 | 锁竞争加剧 |",
      "| shard-ap-04 | 82000 | 5200 | 触发死锁熔断 INC-42 |",
      "| shard-eu-01 | 85000 | 5800 | 级联超时回滚 |",
      "| shard-us-01 | 90000 | 6100 | 彻底阻塞需切换新代理内核 |",
      "",
    ].join("\n"),
  },
  {
    benchmark_id: "entqabench",
    doc_id: "DOC_GOVERNANCE_RETRACT",
    source_uri: "corpus://governance/2026-06-18-decision.md",
    doc_type: "MARKDOWN",
    title: "架构委员会决议_撤回PlanA并切换PlanB.md",
    native_metadata: { timestamp: "2026-06-18", env: "prod" },
    raw_utf8_text: [
      "# 2026-06-18 架构委员会正式决议",
      "",
      "## 1. 历史批准撤回声明",
      "鉴于线上事故 INC-42 暴露出 Nginx Lua 共享内存锁在高并发下的结构性缺陷，委员会正式 **撤回（RETRACTED）** 2026-03-10 对 Orin 项目 **Plan A** 的上线批准（Plan A 状态变更为 SUPERSEDED）。",
      "",
      "## 2. 最新生效架构方案",
      "即日起 Orin 项目生产环境正式切换并批准 **Plan B（Envoy + Rust Async Proxy）** 为唯一现行有效方案 `[CURRENT_ACTIVE]`，无锁异步连接池彻底消除了死锁风险。",
      "",
    ].join("\n"),
  },
  {
    benchmark_id: "entqabench",
    doc_id: "DOC_STAGING_NOISE",
    source_uri: "corpus://staging/sandbox_notes.md",
    doc_type: "FLAT_TEXT",
    title: "测试沙箱临时实验记录.txt",
    native_metadata: { timestamp: "2026-04-01", env: "staging" },
    raw_utf8_text:
      "测试沙箱环境（staging）曾临时跑过 INC-42 模拟脚本，本记录不代表生产环境决议。",
  },
  {
    benchmark_id: "longmemeval_s",
    doc_id: "DOC_CHAT_PROPOSAL",
    source_uri: "corpus://chat/session_19.json",
    doc_type: "AI_CONVERSATION",
    title: "研发群头脑风暴对话记录_Session19",
    native_metadata: { timestamp: "2026-06-02", env: "prod" },
    conversation_lineage: [
      {
        msg_id: "m1",
        parent_msg_id: null,
        role: "user",
        timestamp: "2026-06-02T10:00:00Z",
        epistemic_hint: "PROPOSAL_ONLY",
        raw_utf8_text: "要不要在 Orin 项目里顺便试试实验性的 Plan C（纯 Wasm 边缘网关）？只是随口提议还没验证。",
      },
      {
        msg_id: "m2",
        parent_msg_id: "m1",
        role: "assistant",
        timestamp: "2026-06-02T10:01:00Z",
        epistemic_hint: "PROPOSAL_ONLY",
        raw_utf8_text: "Plan C 目前仅作为头脑风暴提议（PROPOSAL_ONLY），未立项也未获批准。",
      },
    ],
    raw_utf8_text: [
      "[2026-06-02T10:00:00Z user | PROPOSAL_ONLY]: 要不要在 Orin 项目里顺便试试实验性的 Plan C（纯 Wasm 边缘网关）？只是随口提议还没验证。",
      "[2026-06-02T10:01:00Z assistant | PROPOSAL_ONLY]: Plan C 目前仅作为头脑风暴提议（PROPOSAL_ONLY），未立项也未获批准。",
    ].join("\n"),
  },
];
