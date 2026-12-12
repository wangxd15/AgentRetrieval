import assert from "node:assert/strict";
import test from "node:test";
import type { NormalizedCorpusDoc } from "../src/contracts/storage.ts";
import {
  ByteExactSpatialStore as FacadeByteExactSpatialStore,
  computeReadReceipt as facadeComputeReadReceipt,
  indexDocumentToSpatialRecords as facadeIndexDocumentToSpatialRecords,
  verifyReceiptRecord as facadeVerifyReceiptRecord,
} from "../src/storage/byte-tree-store.ts";
import {
  computeReadReceipt,
  tokenizeLexicalText,
  verifyReceiptRecord,
} from "../src/storage/byte-utils.ts";
import { extractStage1DocNavigationInfo } from "../src/storage/navigation.ts";
import {
  ConversationDocumentParser,
  DEFAULT_DOCUMENT_PARSER_REGISTRY,
  DocumentParserRegistry,
  FlatTextDocumentParser,
  indexDocumentToSpatialRecords,
  JsonDocumentParser,
  MarkdownDocumentParser,
  type DocumentParser,
} from "../src/storage/parsers/registry.ts";
import { ByteExactSpatialStore } from "../src/storage/spatial-store.ts";

test("[Storage-Modular-1] Direct modular exports and byte-tree-store barrel facade refer to identical implementations", () => {
  assert.equal(ByteExactSpatialStore, FacadeByteExactSpatialStore);
  assert.equal(indexDocumentToSpatialRecords, facadeIndexDocumentToSpatialRecords);
  assert.equal(computeReadReceipt, facadeComputeReadReceipt);
  assert.equal(verifyReceiptRecord, facadeVerifyReceiptRecord);

  const builtInNames = DEFAULT_DOCUMENT_PARSER_REGISTRY.listParsers().map((p) => p.name);
  assert.deepEqual(builtInNames, ["markdown", "json_doc", "ai_conversation", "flat_text"]);
  assert.ok(tokenizeLexicalText("AgentRetrieval-V3 中文测试").includes("agentretrieval-v3"));

  const nav = extractStage1DocNavigationInfo({
    docId: "doc_nav_1",
    nativeMetadata: { source_type: "paper", doc_kind: "research" },
  });
  assert.equal(nav?.doc_kind, "research");
  assert.equal(nav?.canonical_metadata?.source_type, "paper");
});

test("[Storage-Modular-2] Pluggable DocumentParserRegistry supports custom section parsers with byte-exact ReadReceipt verification", () => {
  class IniSectionParser implements DocumentParser {
    readonly name = "ini_section_custom";
    readonly docTypes = ["FLAT_TEXT"] as const;

    canParse(doc: NormalizedCorpusDoc): boolean {
      return doc.doc_type === "FLAT_TEXT" && Boolean(doc.raw_utf8_text.includes("[section_"));
    }

    parse(rawBuffer: Buffer, doc: NormalizedCorpusDoc, rootNodeId: string) {
      const text = rawBuffer.toString("utf-8");
      const matches = [...text.matchAll(/^\[(section_[^\]]+)\]/gm)];
      const sections = matches.map((m, idx) => {
        const startByte = Buffer.byteLength(text.slice(0, m.index ?? 0), "utf-8");
        const nextIdx = idx + 1 < matches.length ? (matches[idx + 1]!.index ?? text.length) : text.length;
        const endByte = Buffer.byteLength(text.slice(0, nextIdx), "utf-8");
        return {
          nodeId: `${doc.doc_id}::sec_${idx + 1}`,
          nodeType: "SECTION" as const,
          level: 1,
          title: m[1]!,
          startByte,
          endByte,
          parentNodeId: rootNodeId,
          isDerived: false,
        };
      });
      return { sections };
    }
  }

  const registry = new DocumentParserRegistry([
    new MarkdownDocumentParser(),
    new JsonDocumentParser(),
    new ConversationDocumentParser(),
    new FlatTextDocumentParser(),
  ]);
  registry.register(new IniSectionParser());

  const doc: NormalizedCorpusDoc = {
    benchmark_id: "unit_custom_parser",
    doc_id: "ini_doc_1",
    source_uri: "file://config.ini",
    doc_type: "FLAT_TEXT",
    title: "Service Config",
    raw_utf8_text: "[section_alpha]\nhost=127.0.0.1\n\n[section_beta]\nport=8089\n",
  };

  const store = new ByteExactSpatialStore([doc], { parserRegistry: registry });
  const stored = store.getDocument("ini_doc_1");
  assert.ok(stored);
  assert.equal(stored.orderedNodeIds.length, 3);

  const readBeta = store.readNode({
    action: "READ_SECTION_SUBTREE",
    doc_id: "ini_doc_1",
    section_id: "ini_doc_1::sec_2",
  });
  assert.equal(readBeta.found, true);
  assert.match(readBeta.utf8_text, /port=8089/);
  assert.ok(readBeta.receipt);
  const verification = store.verifyReceipt(readBeta.receipt.receipt_id, "ini_doc_1");
  assert.equal(verification.valid, true);
});

test("[Storage-Modular-3] Deterministic ReadReceipt SHA-256 & node layout parity across all 4 built-in doc types", () => {
  const docs: NormalizedCorpusDoc[] = [
    {
      benchmark_id: "parity",
      doc_id: "d_md",
      source_uri: "file://a.md",
      doc_type: "MARKDOWN",
      title: "MD Doc",
      raw_utf8_text: "---\nauthor: alice\n---\n# Intro\nHello UTF-8 世界。\n\n## Details\nBody text.\n",
    },
    {
      benchmark_id: "parity",
      doc_id: "d_json",
      source_uri: "file://b.json",
      doc_type: "JSON_DOC",
      title: "JSON Doc",
      raw_utf8_text: '{"status": "ok", "metrics": {"latency_ms": 12}}',
    },
    {
      benchmark_id: "parity",
      doc_id: "d_conv",
      source_uri: "file://c.txt",
      doc_type: "AI_CONVERSATION",
      title: "Conv Doc",
      raw_utf8_text: "User: What is the port?\nAssistant: Port is 8089.\n",
      conversation_lineage: [
        { msg_id: "m1", parent_msg_id: null, role: "user", raw_utf8_text: "User: What is the port?" },
        { msg_id: "m2", parent_msg_id: "m1", role: "assistant", raw_utf8_text: "Assistant: Port is 8089." },
      ],
    },
    {
      benchmark_id: "parity",
      doc_id: "d_flat",
      source_uri: "file://d.txt",
      doc_type: "FLAT_TEXT",
      title: "Flat Doc",
      raw_utf8_text: "Plain document body with exact UTF-8 byte range.",
    },
  ];

  const directStore = new ByteExactSpatialStore(docs);
  const facadeStore = new FacadeByteExactSpatialStore(docs);
  assert.equal(directStore.corpusVersion, facadeStore.corpusVersion);

  for (const d of docs) {
    const a = directStore.readNode({ action: "READ_SECTION_SUBTREE", doc_id: d.doc_id });
    const b = facadeStore.readNode({ action: "READ_SECTION_SUBTREE", doc_id: d.doc_id });
    assert.equal(a.found, true);
    assert.equal(a.utf8_text, b.utf8_text);
    assert.deepEqual(a.section_outline, b.section_outline);
    assert.equal(a.receipt?.sha256_prefix, b.receipt?.sha256_prefix);
    assert.equal(a.receipt?.receipt_id, b.receipt?.receipt_id);
  }
});
