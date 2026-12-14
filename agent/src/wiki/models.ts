/**
 * Core intermediate data structures for the 4-pass Hippocampal Wiki compiler (`wiki/models.ts`).
 */

export type WikiScalarMeta = string | number | boolean | null;

export interface WikiCorpusDoc {
  benchmark_id: string;
  doc_id: string;
  source_uri: string;
  doc_type: "MARKDOWN" | "FLAT_TEXT" | "JSON_DOC" | "AI_CONVERSATION";
  title: string;
  raw_utf8_text: string;
  source_byte_map_json?: string;
  conversation_lineage?: unknown[];
  native_metadata?: Record<string, WikiScalarMeta>;
}

export interface SourceCatalogItem {
  refId: string;
  docId: string;
  startLine: number;
  endLine: number;
  startByte: number;
  endByte: number;
  rawExcerpt: string;
}

export function formatSourceCitation(item: SourceCatalogItem): string {
  return `[[source: ${item.docId}#L${item.startLine}-L${item.endLine} (bytes ${item.startByte}..${item.endByte})]]`;
}

export interface Pass1EntityRecord {
  canonical_name: string;
  surface_forms: string[];
  entity_type: string;
  brief_definition: string;
}

export interface Pass1EpisodicEvent {
  fact: string;
  speaker_or_actor: string;
  origin: string;
  state: string;
  rationale: string;
  raw_time_expr: string;
  iso_date: string;
  doc_id: string;
  start_line: number;
  end_line: number;
  start_byte: number;
  end_byte: number;
}

export interface Pass1ProceduralRule {
  title: string;
  trigger_condition: string;
  action_steps: string;
  exceptions_or_guardrails: string;
  doc_id: string;
  start_line: number;
  end_line: number;
  start_byte: number;
  end_byte: number;
}

export interface Pass1SemanticAttribute {
  subject: string;
  attribute: string;
  value: string;
  scope_condition: string;
  doc_id: string;
  start_line: number;
  end_line: number;
  start_byte: number;
  end_byte: number;
}

export interface Pass1UnitResult {
  unitId: string;
  windowSummary: string;
  hasSubstantiveMemory: boolean;
  entities: Pass1EntityRecord[];
  episodicEvents: Pass1EpisodicEvent[];
  proceduralRules: Pass1ProceduralRule[];
  semanticAttributes: Pass1SemanticAttribute[];
  unresolvedReferences: string[];
  indexTerms: string[];
}

export interface WikiSnapshotItem {
  claim: string;
  state: string;
  source_ref_ids: string[];
}

export interface WikiEvolutionItem {
  iso_date: string;
  display_time: string;
  event_or_change: string;
  state: string;
  actor: string;
  rationale: string;
  source_ref_ids: string[];
}

export interface WikiProcedureItem {
  condition: string;
  steps: string;
  exceptions: string;
  source_ref_ids: string[];
}

export interface WikiOpenItem {
  item: string;
  owner: string;
  deadline: string;
  source_ref_ids: string[];
}

export interface WikiSharedMediaItem {
  display_time: string;
  actor: string;
  description: string;
  source_ref_ids: string[];
}

export interface LocalWikiNode {
  nodeId: string;
  partitionKey: string;
  scopeGroup: string;
  canonicalName: string;
  entityType: string;
  aliases: string[];
  identityDefinition: string;
  disambiguationNote: string;
  currentSnapshot: WikiSnapshotItem[];
  chronologicalEvolution: WikiEvolutionItem[];
  proceduresAndExceptions: WikiProcedureItem[];
  openItems: WikiOpenItem[];
  linkedDocIds: string[];
  sourceMap: Record<string, SourceCatalogItem>;
  sharedMedia: WikiSharedMediaItem[];
}

export interface ResolvedPartitionLink {
  from_doc_id: string;
  to_doc_id: string;
  entity: string;
  note: string;
}

export interface DisambigGroupEntry {
  name: string;
  type: string;
  note: string;
  docs: string[];
}

export interface DisambigGroup {
  head: string;
  entries: DisambigGroupEntry[];
  linked_doc_ids: string[];
}
