/**
 * Common Contract Primitives & Schema Validator (`contracts/common.ts`)
 */

import { Value, type Static, type TSchema } from "./deps.ts";

export { Value };

export const SCHEMA_VERSION = "1.5.0" as const;

export function validateContract<T extends TSchema>(schema: T, payload: unknown): payload is Static<T> {
  return Value.Check(schema, payload);
}
