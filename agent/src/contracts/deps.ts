/**
 * Local dependency bridge for TypeBox and Pi-AI utilities.
 *
 * Resolves cleanly in BOTH:
 * 1. `@earendil-works/pi-coding-agent` DefaultResourceLoader (jiti runtime)
 * 2. Standalone Node.js v26 native TypeScript execution (`node --test`, `node session-runner.ts`)
 * without modifying the global symlinked `node_modules`.
 */

export {
  Type,
  type Static,
  type TSchema,
  type TObject,
} from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/typebox/build/index.mjs";

export { Value } from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/typebox/build/value/index.mjs";

export { StringEnum } from "../../node_modules/@earendil-works/pi-coding-agent/node_modules/@earendil-works/pi-ai/dist/index.js";
