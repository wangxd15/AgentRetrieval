/**
 * Safe Date/Timeline & Math Compute Provider (`harness/compute-provider.ts`).
 *
 * Supplies the pluggable `ComputeProvider` interface with two implementations:
 * - `BuiltinSafeComputeProvider`: pure zero-subprocess TypeScript calendar & recursive-descent math engine.
 * - `PythonSandboxComputeProvider`: isolated `python3 -I` OS subprocess backend with automatic
 *   fallback to `BuiltinSafeComputeProvider` when Python is unavailable or errors out.
 */

import { spawn } from "node:child_process";
import { Type, StringEnum, type Static } from "../contracts/deps.ts";

export const ComputeHelperEventSchema = Type.Object(
  {
    label: Type.String({ minLength: 1 }),
    date: Type.String({ minLength: 1 }),
  },
  { additionalProperties: false },
);

export const ComputeHelperSchema = Type.Object(
  {
    operation: StringEnum(["date_diff", "date_offset", "sort_events", "eval_math"] as const),
    start_date: Type.Optional(Type.String()),
    end_date: Type.Optional(Type.String()),
    unit: Type.Optional(StringEnum(["days", "weeks", "months", "years"] as const)),
    base_date: Type.Optional(Type.String()),
    delta: Type.Optional(Type.Number()),
    events: Type.Optional(Type.Array(ComputeHelperEventSchema, { maxItems: 64 })),
    expression: Type.Optional(Type.String({ maxLength: 256 })),
  },
  { additionalProperties: false },
);
export type ComputeHelperInput = Static<typeof ComputeHelperSchema>;

export interface ComputeExecutionResult {
  ok: boolean;
  text: string;
  details: Record<string, unknown>;
}

export interface ComputeProvider {
  readonly name: string;
  execute(input: ComputeHelperInput, signal?: AbortSignal): Promise<ComputeExecutionResult>;
}

interface ParsedCalendarDate {
  ok: true;
  year: number;
  month: number;
  day: number;
  utcMs: number;
  isoDate: string;
}

const WEEKDAY_NAMES_UTC = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
] as const;

function toIsoCalendarDate(year: number, month: number, day: number): string {
  const yStr = year < 0 ? `-${String(Math.abs(year)).padStart(4, "0")}` : String(year).padStart(4, "0");
  return `${yStr}-${String(month).padStart(2, "0")}-${String(day).padStart(2, "0")}`;
}

function parseCalendarDateUtc(raw: string | undefined): ParsedCalendarDate | { ok: false; error: string } {
  const trimmed = (raw ?? "").trim();
  if (!trimmed) {
    return { ok: false, error: "Empty date string." };
  }
  const isoMatch = trimmed.match(/^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$/);
  if (isoMatch) {
    const year = Number.parseInt(isoMatch[1]!, 10);
    const month = Number.parseInt(isoMatch[2]!, 10);
    const day = Number.parseInt(isoMatch[3]!, 10);
    if (month < 1 || month > 12 || day < 1 || day > 31) {
      return { ok: false, error: `Invalid calendar month/day in '${trimmed}'.` };
    }
    const utcMs = Date.UTC(year, month - 1, day);
    const check = new Date(utcMs);
    if (
      check.getUTCFullYear() !== year ||
      check.getUTCMonth() + 1 !== month ||
      check.getUTCDate() !== day
    ) {
      return { ok: false, error: `Non-existent calendar date '${trimmed}'.` };
    }
    return {
      ok: true,
      year,
      month,
      day,
      utcMs,
      isoDate: toIsoCalendarDate(year, month, day),
    };
  }
  const parsedMs = Date.parse(trimmed);
  if (!Number.isFinite(parsedMs)) {
    return { ok: false, error: `Unparseable date string '${trimmed}'. Use YYYY-MM-DD or Month Day, Year.` };
  }
  const d = new Date(parsedMs);
  const year = d.getUTCFullYear();
  const month = d.getUTCMonth() + 1;
  const day = d.getUTCDate();
  const utcMs = Date.UTC(year, month - 1, day);
  return {
    ok: true,
    year,
    month,
    day,
    utcMs,
    isoDate: toIsoCalendarDate(year, month, day),
  };
}

function daysInUtcMonth(year: number, month1To12: number): number {
  return new Date(Date.UTC(year, month1To12, 0)).getUTCDate();
}

function computeCalendarYmdDiff(
  earlier: ParsedCalendarDate,
  later: ParsedCalendarDate,
): { years: number; months: number; days: number } {
  let years = later.year - earlier.year;
  let months = later.month - earlier.month;
  let days = later.day - earlier.day;
  if (days < 0) {
    months -= 1;
    const prevMonth = later.month === 1 ? 12 : later.month - 1;
    const prevYear = later.month === 1 ? later.year - 1 : later.year;
    days += daysInUtcMonth(prevYear, prevMonth);
  }
  if (months < 0) {
    years -= 1;
    months += 12;
  }
  return { years, months, days };
}

type MathToken =
  | { kind: "num"; value: number }
  | { kind: "id"; value: string }
  | { kind: "op"; value: string };

export function evaluateSafeMathExpression(
  expression: string,
): { ok: true; value: number } | { ok: false; error: string } {
  const src = expression.trim();
  if (!src) {
    return { ok: false, error: "Expression cannot be empty." };
  }
  const tokens: MathToken[] = [];
  let i = 0;
  while (i < src.length) {
    const ch = src[i]!;
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    const rest = src.slice(i);
    const numMatch = rest.match(/^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/);
    if (numMatch) {
      const value = Number(numMatch[0]);
      if (!Number.isFinite(value)) {
        return { ok: false, error: `Invalid numeric literal '${numMatch[0]}'.` };
      }
      tokens.push({ kind: "num", value });
      i += numMatch[0].length;
      continue;
    }
    const idMatch = rest.match(/^[A-Za-z_][A-Za-z0-9_]*/);
    if (idMatch) {
      tokens.push({ kind: "id", value: idMatch[0].toLowerCase() });
      i += idMatch[0].length;
      continue;
    }
    if ("+-*/%^(),".includes(ch)) {
      tokens.push({ kind: "op", value: ch });
      i += 1;
      continue;
    }
    return { ok: false, error: `Unsupported character '${ch}' in math expression.` };
  }

  let pos = 0;
  const peek = (): MathToken | undefined => tokens[pos];
  const consume = (): MathToken | undefined => tokens[pos++];

  const parseExpr = (): number => {
    let left = parseTerm();
    while (peek()?.kind === "op" && (peek()!.value === "+" || peek()!.value === "-")) {
      const op = consume()!.value;
      const right = parseTerm();
      left = op === "+" ? left + right : left - right;
    }
    return left;
  };

  const parseTerm = (): number => {
    let left = parsePower();
    while (peek()?.kind === "op" && (peek()!.value === "*" || peek()!.value === "/" || peek()!.value === "%")) {
      const op = consume()!.value;
      const right = parsePower();
      if ((op === "/" || op === "%") && right === 0) {
        throw new Error("Division or modulo by zero.");
      }
      left = op === "*" ? left * right : op === "/" ? left / right : left % right;
    }
    return left;
  };

  const parsePower = (): number => {
    const base = parseUnary();
    if (peek()?.kind === "op" && peek()!.value === "^") {
      consume();
      const exp = parsePower();
      return base ** exp;
    }
    return base;
  };

  const parseUnary = (): number => {
    if (peek()?.kind === "op" && (peek()!.value === "+" || peek()!.value === "-")) {
      const op = consume()!.value;
      const val = parseUnary();
      return op === "-" ? -val : val;
    }
    return parsePrimary();
  };

  const parsePrimary = (): number => {
    const tok = peek();
    if (!tok) {
      throw new Error("Unexpected end of expression.");
    }
    if (tok.kind === "num") {
      consume();
      return tok.value;
    }
    if (tok.kind === "id") {
      const name = consume()!.value;
      if (peek()?.kind === "op" && peek()!.value === "(") {
        consume();
        const args: number[] = [];
        if (!(peek()?.kind === "op" && peek()!.value === ")")) {
          args.push(parseExpr());
          while (peek()?.kind === "op" && peek()!.value === ",") {
            consume();
            args.push(parseExpr());
          }
        }
        if (!(peek()?.kind === "op" && peek()!.value === ")")) {
          throw new Error(`Missing closing ')' for function '${name}'.`);
        }
        consume();
        if (name === "abs" && args.length === 1) return Math.abs(args[0]!);
        if (name === "round" && args.length === 1) return Math.round(args[0]!);
        if (name === "floor" && args.length === 1) return Math.floor(args[0]!);
        if (name === "ceil" && args.length === 1) return Math.ceil(args[0]!);
        if (name === "sqrt" && args.length === 1) {
          if (args[0]! < 0) throw new Error("Square root of negative number.");
          return Math.sqrt(args[0]!);
        }
        if (name === "min" && args.length >= 1) return Math.min(...args);
        if (name === "max" && args.length >= 1) return Math.max(...args);
        throw new Error(`Unsupported function '${name}' or wrong argument count (${args.length}).`);
      }
      if (name === "pi") return Math.PI;
      if (name === "e") return Math.E;
      throw new Error(`Unknown identifier '${name}'.`);
    }
    if (tok.kind === "op" && tok.value === "(") {
      consume();
      const val = parseExpr();
      if (!(peek()?.kind === "op" && peek()!.value === ")")) {
        throw new Error("Missing closing ')'.");
      }
      consume();
      return val;
    }
    throw new Error(`Unexpected token '${String(tok.value)}'.`);
  };

  try {
    const val = parseExpr();
    if (pos < tokens.length) {
      return { ok: false, error: `Unexpected trailing token '${String(tokens[pos]!.value)}'.` };
    }
    if (!Number.isFinite(val)) {
      return { ok: false, error: "Result is not a finite number." };
    }
    const cleanVal = Object.is(val, -0) ? 0 : Number(val.toFixed(10));
    return { ok: true, value: cleanVal };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

export function executeComputeHelper(input: ComputeHelperInput): ComputeExecutionResult {
  if (input.operation === "date_diff") {
    const start = parseCalendarDateUtc(input.start_date);
    const end = parseCalendarDateUtc(input.end_date);
    if (!start.ok) return { ok: false, text: `[compute_helper error] start_date: ${start.error}`, details: { ok: false, error: start.error } };
    if (!end.ok) return { ok: false, text: `[compute_helper error] end_date: ${end.error}`, details: { ok: false, error: end.error } };
    const unit = input.unit ?? "days";
    const days = Math.round((end.utcMs - start.utcMs) / 86_400_000);
    const weeks = Number((days / 7).toFixed(4));
    const earlier = start.utcMs <= end.utcMs ? start : end;
    const later = start.utcMs <= end.utcMs ? end : start;
    const sign = start.utcMs <= end.utcMs ? 1 : -1;
    const cal = computeCalendarYmdDiff(earlier, later);
    const approxMonths = Number((days / 30.436875).toFixed(4));
    const approxYears = Number((days / 365.2425).toFixed(4));
    const value =
      unit === "days"
        ? days
        : unit === "weeks"
          ? weeks
          : unit === "months"
            ? sign * (cal.years * 12 + cal.months + Number((cal.days / 30.436875).toFixed(4)))
            : sign * (cal.years + Number(((cal.months * 30.436875 + cal.days) / 365.2425).toFixed(4)));
    const payload = {
      ok: true,
      operation: "date_diff",
      start_date: start.isoDate,
      end_date: end.isoDate,
      unit,
      value: Number(value.toFixed(4)),
      days,
      abs_days: Math.abs(days),
      weeks,
      approximate_months: approxMonths,
      approximate_years: approxYears,
      calendar_breakdown: `${sign < 0 ? "-" : ""}${cal.years}y ${cal.months}m ${cal.days}d`,
    };
    return {
      ok: true,
      text: `[compute_helper date_diff] ${start.isoDate} -> ${end.isoDate}: ${days} days (${Math.abs(days)} abs_days, ${weeks} weeks, calendar=${payload.calendar_breakdown}, unit(${unit})=${payload.value})`,
      details: payload,
    };
  }

  if (input.operation === "date_offset") {
    const base = parseCalendarDateUtc(input.base_date);
    if (!base.ok) return { ok: false, text: `[compute_helper error] base_date: ${base.error}`, details: { ok: false, error: base.error } };
    if (typeof input.delta !== "number" || !Number.isFinite(input.delta)) {
      return { ok: false, text: "[compute_helper error] Numeric delta is required for date_offset.", details: { ok: false } };
    }
    const unit = input.unit ?? "days";
    const intDelta = Math.trunc(input.delta);
    let resultDate: Date;
    if (unit === "days" || unit === "weeks") {
      const addDays = unit === "weeks" ? intDelta * 7 : intDelta;
      resultDate = new Date(base.utcMs + addDays * 86_400_000);
    } else if (unit === "months") {
      const totalMonths = base.year * 12 + (base.month - 1) + intDelta;
      const targetYear = Math.floor(totalMonths / 12);
      const targetMonth = ((totalMonths % 12) + 12) % 12 + 1;
      const clampedDay = Math.min(base.day, daysInUtcMonth(targetYear, targetMonth));
      resultDate = new Date(Date.UTC(targetYear, targetMonth - 1, clampedDay));
    } else {
      const targetYear = base.year + intDelta;
      const clampedDay = Math.min(base.day, daysInUtcMonth(targetYear, base.month));
      resultDate = new Date(Date.UTC(targetYear, base.month - 1, clampedDay));
    }
    const isoDate = toIsoCalendarDate(
      resultDate.getUTCFullYear(),
      resultDate.getUTCMonth() + 1,
      resultDate.getUTCDate(),
    );
    const weekday = WEEKDAY_NAMES_UTC[resultDate.getUTCDay()]!;
    const payload = {
      ok: true,
      operation: "date_offset",
      base_date: base.isoDate,
      delta: intDelta,
      unit,
      result_date: isoDate,
      weekday,
    };
    return {
      ok: true,
      text: `[compute_helper date_offset] ${base.isoDate} + (${intDelta} ${unit}) = ${isoDate} (${weekday})`,
      details: payload,
    };
  }

  if (input.operation === "sort_events") {
    const events = input.events ?? [];
    if (events.length === 0) {
      return { ok: false, text: "[compute_helper error] Non-empty events array is required for sort_events.", details: { ok: false } };
    }
    const parsedRows: Array<{ label: string; rawDate: string; isoDate: string; utcMs: number; idx: number }> = [];
    const errors: string[] = [];
    events.forEach((ev, idx) => {
      const p = parseCalendarDateUtc(ev.date);
      if (!p.ok) {
        errors.push(`event[${idx}] '${ev.label}' (${ev.date}): ${p.error}`);
      } else {
        parsedRows.push({ label: ev.label, rawDate: ev.date, isoDate: p.isoDate, utcMs: p.utcMs, idx });
      }
    });
    if (errors.length > 0) {
      return {
        ok: false,
        text: `[compute_helper error] Invalid dates in sort_events: ${errors.join("; ")}`,
        details: { ok: false, errors },
      };
    }
    const sorted = [...parsedRows].sort((a, b) => (a.utcMs !== b.utcMs ? a.utcMs - b.utcMs : a.idx - b.idx));
    const timelineLines = sorted.map((row, i) => {
      const prev = i > 0 ? sorted[i - 1]! : undefined;
      const gap = prev ? Math.round((row.utcMs - prev.utcMs) / 86_400_000) : 0;
      const gapNote = prev ? ` (+${gap} days from previous)` : "";
      return `${i + 1}. ${row.isoDate} — ${row.label}${gapNote}`;
    });
    return {
      ok: true,
      text: `[compute_helper sort_events | count=${sorted.length}]\n${timelineLines.join("\n")}`,
      details: {
        ok: true,
        operation: "sort_events",
        sorted_events: sorted.map((r) => ({ label: r.label, iso_date: r.isoDate, original_date: r.rawDate })),
      },
    };
  }

  if (input.operation === "eval_math") {
    const res = evaluateSafeMathExpression(input.expression ?? "");
    if (!res.ok) {
      return {
        ok: false,
        text: `[compute_helper error] eval_math: ${res.error}`,
        details: { ok: false, error: res.error },
      };
    }
    return {
      ok: true,
      text: `[compute_helper eval_math] ${input.expression?.trim()} = ${res.value}`,
      details: { ok: true, operation: "eval_math", expression: input.expression?.trim(), value: res.value },
    };
  }

  return { ok: false, text: "[compute_helper error] Unknown operation.", details: { ok: false } };
}

/**
 * Zero-subprocess TypeScript compute provider (instant deterministic execution).
 */
export class BuiltinSafeComputeProvider implements ComputeProvider {
  readonly name = "builtin_safe";

  async execute(input: ComputeHelperInput): Promise<ComputeExecutionResult> {
    return executeComputeHelper(input);
  }
}

const PYTHON_SANDBOX_COMPUTE_SCRIPT = String.raw`
import ast, calendar, datetime as dt, json, math, operator, re, sys

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

def parse_date(raw):
    s = (raw or "").strip()
    if not s:
        return None, "Empty date string."
    m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            parsed = dt.date(y, mo, d)
            return parsed, None
        except ValueError:
            return None, f"Invalid calendar date '{s}'."
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%B %d %Y", "%b %d %Y", "%m/%d/%Y", "%d %B %Y", "%d %b %Y"):
        try:
            return dt.datetime.strptime(s, fmt).date(), None
        except ValueError:
            pass
    try:
        cleaned = re.sub(r"Z$", "+00:00", s)
        return dt.datetime.fromisoformat(cleaned).date(), None
    except Exception:
        return None, f"Unparseable date string '{s}'. Use YYYY-MM-DD or Month Day, Year."

def cal_ymd_diff(earlier, later):
    years = later.year - earlier.year
    months = later.month - earlier.month
    days = later.day - earlier.day
    if days < 0:
        months -= 1
        pm = 12 if later.month == 1 else later.month - 1
        py = later.year - 1 if later.month == 1 else later.year
        days += calendar.monthrange(py, pm)[1]
    if months < 0:
        years -= 1
        months += 12
    return years, months, days

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
SAFE_FUNCS = {
    "abs": lambda *a: abs(a[0]) if len(a) == 1 else (_ for _ in ()).throw(ValueError("abs takes 1 arg")),
    "round": lambda *a: math.floor(a[0] + 0.5) if len(a) == 1 else (_ for _ in ()).throw(ValueError("round takes 1 arg")),
    "floor": lambda *a: math.floor(a[0]) if len(a) == 1 else (_ for _ in ()).throw(ValueError("floor takes 1 arg")),
    "ceil": lambda *a: math.ceil(a[0]) if len(a) == 1 else (_ for _ in ()).throw(ValueError("ceil takes 1 arg")),
    "sqrt": lambda *a: math.sqrt(a[0]) if len(a) == 1 and a[0] >= 0 else (_ for _ in ()).throw(ValueError("invalid sqrt")),
    "min": lambda *a: min(*a) if len(a) >= 1 else (_ for _ in ()).throw(ValueError("min requires args")),
    "max": lambda *a: max(*a) if len(a) >= 1 else (_ for _ in ()).throw(ValueError("max requires args")),
}
SAFE_CONSTS = {"pi": math.pi, "e": math.e}

def eval_ast(node):
    if isinstance(node, ast.Expression):
        return eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        k = node.id.lower()
        if k in SAFE_CONSTS:
            return SAFE_CONSTS[k]
        raise ValueError(f"Unknown identifier '{k}'.")
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPS:
        return UNARY_OPS[type(node.op)](eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
        l = eval_ast(node.left)
        r = eval_ast(node.right)
        if type(node.op) in (ast.Div, ast.Mod) and r == 0:
            raise ZeroDivisionError("Division or modulo by zero.")
        return BIN_OPS[type(node.op)](l, r)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id.lower()
        if fn in SAFE_FUNCS and not node.keywords:
            args = [eval_ast(arg) for arg in node.args]
            return float(SAFE_FUNCS[fn](*args))
        raise ValueError(f"Unsupported function '{fn}'.")
    raise ValueError("Unsupported syntax in expression.")

def num_js(x):
    r = round(float(x), 4)
    return int(r) if r.is_integer() else r

payload = json.loads(sys.stdin.read())
op = payload.get("operation")
if op == "date_diff":
    s_dt, s_err = parse_date(payload.get("start_date"))
    if s_err:
        print(json.dumps({"ok": False, "text": f"[compute_helper error] start_date: {s_err}", "details": {"ok": False, "error": s_err}}))
        sys.exit(0)
    e_dt, e_err = parse_date(payload.get("end_date"))
    if e_err:
        print(json.dumps({"ok": False, "text": f"[compute_helper error] end_date: {e_err}", "details": {"ok": False, "error": e_err}}))
        sys.exit(0)
    unit = payload.get("unit") or "days"
    days = (e_dt - s_dt).days
    weeks = num_js(days / 7.0)
    earlier, later = (s_dt, e_dt) if s_dt <= e_dt else (e_dt, s_dt)
    sign = 1 if s_dt <= e_dt else -1
    cy, cm, cd = cal_ymd_diff(earlier, later)
    approx_m = num_js(days / 30.436875)
    approx_y = num_js(days / 365.2425)
    if unit == "days":
        val = days
    elif unit == "weeks":
        val = weeks
    elif unit == "months":
        val = num_js(sign * (cy * 12 + cm + round(cd / 30.436875, 4)))
    else:
        val = num_js(sign * (cy + round((cm * 30.436875 + cd) / 365.2425, 4)))
    breakdown = f"{'-' if sign < 0 else ''}{cy}y {cm}m {cd}d"
    det = {
        "ok": True, "operation": "date_diff",
        "start_date": s_dt.isoformat(), "end_date": e_dt.isoformat(),
        "unit": unit, "value": val, "days": days, "abs_days": abs(days),
        "weeks": weeks, "approximate_months": approx_m, "approximate_years": approx_y,
        "calendar_breakdown": breakdown,
    }
    print(json.dumps({"ok": True, "text": f"[compute_helper date_diff] {s_dt.isoformat()} -> {e_dt.isoformat()}: {days} days ({abs(days)} abs_days, {weeks} weeks, calendar={breakdown}, unit({unit})={val})", "details": det}))
elif op == "date_offset":
    b_dt, b_err = parse_date(payload.get("base_date"))
    if b_err:
        print(json.dumps({"ok": False, "text": f"[compute_helper error] base_date: {b_err}", "details": {"ok": False, "error": b_err}}))
        sys.exit(0)
    delta = payload.get("delta")
    if not isinstance(delta, (int, float)) or not math.isfinite(delta):
        print(json.dumps({"ok": False, "text": "[compute_helper error] Numeric delta is required for date_offset.", "details": {"ok": False}}))
        sys.exit(0)
    unit = payload.get("unit") or "days"
    idelta = int(delta)
    if unit in ("days", "weeks"):
        res_dt = b_dt + dt.timedelta(days=idelta * (7 if unit == "weeks" else 1))
    elif unit == "months":
        tot = b_dt.year * 12 + (b_dt.month - 1) + idelta
        ty, tm = divmod(tot, 12)
        tm += 1
        res_dt = dt.date(ty, tm, min(b_dt.day, calendar.monthrange(ty, tm)[1]))
    else:
        ty = b_dt.year + idelta
        res_dt = dt.date(ty, b_dt.month, min(b_dt.day, calendar.monthrange(ty, b_dt.month)[1]))
    wd = WEEKDAYS[res_dt.weekday()]
    det = {"ok": True, "operation": "date_offset", "base_date": b_dt.isoformat(), "delta": idelta, "unit": unit, "result_date": res_dt.isoformat(), "weekday": wd}
    print(json.dumps({"ok": True, "text": f"[compute_helper date_offset] {b_dt.isoformat()} + ({idelta} {unit}) = {res_dt.isoformat()} ({wd})", "details": det}))
elif op == "sort_events":
    events = payload.get("events") or []
    if not events:
        print(json.dumps({"ok": False, "text": "[compute_helper error] Non-empty events array is required for sort_events.", "details": {"ok": False}}))
        sys.exit(0)
    rows, errs = [], []
    for i, ev in enumerate(events):
        p_dt, err = parse_date(ev.get("date"))
        if err:
            errs.append(f"event[{i}] '{ev.get('label')}' ({ev.get('date')}): {err}")
        else:
            rows.append((p_dt, i, ev.get("label"), p_dt.isoformat(), ev.get("date")))
    if errs:
        print(json.dumps({"ok": False, "text": f"[compute_helper error] Invalid dates in sort_events: {'; '.join(errs)}", "details": {"ok": False, "errors": errs}}))
        sys.exit(0)
    rows.sort(key=lambda r: (r[0], r[1]))
    lines = []
    for idx, r in enumerate(rows):
        note = f" (+{(r[0] - rows[idx - 1][0]).days} days from previous)" if idx > 0 else ""
        lines.append(f"{idx + 1}. {r[3]} — {r[2]}{note}")
    det = {"ok": True, "operation": "sort_events", "sorted_events": [{"label": r[2], "iso_date": r[3], "original_date": r[4]} for r in rows]}
    print(json.dumps({"ok": True, "text": f"[compute_helper sort_events | count={len(rows)}]\n" + "\n".join(lines), "details": det}))
elif op == "eval_math":
    expr = (payload.get("expression") or "").strip().replace("^", "**")
    if not expr:
        print(json.dumps({"ok": False, "text": "[compute_helper error] eval_math: Expression cannot be empty.", "details": {"ok": False, "error": "Expression cannot be empty."}}))
        sys.exit(0)
    try:
        val = eval_ast(ast.parse(expr, mode="eval"))
        if not math.isfinite(val):
            raise ValueError("Result is not a finite number.")
        clean = 0 if val == 0 else round(val, 10)
        if isinstance(clean, float) and clean.is_integer():
            clean = int(clean)
        det = {"ok": True, "operation": "eval_math", "expression": (payload.get("expression") or "").strip(), "value": clean}
        print(json.dumps({"ok": True, "text": f"[compute_helper eval_math] {(payload.get('expression') or '').strip()} = {clean}", "details": det}))
    except Exception as exc:
        print(json.dumps({"ok": False, "text": f"[compute_helper error] eval_math: {exc}", "details": {"ok": False, "error": str(exc)}}))
else:
    print(json.dumps({"ok": False, "text": "[compute_helper error] Unknown operation.", "details": {"ok": False}}))
`;

/**
 * Isolated OS `python3 -I` compute backend with strict AST/date whitelist and
 * deterministic fail-open fallback to `BuiltinSafeComputeProvider` when Python is unavailable.
 */
export class PythonSandboxComputeProvider implements ComputeProvider {
  readonly name = "python_sandbox";
  private readonly pythonExecutable: string;
  private readonly timeoutMs: number;
  private readonly fallback = new BuiltinSafeComputeProvider();

  constructor(options: { pythonExecutable?: string; timeoutMs?: number } = {}) {
    this.pythonExecutable = options.pythonExecutable ?? "python3";
    this.timeoutMs = options.timeoutMs ?? 3_000;
  }

  async execute(input: ComputeHelperInput, signal?: AbortSignal): Promise<ComputeExecutionResult> {
    if (signal?.aborted) {
      return { ok: false, text: "[compute_helper error] Aborted.", details: { ok: false } };
    }
    const pythonResult = await new Promise<ComputeExecutionResult | null>((resolve) => {
      let settled = false;
      const done = (val: ComputeExecutionResult | null) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        resolve(val);
      };
      let child;
      try {
        child = spawn(this.pythonExecutable, ["-I", "-c", PYTHON_SANDBOX_COMPUTE_SCRIPT], {
          stdio: ["pipe", "pipe", "pipe"],
          env: {
            PATH: process.env.PATH ?? "/usr/bin:/bin",
            PYTHONNOUSERSITE: "1",
          },
          signal,
        });
      } catch {
        done(null);
        return;
      }
      const timer = setTimeout(() => {
        child.kill("SIGKILL");
        done(null);
      }, this.timeoutMs);
      const chunks: Buffer[] = [];
      child.stdout.on("data", (c: Buffer) => chunks.push(c));
      child.on("error", () => done(null));
      child.on("close", (code) => {
        if (code !== 0) {
          done(null);
          return;
        }
        try {
          const parsed = JSON.parse(Buffer.concat(chunks).toString("utf-8")) as ComputeExecutionResult;
          if (typeof parsed?.ok === "boolean" && typeof parsed?.text === "string" && parsed?.details) {
            done(parsed);
          } else {
            done(null);
          }
        } catch {
          done(null);
        }
      });
      child.stdin.write(JSON.stringify(input));
      child.stdin.end();
    });

    if (pythonResult !== null) {
      return pythonResult;
    }
    return this.fallback.execute(input);
  }
}

export function createDefaultComputeProvider(mode: "builtin" | "python" = "builtin"): ComputeProvider {
  return mode === "python" ? new PythonSandboxComputeProvider() : new BuiltinSafeComputeProvider();
}
