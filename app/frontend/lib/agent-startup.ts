import { ApiError } from "@/lib/api";

export type AgentStartupIssue =
  | "unavailable"
  | "connection"
  | "timeout"
  | "changed"
  | "schema"
  | "unknown";

const AGENT_STARTUP_ISSUES = new Set<AgentStartupIssue>([
  "unavailable",
  "connection",
  "timeout",
  "changed",
  "schema",
  "unknown",
]);

export function parseAgentStartupIssue(value: string | null): AgentStartupIssue | null {
  if (value === "agent-unavailable") return "unavailable";
  if (value === "agent-error") return "unknown";
  return value && AGENT_STARTUP_ISSUES.has(value as AgentStartupIssue)
    ? value as AgentStartupIssue
    : null;
}

export function classifyAgentStartupError(error: unknown): AgentStartupIssue {
  if (!(error instanceof ApiError)) return error instanceof TypeError ? "connection" : "unknown";

  const code = typeof error.detail === "object"
    && error.detail
    && "code" in error.detail
    && typeof error.detail.code === "string"
    ? error.detail.code.toUpperCase()
    : "";

  if ([408, 504].includes(error.status) || code.includes("TIMEOUT")) return "timeout";
  if (error.status === 503 || code === "AGENT_ENGINE_UNAVAILABLE") return "unavailable";
  if (error.status === 502 || code.includes("CONNECTION") || code.includes("NETWORK")) return "connection";
  if (error.status === 409 || code.startsWith("RUN_PREFLIGHT_")) return "changed";
  if (error.status === 422 || code.includes("SCHEMA") || code.includes("VALIDATION")) return "schema";
  return "unknown";
}
