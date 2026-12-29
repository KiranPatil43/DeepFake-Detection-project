/**
 * Typed client for GET /api/v1/health.
 *
 * All HTTP requests live in this module. The base URL comes from
 * VITE_API_BASE_URL (see frontend/.env.example) and falls back to the local
 * default, so the page works with no .env.local file.
 */

export interface HealthResponse {
  status: "ok";
  api_version: "v1";
  device: "cpu";
  model_status: "not_loaded" | "loaded";
}

/**
 * - "online": the response matched the exact Part 01 contract.
 * - "offline": timeout or network failure — the service is unreachable.
 * - "unexpected": non-200 response, malformed JSON, or invalid fields.
 */
export type HealthCheckResult =
  | { kind: "online"; health: HealthResponse }
  | { kind: "offline" }
  | { kind: "unexpected" };

const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000/api/v1";
const TIMEOUT_MS = 5000;

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL?.trim();
  const baseUrl = configured ? configured : DEFAULT_API_BASE_URL;
  return baseUrl.replace(/\/+$/, "");
}

function isHealthResponse(value: unknown): value is HealthResponse {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return false;
  }
  const record = value as Record<string, unknown>;
  // Strict Part 01 contract: exactly these four fields, exactly these values.
  if (Object.keys(record).length !== 4) {
    return false;
  }
  return (
    record.status === "ok" &&
    record.api_version === "v1" &&
    record.device === "cpu" &&
    (record.model_status === "not_loaded" || record.model_status === "loaded")
  );
}

export async function checkBackendHealth(): Promise<HealthCheckResult> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(`${getApiBaseUrl()}/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });
    if (!response.ok) {
      return { kind: "unexpected" };
    }
    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      return { kind: "unexpected" };
    }
    if (!isHealthResponse(payload)) {
      return { kind: "unexpected" };
    }
    return { kind: "online", health: payload };
  } catch {
    // Timeout (abort) or network failure: the backend is unreachable.
    return { kind: "offline" };
  } finally {
    window.clearTimeout(timeoutId);
  }
}