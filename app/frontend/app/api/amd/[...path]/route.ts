import { NextRequest } from "next/server";

const configuredBackend = process.env.MUSIC_DIRECTOR_API_URL ?? "http://127.0.0.1:8020";
const BACKEND = /^https?:\/\//.test(configuredBackend)
  ? configuredBackend
  : `http://${configuredBackend}`;

const READ_CACHE_TTL_MS = 1800;
const MAX_READ_CACHE_ENTRIES = 48;

type BufferedProxyResponse = {
  body: Uint8Array;
  expiresAt: number;
  headers: Array<[string, string]>;
  status: number;
};

const readCache = new Map<string, BufferedProxyResponse>();
const readInFlight = new Map<string, Promise<BufferedProxyResponse>>();
let readEpoch = 0;

function outgoingHeaders(response: Response) {
  const outgoing = new Headers();
  for (const name of [
    "content-type",
    "content-disposition",
    "accept-ranges",
    "content-range",
    "content-length",
    "etag",
    "last-modified",
    "cache-control",
  ]) {
    const value = response.headers.get(name);
    if (value) outgoing.set(name, value);
  }
  return outgoing;
}

function bufferedResponse(entry: BufferedProxyResponse) {
  return new Response(entry.body.slice(), {
    status: entry.status,
    headers: new Headers(entry.headers),
  });
}

function isCacheableRead(request: NextRequest, path: string[]) {
  if (request.method !== "GET") return false;
  if (request.headers.has("range") || request.headers.has("if-none-match") || request.headers.has("if-modified-since")) return false;
  const joined = path.join("/");
  return joined === "health"
    || joined === "projects/summaries"
    || joined === "projects/trash"
    || (path.length === 2 && path[0] === "projects");
}

function trimReadCache(now: number) {
  for (const [key, entry] of readCache) {
    if (entry.expiresAt <= now) readCache.delete(key);
  }
  while (readCache.size > MAX_READ_CACHE_ENTRIES) {
    const oldest = readCache.keys().next().value as string | undefined;
    if (!oldest) break;
    readCache.delete(oldest);
  }
}

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const upstream = new URL(`/api/${path.join("/")}`, BACKEND);
  upstream.search = request.nextUrl.search;
  const headers = new Headers();
  for (const name of ["content-type", "range", "if-none-match", "if-modified-since"]) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }

  const hasBody = !["GET", "HEAD"].includes(request.method);
  if (hasBody) {
    readEpoch += 1;
    readCache.clear();
  }
  try {
    if (isCacheableRead(request, path)) {
      const cacheKey = upstream.toString();
      const now = Date.now();
      trimReadCache(now);
      const cached = readCache.get(cacheKey);
      if (cached && cached.expiresAt > now) return bufferedResponse(cached);

      let pending = readInFlight.get(cacheKey);
      if (!pending) {
        const epoch = readEpoch;
        pending = (async () => {
          const response = await fetch(upstream, {
            method: "GET",
            headers,
            cache: "no-store",
          });
          const result: BufferedProxyResponse = {
            body: new Uint8Array(await response.arrayBuffer()),
            expiresAt: Date.now() + READ_CACHE_TTL_MS,
            headers: Array.from(outgoingHeaders(response).entries()),
            status: response.status,
          };
          if (response.ok && epoch === readEpoch) readCache.set(cacheKey, result);
          return result;
        })();
        readInFlight.set(cacheKey, pending);
        pending.finally(() => {
          if (readInFlight.get(cacheKey) === pending) readInFlight.delete(cacheKey);
        }).catch(() => undefined);
      }
      return bufferedResponse(await pending);
    }

    const response = await fetch(upstream, {
      method: request.method,
      headers,
      body: hasBody ? await request.arrayBuffer() : undefined,
      cache: "no-store",
    });
    return new Response(response.body, { status: response.status, headers: outgoingHeaders(response) });
  } catch {
    return Response.json(
      { detail: { code: "BACKEND_UNREACHABLE", reason: `FastAPI is not reachable at ${BACKEND}` } },
      { status: 503 },
    );
  }
}

export const GET = proxy;
export const HEAD = proxy;
export const POST = proxy;
export const PATCH = proxy;
export const PUT = proxy;
export const DELETE = proxy;
