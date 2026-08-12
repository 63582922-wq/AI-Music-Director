import { NextRequest } from "next/server";

const configuredBackend = process.env.MUSIC_DIRECTOR_API_URL ?? "http://127.0.0.1:8020";
const BACKEND = /^https?:\/\//.test(configuredBackend)
  ? configuredBackend
  : `http://${configuredBackend}`;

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
  try {
    const response = await fetch(upstream, {
      method: request.method,
      headers,
      body: hasBody ? await request.arrayBuffer() : undefined,
      cache: "no-store",
    });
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
    return new Response(response.body, { status: response.status, headers: outgoing });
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
