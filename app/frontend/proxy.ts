import { NextResponse, type NextRequest } from "next/server";

const deploymentToken = process.env.AMD_DEPLOY_ACCESS_TOKEN;
const requireAccessToken = process.env.AMD_REQUIRE_ACCESS_TOKEN === "true";

function unauthorized(message: string, status = 401) {
  return new NextResponse(message, {
    status,
    headers: {
      "cache-control": "no-store",
      ...(status === 401 ? { "www-authenticate": 'Basic realm="AI Music Director", charset="UTF-8"' } : {}),
    },
  });
}

/**
 * A single-owner deployment guard, not a multi-user identity system.
 * Render injects the token at runtime and the browser keeps it in Basic Auth;
 * no credential is bundled into the client or stored in project data.
 */
export function proxy(request: NextRequest) {
  if (!requireAccessToken) return NextResponse.next();
  if (!deploymentToken) {
    return unauthorized("Deployment access is not configured", 503);
  }
  const authorization = request.headers.get("authorization");
  const encoded = authorization?.match(/^Basic\s+(.+)$/i)?.[1];
  let password: string | null = null;
  try {
    const decoded = encoded ? atob(encoded) : "";
    const separator = decoded.indexOf(":");
    password = separator >= 0 ? decoded.slice(separator + 1) : null;
  } catch {
    password = null;
  }
  if (password !== deploymentToken) {
    return unauthorized("Authentication required");
  }
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
