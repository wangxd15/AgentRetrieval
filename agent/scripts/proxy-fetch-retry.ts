/**
 * Shared proxy/gateway transient fetch retry installer for offline eval & scoring CLI scripts.
 *
 * Retries transient HTTP 400 (`moderation_unavailable`) and HTTP 503 (`No available accounts`)
 * responses on `/chat/completions` and `/responses` POST calls without touching local/JEV calls.
 */

let proxyFetchRetryInstalled = false;

export function installTransientProxyFetchRetry(): void {
  if (proxyFetchRetryInstalled) return;
  proxyFetchRetryInstalled = true;
  const origFetch = globalThis.fetch;
  if (typeof origFetch !== "function") return;
  const retryDelaysMs = [1500, 3000, 5000, 8000, 12000];

  globalThis.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const urlStr =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    const method = (init?.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase();
    const isLlmPost =
      method === "POST" &&
      (urlStr.includes("/chat/completions") || urlStr.includes("/responses"));
    if (!isLlmPost) {
      return origFetch(input, init);
    }

    for (let attempt = 0; attempt <= retryDelaysMs.length; attempt += 1) {
      const resp = await origFetch(input, init);
      if ((resp.status !== 400 && resp.status !== 503) || attempt === retryDelaysMs.length) {
        return resp;
      }
      let bodyText = "";
      try {
        bodyText = await resp.clone().text();
      } catch {
        return resp;
      }
      const isRetryableProxyBlip =
        (resp.status === 400 && /moderation_unavailable|安全审核未能完成/i.test(bodyText)) ||
        (resp.status === 503 && /No available accounts/i.test(bodyText));
      if (!isRetryableProxyBlip) {
        return resp;
      }
      if (init?.signal?.aborted) {
        return resp;
      }
      const baseWait = retryDelaysMs[attempt]!;
      const waitMs = Math.round(baseWait + Math.random() * 1000);
      console.warn(
        `[w5-fetch-retry] HTTP ${resp.status} transient proxy error, retry ${attempt + 1}/${retryDelaysMs.length} in ${waitMs}ms`,
      );
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, waitMs);
        init?.signal?.addEventListener(
          "abort",
          () => {
            clearTimeout(timer);
            resolve();
          },
          { once: true },
        );
      });
      if (init?.signal?.aborted) {
        return resp;
      }
    }
    return origFetch(input, init);
  };
}
