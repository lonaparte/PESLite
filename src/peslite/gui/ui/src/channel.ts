/** Requests to a host that answers by message: VS Code's extension, or the page's own worker. */
import type { JsonObject } from './transport';

type Reply = { id: number; ok: boolean; result?: unknown; error?: string; status?: number };

/** A request the host rejected; `status` is 409 where a file is not the one the page read. */
export class HostError extends Error {
  constructor(message: string, readonly status?: number) { super(message); }
}

/** Numbers requests, posts them with `post` and settles each when its reply is received. */
export function channel(post: (request: { id: number; method: string; params: JsonObject }) => void) {
  let next = 0;
  const pending = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>();
  return {
    send<T>(method: string, params: JsonObject = {}): Promise<T> {
      return new Promise<T>((resolve, reject) => {
        const id = ++next;
        pending.set(id, { resolve, reject });
        post({ id, method, params });
      });
    },
    receive(reply: Reply): void {
      const item = pending.get(reply.id);
      if (!item) return;
      pending.delete(reply.id);
      if (reply.ok) item.resolve(reply.result);
      else item.reject(new HostError(reply.error || 'The host rejected the request', reply.status));
    },
    /** The host is gone: nothing that still waits will be answered. */
    fail(error: Error): void {
      pending.forEach(item => item.reject(error));
      pending.clear();
    },
  };
}
