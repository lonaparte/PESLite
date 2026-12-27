// Results reach the workspace while a run goes on, as the command line's files grow on disk
// for the desktop GUI: the results view follows the run, and a stopped run keeps what it wrote.

/**
 * Sends the changes of a run's results in batches, at most one every `interval` ms. Bytes
 * appended to a CSV go alone; other files, and a CSV that was made anew, go whole.
 * `post({ appends, deleted }, transfer)` delivers a batch: `appends` maps a workspace path to
 * `{ offset, data }`, where offset 0 starts the file over, and `deleted` lists removed results.
 */
export class ResultStream {
  constructor(post, interval) {
    this.post = post;
    this.interval = interval;
    // What the workspace holds, by path: { identity, length, stamp }, or null once removed.
    this.known = new Map();
    this.next = 0;
  }

  /** Whether the next batch is due. */
  due(now = performance.now()) {
    return now >= this.next;
  }

  /**
   * Send what changed. `files` lists every result as it is now, as
   * [path, identity, stamp, size, read(start)]: `identity` changes when the file is made anew
   * (a run removes a result before it writes it again), `stamp` whenever it changes, and
   * `read(start)` returns its bytes from `start` in a buffer of their own. `deleted` names
   * results that were removed without having been sent.
   */
  send(files, deleted = [], now = performance.now()) {
    const appends = {};
    const transfer = [];
    const present = new Set();
    for (const [path, identity, stamp, size, read] of files) {
      present.add(path);
      const known = this.known.get(path);
      if (known?.stamp === stamp) continue;
      const grows = path.endsWith(".csv") && known?.identity === identity && size >= known.length;
      const data = read(grows ? known.length : 0);
      appends[path] = { offset: grows ? known.length : 0, data };
      transfer.push(data.buffer);
      this.known.set(path, { identity, length: size, stamp });
    }
    const sentAndGone = [...this.known].filter(([path, known]) => known && !present.has(path))
      .map(([path]) => path);
    const gone = [...deleted, ...sentAndGone].filter((path) => this.known.get(path) !== null);
    for (const path of gone) this.known.set(path, null);
    if (transfer.length || gone.length) this.post({ appends, deleted: gone }, transfer);
    this.next = now + this.interval;
  }
}
