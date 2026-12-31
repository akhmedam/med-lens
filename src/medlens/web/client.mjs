// The server owns execution time and cleanup. An HTTP timeout only ends this fetch.
export async function api(path, body) {
  const options = { cache: "no-store", mode: "same-origin", redirect: "error",
    signal: AbortSignal.timeout(12000) };
  if (body !== undefined) {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    if (path.endsWith("/cancel")) options.headers["X-MedLens-Action"] = "cancel";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error?.message || "The local service is unavailable.");
    error.code = data.error?.code || "service_unavailable";
    throw error;
  }
  return data;
}

const waiting = new Set(["queued", "running"]);
const terminal = new Set(["succeeded", "failed", "interrupted"]);
const pause = () => new Promise(resolve => setTimeout(resolve, 750));

export class Research {
  constructor(render, request = api, sleep = pause) {
    this.render = render;
    this.request = request;
    this.sleep = sleep;
    this.state = { phase: "idle" };
  }

  update(changes) {
    this.state = { ...this.state, ...changes };
    this.render(this.state);
  }

  get locked() {
    return ["submitting", "running", "disconnected"].includes(this.state.phase);
  }

  reset() {
    if (this.locked) return;
    this.session = null;
    this.state = { phase: "idle" };
    this.render(this.state);
  }

  async preview(question, limit = 100) {
    if (this.locked) return;
    const session = this.session = {};
    this.state = { phase: "preview", question, limit };
    this.render(this.state);
    let plan;
    try {
      plan = await this.request("/v1/plan", { question, limit });
      if (plan.question !== question || (plan.status === "ready" && !plan.search_plan?.queries?.length)) {
        throw new Error("Unexpected preview");
      }
    } catch (error) {
      if (this.session !== session) return;
      this.update({ phase: "error", message: error.code === "invalid_request" ? error.message :
        "Could not preview your search. Check the local service and try again." });
      return;
    }
    if (this.session !== session) return;
    if (plan.status !== "ready") {
      this.update({ phase: "clarify", message: plan.message || "Please clarify your question." });
      return;
    }
    this.update({ phase: "ready", plan });
  }

  async start(generate) {
    if (this.state.phase !== "ready") return;
    const { question, limit } = this.state;
    const session = this.session;
    this.update({ phase: "submitting", generate, message: null });
    let job;
    try {
      job = await this.request("/v1/requests", { question, limit, generate });
      if (!/^[a-f0-9]{32}$/.test(job.request_id) || job.request?.question !== question) {
        throw new Error("Unexpected request");
      }
    } catch (error) {
      if (this.session !== session) return;
      const message = error.code === "service_busy"
        ? "Another search is running. Wait for it to finish, then try again."
        : error.code ? error.message : "The service did not confirm submission. A search may still be running.";
      this.update({ phase: "ready", message });
      return;
    }
    session.path = "/v1/requests/" + job.request_id;
    session.id = job.request_id;
    return this.follow(session, job);
  }

  async follow(session, job) {
    while (this.session === session) {
      if (!job) {
        try {
          job = await this.request(session.path);
        } catch (error) {
          if (this.session !== session) return;
          if (error.code === "unknown_request") {
            this.update({ phase: "error", message: "The service no longer has this request. Review your question again." });
          } else {
            this.update({ phase: "disconnected", message: "Lost contact with MedLens. Your search may still be running." });
          }
          return;
        }
      }
      if (this.session !== session) return;
      if (job.request_id !== session.id || job.request?.question !== this.state.question ||
          (!waiting.has(job.status) && !terminal.has(job.status))) {
        this.update({ phase: "disconnected", message: "The response did not match this request. Reconnect to check again." });
        return;
      }
      if (terminal.has(job.status)) {
        this.update({ phase: "done", job, cancelling: false, message: null });
        return;
      }
      this.update({ phase: "running", job });
      await this.sleep();
      job = null;
    }
  }

  reconnect() {
    if (this.state.phase !== "disconnected") return;
    this.update({ phase: "running", message: null });
    return this.follow(this.session);
  }

  async cancel() {
    if (this.state.phase !== "running" || this.state.cancelling) return;
    const session = this.session;
    this.update({ cancelling: true, message: null });
    try {
      await this.request(session.path + "/cancel", {});
    } catch (error) {
      // The final poll may have already won the race, including on an older job.
      if (this.session !== session || this.state.phase !== "running") return;
      this.update({ cancelling: false, message: error.code === "not_cancellable"
        ? "This search can no longer be cancelled. Checking its status."
        : "Cancellation was not confirmed. Check the status or try again." });
    }
  }
}

export function outcome(job) {
  if (job.status === "interrupted") return "interrupted";
  if (job.status === "failed") return job.error?.code === "search_timeout" ? "timeout" : "failed";
  if (job.status !== "succeeded") return "pending";
  const answer = job.result?.answer;
  if (answer?.reason === "empty-pubmed-result" || job.result?.search?.fetched_article_count === 0) return "empty";
  if (answer?.status === "not_requested") return "sources";
  if (answer?.status === "insufficient_evidence") return "insufficient";
  if (answer?.synthesis?.status === "partial") return "partial";
  if (answer?.claims?.length) return "quotations";
  return "unavailable";
}
