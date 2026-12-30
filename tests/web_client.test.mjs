import test from "node:test";
import assert from "node:assert/strict";
import { Research, outcome } from "../src/medlens/web/client.mjs";
import { jobMessage, records } from "../src/medlens/web/result.mjs";

const question = "What are the top 5 habits for the fictional score?";
const plan = { question, status: "ready", search_plan: { queries: [
  { term: "habits fictional score", candidate_limit: 70 }, { term: "reviews", candidate_limit: 30 }
] } };
const id = "a".repeat(32);
const path = "/v1/requests/" + id;
const job = { request_id: id, request: { question }, status: "queued", stage: "queued" };
const finished = { ...job, status: "succeeded", stage: "complete", result: {
  answer: { status: "partial", claims: [], synthesis: { status: "partial" } },
  articles: [{ pmid: "2", title: "Test" }],
  search: { sources: [{ pmid: "1", eligible_for_answer: false }, { pmid: "2", publication_date: "2025" }] }
} };
const deferred = () => Promise.withResolvers();
const error = code => Object.assign(new Error(code), { code });

function fixture(...events) {
  const calls = [], states = [];
  const client = new Research(state => states.push(state), async (url, body) => {
    calls.push({url, body});
    const event = events.shift();
    assert.ok(event, "unexpected call to " + url);
    if (event instanceof Error) throw event;
    return event;
  }, async () => {});
  return { calls, states, client };
}

test("preview is local and submission requires a separate action with the same question", async () => {
  const {client, calls, states} = fixture(plan, job, {...job,status:"running",stage:"synthesis"}, finished);
  await client.start(true);
  await client.preview(question);
  assert.deepEqual(calls, [{url:"/v1/plan", body:{question,limit:100}}]);
  assert.equal(client.state.phase, "ready");
  assert.deepEqual(client.state.plan.search_plan.queries.map(q => q.candidate_limit), [70,30]);
  const first = client.start(true);
  await client.start(true);
  await first;
  assert.deepEqual(calls[1], {url:"/v1/requests", body:{question,limit:100,generate:true}});
  assert.deepEqual(calls.slice(2).map(c => c.url), [path,path]);
  assert.equal(states.find(s => s.job?.stage === "synthesis").phase, "running");
  assert.equal(outcome(client.state.job), "partial");
  assert.deepEqual(records(client.state.job.result), [
    {pmid:"2",title:"Test",publication_date:"2025"},{pmid:"1",eligible_for_answer:false}]);
});

test("the article budget stays identical between preview and submission", async () => {
  for (const limit of [10,30,100]) {
    const {client,calls} = fixture(plan, job, finished);
    await client.preview(question,limit);
    await client.start(false);
    assert.deepEqual(calls.slice(0,2).map(c => c.body.limit),[limit,limit]);
  }
});

test("old previews and edits cannot authorize an obsolete search", async () => {
  const old = deferred();
  const {client,calls} = fixture(old.promise, plan);
  const a = client.preview("Old question?");
  await client.preview(question);
  old.resolve({...plan, question:"Old question?"});
  await a;
  assert.equal(client.state.plan.question, question);
  client.reset();
  await client.start(true);
  assert.equal(calls.length, 2);
});

test("ambiguity, invalid previews and network errors do not submit", async () => {
  const {client,calls} = fixture({question,status:"ambiguous",message:"Name the topic."},
    new TypeError("fetch failed"), {...plan,question:"Wrong question?"});
  for (const phase of ["clarify","error","error"]) {
    await client.preview(question);
    await client.start(false);
    assert.equal(client.state.phase, phase);
  }
  assert.ok(calls.every(c => c.url === "/v1/plan"));
});

test("busy means retry by choice and sources only never opts into generation", async () => {
  const {client,calls} = fixture(plan, error("service_busy"), job,
    {...finished, result:{answer:{status:"not_requested"}}});
  await client.preview(question);
  await client.start(false);
  assert.equal(client.state.phase, "ready");
  assert.match(client.state.message, /Another search/);
  assert.equal(calls.length, 2);
  await client.start(false);
  assert.ok(calls.filter(c => c.url === "/v1/requests").every(c => c.body.generate === false));
  assert.equal(outcome(client.state.job), "sources");
});

test("reconnect polls the same job after a network failure and discards a mismatched reply", async () => {
  const {client,calls} = fixture(plan, job, new TypeError("offline"),
    {...finished,request_id:"b".repeat(32)}, finished);
  await client.preview(question);
  await client.start(true);
  assert.equal(client.state.phase, "disconnected");
  await client.reconnect();
  assert.equal(client.state.phase, "disconnected");
  assert.equal(client.state.job.request_id, id);
  await client.reconnect();
  assert.equal(client.state.phase, "done");
  assert.deepEqual(calls.slice(2).map(c=>c.url), [path,path,path]);
});

test("cancel names the active ID and waits for terminal cleanup", async () => {
  const poll = deferred();
  const {client,calls} = fixture(plan, job, poll.promise, {cancellation_requested:true});
  await client.preview(question);
  const work = client.start(true);
  await new Promise(resolve => setImmediate(resolve));
  await client.cancel();
  await client.cancel();
  client.reset();
  assert.equal(client.state.cancelling, true);
  assert.equal(client.locked, true);
  assert.deepEqual(calls.map(c=>c.url), ["/v1/plan","/v1/requests",path,path+"/cancel"]);
  poll.resolve({...job, status:"interrupted"});
  await work;
  assert.equal(outcome(client.state.job), "interrupted");
  assert.equal(client.locked, false);
});

test("late cancellation errors cannot overwrite terminal or newer results", async () => {
  const poll = deferred(), cancel = deferred();
  const {client} = fixture(plan, job, poll.promise, cancel.promise, plan);
  await client.preview(question);
  const work = client.start(true);
  await new Promise(resolve => setImmediate(resolve));
  const stop = client.cancel();
  poll.resolve(finished);
  await work;
  assert.equal(client.state.phase, "done");
  await client.preview(question);
  cancel.reject(error("not_cancellable"));
  await stop;
  assert.equal(client.state.phase, "ready");
  assert.equal(client.state.message, undefined);
});

test("execution failure takes precedence over answer status and keeps available source records", async () => {
  for (const [code, label, pattern] of [
    ["search_timeout","timeout",/timed out/], ["local_model_unavailable","failed",/Sources only/],
    ["local_inference_failed","failed",/Sources only/], ["pubmed_error","failed",/PubMed/]
  ]) {
    const data = {...finished, result:{...finished.result,answer:{status:"insufficient_evidence"}}};
    assert.equal(outcome(data), "insufficient");
    const {client} = fixture(plan, job, {...data,status:"failed",error:{code}});
    await client.preview(question);
    await client.start(true);
    assert.equal(outcome(client.state.job),label);
    assert.match(jobMessage(client.state.job),pattern);
    assert.equal(records(client.state.job.result).length,2);
  }
});
