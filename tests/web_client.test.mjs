import test from "node:test";
import assert from "node:assert/strict";
import { Research, outcome } from "../src/medlens/web/client.mjs";
import { jobMessage, records } from "../src/medlens/web/result.mjs";
import { locateQuote } from "../src/medlens/web/explorer.mjs";
import { canInspect, references, themes, validPMID, queryReport, searchView } from "../src/medlens/web/presentation.mjs";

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

test("query progress preserves the local plan, uniqueness, failed queries and actual search date", () => {
  const snapshot = { fetched_article_count: 7, queries: [
    { status: "complete", total_count: 4810, returned_count: 7 }, { status: "failed" }
  ] };
  const pending = searchView({search_progress: snapshot}, plan);
  assert.equal(pending.queries[0].term, "habits fictional score");
  assert.equal(pending.searched, null);
  assert.equal(pending.partial, true);
  assert.equal(queryReport(pending.queries[0]), "7 of 4,810 matches returned · More matches available");
  assert.match(queryReport(pending.queries[1]), /Failed/);
  assert.equal(plan.search_plan.queries[0].status, undefined);
  const completed = searchView({ result: {search: {
    retrieved_finished_at: "2026-06-02T00:01:00+02:00", fetched_article_count: 9,
    search_plan: {queries: [...snapshot.queries.slice(0, 1),
      {status: "complete", returned_count: 3, total_count: 3}]}
  }}}, plan);
  assert.equal(completed.searched, "Jun 1, 2026");
  assert.equal(completed.fetched, 9); // One PMID appeared in both queries.
  assert.equal(completed.partial, false);
  assert.equal(queryReport({status:"not_attempted"}), "This query did not run.");
  assert.equal(queryReport({status:"failed", returned_count:0}).includes("0"), false);
});

test("unknown metadata, zero hits, no eligible papers and a timeout are separate states", () => {
  const data = { status: "succeeded", result: {search:{retrieved_finished_at:"not a date"},
    answer:{status:"insufficient_evidence"}} };
  assert.equal(searchView(data).searched, null);
  assert.equal(searchView(data).fetched, undefined);
  assert.equal(queryReport({}), "");
  assert.equal(outcome(data), "insufficient");
  data.result.search.fetched_article_count = 0;
  assert.equal(outcome(data), "empty");
  assert.equal(outcome({...data,status:"failed",error:{code:"search_timeout"}}), "timeout");
  assert.deepEqual(records({ articles:[{pmid:"8",title:null}], search:{sources:[{pmid:"8",title:"Stored title"}]} }),
    [{pmid:"8",title:"Stored title"}]);
  for (const id of ["", null, 2, ["3"], "0", "03", "1/other", "2?private"]) assert.equal(validPMID(id),false);
  assert.equal(validPMID("42"), true);
});

test("group repeated themes without merging observations or inferring agreement", () => {
  const groups = themes([{topic:"Walking", signal:"lower"}, {topic:"Other", signal:"uncertain"},
    {topic:" WALKING ", signal:"null"}, {topic:"Other", signal:"reported"}]);
  assert.deepEqual(groups.map(g => [g.topic, g.rows.length, g.varies]),
    [["Walking",2,true],["Other",2,false]]);
  for (const [signals, varies] of [[["higher","lower"],true],[["mixed"],true],[["null","null"],false]]) {
    assert.equal(themes(signals.map(signal => ({topic:"T",signal})))[0].varies, varies);
  }
});

function citedReport() {
  const article = pmid => ({pmid, text_version_id:"version-" + pmid});
  const passage = (id, role="result") => ({
    quote_id:id, quote:"Same sentence.", citation_id:id.split(".")[0], section_index:1,
    source_path:"AbstractText[2]", char_start:0, char_end:14, role
  });
  const studies = [
    {...article("7"),passages:[passage("E1.Q1"),passage("E2.Q1","study_context")]},
    {...article("8"),passages:[passage("E3.Q1"),passage("E4.Q1")]}
  ];
  const claims = studies.map(s => ({source_article_id:s.pmid,scope_quote_id:s.pmid==="7"?"E2.Q1":null,
    citations:s.passages.map(p => ({...article(s.pmid),...p,matches:[{char_start:0,char_end:14}]}))}));
  const answer = {verification:{citation_status:"exact"}, quote_identity_verified:true, claims, synthesis:{
    status:"partial",summary:{text:"Two studies.",quote_ids:["E4.Q1","E1.Q1"]},
    findings:[{topic:"Walking",signal:"null",quote_ids:["E1.Q1","E4.Q1"]},
              {topic:"Reading",signal:"higher",quote_ids:["E3.Q1"]}]
  }};
  return {articles:[article("7"),article("8")], answer, study_evidence:{studies}};
}

test("only final answer context can open an abstract, even with prepared sources-only passages", () => {
  const result = citedReport();
  result.generate = true;
  result.selection = {selected_pmids:["7","8"],context_pmids:["7"],omitted_pmids:["8"]};
  const job = {request:{generate:true},result};
  const [included, omitted] = result.articles.map(a => ({...a,eligible_for_answer:true}));
  assert.equal(canInspect(job, included), true);
  assert.equal(canInspect(job, omitted), false);
  assert.equal(canInspect(job, {...included, eligible_for_answer:false}), false);
  assert.equal(canInspect({...job,request:{generate:false}}, included), false);
  assert.equal(canInspect({...job,result:{...result,generate:false}}, included), false);
  delete result.selection.context_pmids;
  assert.equal(canInspect(job, included), false);
});

test("reference labels follow first use across the summary and findings, excluding setup", () => {
  const r = citedReport();
  const refs = references(r, records(r));
  assert.equal(refs.supported, true);
  const resolve = row => row.quote_ids.map(key => refs.links.get(key).label);
  assert.deepEqual(resolve(r.answer.synthesis.summary), ["[1a]","[2]"]);
  assert.deepEqual(r.answer.synthesis.findings.map(resolve), [["[2]","[1a]"],["[1b]"]]);
  assert.equal(refs.links.get("E4.Q1").pmid, "8");
  assert.equal(refs.links.get("E2.Q1").scope, true);
  r.answer.synthesis.summary = null;
  assert.equal(references(r, records(r)).links.get("E1.Q1").label, "[1]");
  delete r.answer.synthesis;
  assert.equal(references(r, records(r)).links.get("E4.Q1").label, "[2b]");
});

test("identity errors and missing target fields cannot link a sentence by text alone", () => {
  for (const change of [
    r => { r.answer.claims[1].citations[1].pmid="7"; },
    r => { r.answer.claims[1].citations[1].quote="Revised"; },
    r => { r.study_evidence.studies[1].passages[1].char_start=1; },
    r => { r.study_evidence.studies[1].text_version_id="different"; },
    r => { r.study_evidence.studies[1].passages[1].source_path="Other"; },
    r => { r.study_evidence.studies[1].passages.push(r.study_evidence.studies[0].passages[0]); },
    r => { delete r.articles[1].text_version_id; },
    r => { r.articles[1].eligible_for_answer=false; },
    r => { r.answer.verification.excluded=[{quote_id:"E4.Q1"}]; },
    r => { r.answer.verification.citation_status="invalid"; }
  ]) {
    const result = citedReport();
    change(result);
    const refs = references(result, records(result));
    assert.equal(refs.supported, false);
    assert.equal(refs.links.size, 0);
  }
  for (const key of ["missing","E2.Q1"]) {
    const result = citedReport();
    result.answer.synthesis.summary.quote_ids = [key];
    const refs = references(result, records(result));
    assert.equal(refs.supported, false);
    assert.equal(refs.links.get("E4.Q1").pmid, "8");
  }
});

test("map normalized code points to the second occurrence with the original spacing intact", () => {
  const study = {pmid:"7", text_version_id:"v1"};
  const text = " \t🧪 e\u0301\nA β.\u00a0  A\t\nβ.  ";
  const section = {index:0, source_path:"AbstractText[1]", text};
  const article = {...study, sections:[section]};
  const row = {section_index:0, source_path:section.source_path, char_start:10, char_end:14, quote:"A β."};
  const result = locateQuote(article, study, row);
  assert.equal(result.before, " \t🧪 e\u0301\nA β.\u00a0  ");
  assert.equal(result.exact, "A\t\nβ.");
  assert.equal(result.after, "  ");
  assert.equal(result.before + result.exact + result.after, text);
  assert.equal(locateQuote(article, study, {...row, char_start:0, char_end:4, quote:"🧪 e\u0301"}).exact, "🧪 e\u0301");
  assert.equal(locateQuote(article, study, {...row, char_start:0, char_end:4, quote:"🧪 é"}), null);
});

test("a missing or invalid span never falls back to searching by wording", () => {
  const study = citedReport().study_evidence.studies[0];
  const row = study.passages[0];
  const section = {index:1, source_path:row.source_path, text:row.quote};
  const article = {...study, sections:[{...section, index:0, source_path:"AbstractText[1]"}, section]};
  assert.equal(locateQuote(article, study, row).section, section);
  for (const changes of [{char_start:-1}, {char_start:1}, {char_start:false}, {char_end:15},
    {char_end:0}, {char_end:1.5}, {section_index:0}, {section_index:"1"}, {source_path:"other"},
    {quote:"Same sentence!"}]) {
    assert.equal(locateQuote(article, study, {...row,...changes}), null);
  }
  for (const changes of [{sections:[]}, {sections:[section]}, {sections:[null, {...section,index:0}]},
    {pmid:"8"}, {text_version_id:"revised"}, {text_version_id:null}]) {
    assert.equal(locateQuote({...article,...changes}, study, row), null);
  }
  assert.equal(locateQuote(article, study, undefined), null);
});

test("each citation of a multi-study sentence opens only the corresponding article", () => {
  const result = citedReport();
  const refs = references(result, records(result));
  const studies = result.study_evidence.studies;
  for (const key of result.answer.synthesis.summary.quote_ids) {
    const study = studies.find(s => s.pmid === refs.links.get(key).pmid);
    const row = study.passages.find(p => p.quote_id === key);
    for (const source of result.articles) {
      const article = {...source, sections:[null, {index:1, source_path:row.source_path, text:row.quote}]};
      assert.equal(!!locateQuote(article, study, row), study.pmid === source.pmid);
    }
  }
});
