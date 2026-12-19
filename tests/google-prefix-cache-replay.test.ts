import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { createCore, defaultConfig, defaultPrompts, type CoreMessage } from "acp-kernel";
import { coreToGoogle, googleToCore, type GoogleContent, type GoogleRequestBody } from "acp-kernel/wire";
import { startServer } from "../src/server.ts";
import type { ProxyOptions } from "../src/config.ts";
import { SessionStore, _setStoreForTest, getStore } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { getSession, markCompactionBoundary, markNativeCompactionBoundary, resetSessionCompression } from "../src/session.ts";
import {
    MAX_GOOGLE_WIRE_INJECTIONS,
    appendGoogleTextAtIndex,
    appendGoogleTextToContents,
    buildGoogleContentsWithAnchors,
    commitGoogleWireInjections,
    concatGoogleContentsSafely,
    readGoogleWireInjections,
    replayGoogleWireInjections,
    resetGoogleWireInjections,
    snapshotGoogleWireInjections,
    type GoogleReplayedInjectionProvenance,
} from "../src/server/google-wire-injections.ts";
import { prepareGoogle, prepareGoogleCountTokens } from "../src/server/prepare-google.ts";
import { createGoogleAdapter } from "../src/loop/adapter-google.ts";
import { judgeInboundOutbound, maybeJudgeContinuity, _setInvariantJudgeForTest, type JudgeVerdict } from "../src/invariant-judge.ts";
import { storeUnpromptedGate } from "../src/unprompted-gate.ts";
import { startFakeUpstream, VALIDATORS } from "./wire-contract-fakes.ts";

function makeOpts(upstream: string, overrides: Partial<ProxyOptions> = {}): ProxyOptions {
    return {
        port: 0,
        host: "127.0.0.1",
        upstream,
        routes: { [upstream]: { models: { "gemini-test": { context: 240_000 } } } },
        modelContextLimit: 240_000,
        kernelConfig: defaultConfig(240_000),
        compress: { injectTool: true, injectNudge: true },
        stableSystemAnchor: true,
        promptCache: { routing: "auto" },
        sessionHeader: "x-acp-session",
        log: false,
        debug: false,
        passthrough: false,
        autoUpdate: false,
        compat: { roles: {} },
        streamErrorShape: "protocol",
        passthroughSource: null,
        autoRestartOnUpdate: false,
        updateTag: "latest",
        advisoryCheck: false,
        releaseNotesCheck: false,
        mitm: { enabled: false, domains: [] },
        ...overrides,
    };
}

function fakeReq(headers: Record<string, string> = {}): http.IncomingMessage {
    return { headers, method: "POST", url: "/v1beta/models/gemini-test:streamGenerateContent?alt=sse" } as unknown as http.IncomingMessage;
}

test("buildGoogleContentsWithAnchors is byte-equivalent to coreToGoogle across mixed runs", () => {
    const cores: CoreMessage[] = [
        { id: "u1", role: "user", contentType: "text", text: "hello" },
        { id: "u2", role: "user", contentType: "text", text: "second user part" },
        { id: "a1", role: "assistant", contentType: "tool-call", toolName: "read_file", toolCallId: "c1", text: '{"path":"a.ts"}' },
        { id: "u3", role: "user", contentType: "tool-result", toolName: "read_file", toolCallId: "c1", text: "file content" },
        { id: "u4", role: "user", contentType: "text", text: "follow up" },
        { id: "a2", role: "assistant", contentType: "text", text: "done" },
    ];
    for (const model of ["gemini-2.5-pro", "claude-sonnet-4-5"]) {
        const direct = coreToGoogle(cores, { model });
        const { contents, anchors } = buildGoogleContentsWithAnchors(cores, model);
        assert.deepEqual(contents, direct, `segmented output must match coreToGoogle for ${model}`);
        assert.equal(anchors.length, contents.length);
        assert.deepEqual(anchors.map((a) => a.role), ["user", "model", "user", "model"]);
        assert.deepEqual(anchors[0]!.coreIds, ["u1", "u2"]);
        assert.equal(anchors[0]!.tailCoreId, "u2");
        assert.deepEqual(anchors[2]!.coreIds, ["u3", "u4"]);
        assert.equal(anchors[2]!.tailCoreId, "u4");
    }
});

test("replay preserves #3159 (Vertex text-first) and #5390 (Claude tool_result-first) across turns", () => {
    const cores: CoreMessage[] = [
        { id: "u1", role: "user", contentType: "text", text: "run tool" },
        { id: "a1", role: "assistant", contentType: "tool-call", toolName: "add", toolCallId: "c1", text: '{"a":1,"b":2}' },
        { id: "u2", role: "user", contentType: "tool-result", toolName: "add", toolCallId: "c1", text: '{"result":3}' },
        { id: "a2", role: "assistant", contentType: "text", text: "answer is 3" },
        { id: "u3", role: "user", contentType: "text", text: "next question" },
    ];
    const entry = {
        anchorId: "u2",
        kind: "nudge" as const,
        text: "[ACP NUDGE] compress old turns",
        committedSeq: 1,
        foldEpoch: 1,
    };

    const gBuilt = buildGoogleContentsWithAnchors(cores, "gemini-2.5-pro");
    const gReplay = replayGoogleWireInjections(gBuilt.contents, gBuilt.anchors, [entry], {
        model: "gemini-2.5-pro",
        activeSysNotes: [],
    });
    const gParts = gReplay.contents[2]!.parts;
    assert.equal(gParts[0]!.text, entry.text, "Vertex: replayed nudge text precedes functionResponse (#3159)");
    assert.ok(gParts[1]!.functionResponse, "Vertex: functionResponse follows text");
    assert.deepEqual(gReplay.replayed, [{ wireIndex: 2, text: entry.text, kind: "nudge", foldEpoch: 1 }]);

    const cBuilt = buildGoogleContentsWithAnchors(cores, "claude-sonnet-4-5");
    const cReplay = replayGoogleWireInjections(cBuilt.contents, cBuilt.anchors, [entry], {
        model: "claude-sonnet-4-5",
        activeSysNotes: [],
    });
    const cParts = cReplay.contents[2]!.parts;
    assert.ok(cParts[0]!.functionResponse, "Claude-on-Google: functionResponse precedes text (#5390)");
    assert.equal(cParts[1]!.text, entry.text, "Claude-on-Google: replayed text trails functionResponse");
});

test("ledger persistence across restart, monotonic reset, concurrency protection, and 32-entry cap (no FIFO eviction)", async () => {
    const dir = mkdtempSync(path.join(tmpdir(), "bili-google-wire-inj-"));
    const prevStorageMode = process.env.BILI_STORAGE_UNIFIED;
    process.env.BILI_STORAGE_UNIFIED = "full";
    try {
        const store = new SessionStore({ enabled: true, dir });
        _setStoreForTest(store);
        const session = getSession("persist-sess-1");

        // Commit first entry.
        const ok1 = commitGoogleWireInjections(session, {
            baseEpoch: 0,
            baseSeq: 0,
            liveCoreIds: new Set(["u1"]),
            activeSysNotes: [],
            pending: [{ anchorId: "u1", kind: "nudge", text: "nudge-1", foldEpoch: 1 }],
        });
        assert.equal(ok1.committed, true);
        assert.deepEqual(ok1.droppedPending, []);
        assert.equal(readGoogleWireInjections(session).nextSeq, 1);

        // Simulate restart: wipe in-memory transient cache and reload from session_ext.
        delete session.transient;
        const reloaded = readGoogleWireInjections(session);
        assert.equal(reloaded.epoch, 0);
        assert.equal(reloaded.nextSeq, 1);
        assert.equal(reloaded.entries.length, 1);
        assert.equal(reloaded.entries[0]!.text, "nudge-1");
        assert.equal(reloaded.entries[0]!.foldEpoch, 1);

        // Concurrency: concurrent newer commit seq=2 survives when an older plan (baseSeq=1) commits.
        commitGoogleWireInjections(session, {
            baseEpoch: 0,
            baseSeq: 1,
            liveCoreIds: new Set(["u1", "u2"]),
            activeSysNotes: [],
            pending: [{ anchorId: "u2", kind: "nudge", text: "nudge-2", foldEpoch: 1 }],
        });
        commitGoogleWireInjections(session, {
            baseEpoch: 0,
            baseSeq: 1,
            liveCoreIds: new Set(["u1"]), // stale view doesn't see u2
            activeSysNotes: ["sys-1"],
            pending: [{ anchorId: "u1", kind: "sysNotes", text: "sys-1" }],
        });
        const afterConcurrent = readGoogleWireInjections(session);
        assert.deepEqual(
            afterConcurrent.entries.map((e) => e.text),
            ["nudge-1", "nudge-2", "sys-1"],
            "older plan must NOT prune entries committed after baseSeq",
        );

        // Cold reset: wipe transient cache BEFORE calling resetGoogleWireInjections — must lazy-load and keep monotonic epoch/nextSeq.
        delete session.transient;
        const afterReset = resetGoogleWireInjections(session);
        assert.equal(afterReset.epoch, 1);
        assert.equal(afterReset.nextSeq, 3);
        assert.equal(afterReset.entries.length, 0);

        // Stale baseEpoch=0 commit is rejected after reset.
        const staleOk = commitGoogleWireInjections(session, {
            baseEpoch: 0,
            baseSeq: 3,
            liveCoreIds: new Set(["u1"]),
            activeSysNotes: [],
            pending: [{ anchorId: "u1", kind: "nudge", text: "stale-nudge", foldEpoch: 1 }],
        });
        assert.equal(staleOk.committed, false);
        assert.equal(readGoogleWireInjections(session).entries.length, 0);

        // Cap test: fill to MAX_GOOGLE_WIRE_INJECTIONS, then try adding #33 — oldest anchor MUST survive, #33 refused.
        const liveIds = new Set<string>();
        const batch = [];
        for (let i = 0; i < MAX_GOOGLE_WIRE_INJECTIONS; i++) {
            liveIds.add(`u_${i}`);
            batch.push({ anchorId: `u_${i}`, kind: "nudge" as const, text: `msg_${i}`, foldEpoch: 1 });
        }
        commitGoogleWireInjections(session, {
            baseEpoch: 1,
            baseSeq: 3,
            liveCoreIds: liveIds,
            activeSysNotes: [],
            pending: batch,
        });
        assert.equal(readGoogleWireInjections(session).entries.length, MAX_GOOGLE_WIRE_INJECTIONS);

        const warnings: string[] = [];
        liveIds.add("u_overflow");
        commitGoogleWireInjections(
            session,
            {
                baseEpoch: 1,
                baseSeq: readGoogleWireInjections(session).nextSeq,
                liveCoreIds: liveIds,
                activeSysNotes: [],
                pending: [{ anchorId: "u_overflow", kind: "nudge", text: "overflow_msg", foldEpoch: 1 }],
            },
            (lvl, msg) => {
                if (lvl === "warn") warnings.push(msg);
            },
        );
        const capped = readGoogleWireInjections(session);
        assert.equal(capped.entries.length, MAX_GOOGLE_WIRE_INJECTIONS);
        assert.equal(capped.entries[0]!.anchorId, "u_0", "oldest live prefix anchor must NEVER be FIFO-evicted");
        assert.ok(!capped.entries.some((e) => e.anchorId === "u_overflow"), "overflow entry is refused");
        assert.equal(warnings.length, 1);

        // Compaction reset hooks in src/session.ts all bump epoch and clear entries.
        markCompactionBoundary(session);
        assert.equal(readGoogleWireInjections(session).epoch, 2);
        assert.equal(readGoogleWireInjections(session).entries.length, 0);
        markNativeCompactionBoundary(session);
        assert.equal(readGoogleWireInjections(session).epoch, 3);
        resetSessionCompression(session);
        assert.equal(readGoogleWireInjections(session).epoch, 4);

        // removeSession cascades session_ext cleanup.
        await store.removeSession(session.id);
        delete session.transient;
        assert.equal(readGoogleWireInjections(session).epoch, 0);
        assert.equal(readGoogleWireInjections(session).entries.length, 0);
    } finally {
        if (prevStorageMode === undefined) delete process.env.BILI_STORAGE_UNIFIED;
        else process.env.BILI_STORAGE_UNIFIED = prevStorageMode;
        _setStoreForTest(new SessionStore({ enabled: false }));
        rmSync(dir, { recursive: true, force: true });
    }
});

test("e2e HTTP: sysNotes drift anchors on turn 2 and replays byte-identically on turn 3", async () => {
    const fake = await startFakeUpstream("google");
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const proxy = await startServer(makeOpts(fake.url));
    await once(proxy, "listening");
    const port = (proxy.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${port}/bili/${fake.url}`;
    const BASE_SYS = Array.from({ length: 10 }, (_, i) => `system line ${i + 1}`).join("\n");
    const MODEL_CALL = { role: "model", parts: [{ functionCall: { name: "add", args: { a: 1, b: 2 }, id: "call_1" } }] };
    const TOOL_RESP = { role: "user", parts: [{ functionResponse: { name: "add", response: { result: 3 }, id: "call_1" } }] };

    const verdicts: JudgeVerdict[] = [];
    _setInvariantJudgeForTest(true, (v) => verdicts.push(v));

    try {
        const post = async (sid: string, contents: unknown[], systemText: string) => {
            const res = await fetch(`${baseUrl}/v1beta/models/gemini-test:streamGenerateContent?alt=sse`, {
                method: "POST",
                headers: { "content-type": "application/json", "x-acp-session": sid },
                body: JSON.stringify({
                    contents,
                    systemInstruction: { parts: [{ text: systemText }] },
                    generationConfig: { maxOutputTokens: 4096 },
                }),
            });
            await res.text();
            return res.status;
        };

        const c1 = [{ role: "user", parts: [{ text: "Start task" }] }];
        assert.equal(await post("e2e-prefix-1", c1, BASE_SYS), 200);

        const c2 = [...c1, MODEL_CALL, TOOL_RESP];
        assert.equal(await post("e2e-prefix-1", c2, `${BASE_SYS}\nUPDATED RULE`), 200);

        const c3 = [
            ...c2,
            { role: "model", parts: [{ text: "Acknowledged" }] },
            { role: "user", parts: [{ text: "Continue step 3" }] },
        ];
        assert.equal(await post("e2e-prefix-1", c3, `${BASE_SYS}\nUPDATED RULE`), 200);

        const req2 = fake.requests[1]!.body as { contents: GoogleContent[] };
        const req3 = fake.requests[2]!.body as { contents: GoogleContent[] };

        // Prefix byte-identity: req3.contents[0..2] MUST be 100% deep-equal to req2.contents[0..2]
        assert.deepEqual(
            req3.contents.slice(0, req2.contents.length),
            req2.contents,
            "Turn 3 prefix must match Turn 2 byte-for-byte including anchored sysNote + #3159 part order",
        );
        // No duplicate sysNote on turn 3 tail
        const tail3Text = req3.contents[req3.contents.length - 1]!.parts.map((p) => p.text ?? "").join("");
        assert.ok(!tail3Text.includes("UPDATED RULE"), "anchored sysNote must NOT re-inject onto turn 3 tail");
        assert.equal(fake.violations.length, 0);
        // Invariant judge stayed 100% green across all turns (no false mid-insertion on replayed sysNote!)
        assert.ok(verdicts.length >= 3);
        for (const v of verdicts) {
            assert.equal(v.ok, true, `unexpected invariant-judge violation: ${JSON.stringify(v.violations)}`);
        }
    } finally {
        _setInvariantJudgeForTest(false);
        proxy.close();
        proxy.closeIdleConnections?.();
        await once(proxy, "close");
        await fake.close();
    }
});

test("e2e HTTP: upstream 500 does NOT commit pending Google wire injections", async () => {
    let statusToSend = 500;
    const received: GoogleRequestBody[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            received.push(JSON.parse(Buffer.concat(chunks).toString("utf8")) as GoogleRequestBody);
            if (statusToSend !== 200) {
                res.writeHead(statusToSend, { "content-type": "application/json" });
                res.end(JSON.stringify({ error: { code: statusToSend, message: "boom" } }));
                return;
            }
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify({
                candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP", index: 0 }],
                usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 },
            }));
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upPort = (upstream.address() as { port: number }).port;
    const upUrl = `http://127.0.0.1:${upPort}`;

    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const proxy = await startServer(makeOpts(upUrl));
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${proxyPort}/bili/${upUrl}`;
    const BASE_SYS = Array.from({ length: 10 }, (_, i) => `sys ${i + 1}`).join("\n");

    try {
        const sid = "e2e-500-no-commit";
        statusToSend = 200;
        const r1 = await fetch(`${baseUrl}/v1beta/models/gemini-test:generateContent`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({
                contents: [{ role: "user", parts: [{ text: "t1" }] }],
                systemInstruction: { parts: [{ text: BASE_SYS }] },
            }),
        });
        assert.equal(r1.status, 200);
        await r1.text();

        // Turn 2 triggers sysNote but upstream returns 500 -> MUST NOT commit to ledger.
        statusToSend = 500;
        const r2 = await fetch(`${baseUrl}/v1beta/models/gemini-test:generateContent`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({
                contents: [
                    { role: "user", parts: [{ text: "t1" }] },
                    { role: "model", parts: [{ text: "ok" }] },
                    { role: "user", parts: [{ text: "t2" }] },
                ],
                systemInstruction: { parts: [{ text: `${BASE_SYS}\nDRIFT LINE` }] },
            }),
        });
        assert.equal(r2.status, 500);
        await r2.text();

        const sess = getSession(sid);
        assert.equal(readGoogleWireInjections(sess).entries.length, 0, "500 response must not commit wire injections");

        // Retry with 200 -> commits now.
        statusToSend = 200;
        const r3 = await fetch(`${baseUrl}/v1beta/models/gemini-test:generateContent`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({
                contents: [
                    { role: "user", parts: [{ text: "t1" }] },
                    { role: "model", parts: [{ text: "ok" }] },
                    { role: "user", parts: [{ text: "t2" }] },
                ],
                systemInstruction: { parts: [{ text: `${BASE_SYS}\nDRIFT LINE` }] },
            }),
        });
        assert.equal(r3.status, 200);
        await r3.text();
        assert.equal(readGoogleWireInjections(sess).entries.length, 1, "200 retry commits the pending sysNote");
    } finally {
        proxy.close();
        proxy.closeIdleConnections?.();
        await once(proxy, "close");
        upstream.close();
        upstream.closeIdleConnections?.();
        await once(upstream, "close");
    }
});

test("routine T1 nudge dedup (same foldEpoch), foldEpoch unlock, and R3-M2 compaction reconciliation", async () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const core = createCore();
    const config = defaultConfig(240_000);
    const opts = makeOpts("http://127.0.0.1:1", { modelContextLimit: 240_000, kernelConfig: config });
    const session = getSession("t1-dedup-sess");
    const log = () => {};

    // Build a realistic 14-turn history (~85k tokens, pendingT1 ~69k >= 50k threshold, ~48% of 240k window -> routine T1).
    const bigText = "word ".repeat(2400);
    const contents: GoogleContent[] = [];
    for (let i = 1; i <= 14; i++) {
        contents.push({ role: "user", parts: [{ text: `user turn ${i}: ${bigText}` }] });
        contents.push({ role: "model", parts: [{ text: `assistant turn ${i}: ${bigText}` }] });
    }
    contents.push({ role: "user", parts: [{ text: "current user turn 15" }] });
    // Turn 15 (~46% of 240k, pendingT1 ~78k >= 50k): first routine T1 fires.
    session.stats.lastInputTokens = 110_000;
    session.stats.lastInputTokensSource = "usage";

    const prompts = defaultPrompts;
    const dummyTools = [{ functionDeclarations: [{ name: "read_file", description: "read", parameters: { type: "OBJECT", properties: {} } }] }];
    const runPrepare = (body: GoogleRequestBody) =>
        prepareGoogle(
            { tools: dummyTools, ...body },
            opts,
            core,
            config,
            prompts,
            {},
            log,
            session,
            false,
            240_000,
            "gemini-test",
            true,
            true,
            "http://127.0.0.1:1",
            fakeReq({ "x-acp-session": session.id }),
        );

    const p1 = await runPrepare({ contents, generationConfig: { maxOutputTokens: 4096 } });
    assert.equal(p1.nudgeOutcome, "injected", "turn 15 injects routine T1 nudge");
    assert.ok(p1.googleWireCommit && p1.googleWireCommit.pending.length === 1);
    const anchoredNudge = p1.googleWireCommit.pending[0]!;
    assert.equal(anchoredNudge.kind, "nudge");
    assert.equal(anchoredNudge.foldEpoch, session.state.nextRunId);

    // Simulate 2xx commit.
    commitGoogleWireInjections(session, p1.googleWireCommit);

    // Turn 16 (same foldEpoch, anchor still live, growth +25k >= 22.5k floor -> kernel wants a 2nd routine T1):
    // old nudge replays at turn 15, new routine T1 is suppressed!
    session.stats.lastInputTokens = 133_000;
    const contents16: GoogleContent[] = [
        ...contents,
        { role: "model", parts: [{ text: "reply 15" }] },
        { role: "user", parts: [{ text: "turn 16" }] },
    ];
    const p2 = await runPrepare({ contents: contents16, generationConfig: { maxOutputTokens: 4096 } });
    assert.equal(p2.googleRoutineT1DedupSuppressed, true, "routine T1 suppressed while same-foldEpoch nudge is replayed");
    assert.equal(p2.nudgeOutcome, "skipped");
    assert.ok(p2.googleReplayedInjections?.some((r) => r.kind === "nudge" && r.text === anchoredNudge.text));
    const p1Body = p1.parsedBody as { contents: GoogleContent[] };
    const p2Body = p2.parsedBody as { contents: GoogleContent[] };
    assert.deepEqual(
        p2Body.contents.slice(0, p1Body.contents.length),
        p1Body.contents,
        "Turn 16 prefix matches Turn 15 byte-for-byte with replayed nudge",
    );

    // Real kernel fold (m00001-m00002): legitimately increments session.state.nextRunId (1 -> 2)
    // and populates session.state.blocks, unlocking a fresh routine T1 on turn 17 while old nudge keeps replaying.
    const foldRes = core.applyCompression({
        ranges: [{
            startRef: "m00001",
            endRef: "m00004",
            topic: "turns-1-2",
            summary: "TASK AS OF THIS BLOCK: Completed turns 1-2 exploration of the baseline input corpus and confirmed initial parameters.",
        }],
        messages: googleToCore({ contents: contents16 }).msgs,
        state: session.state,
        config,
    });
    assert.ok(
        foldRes.state.blocks.length >= 1 && foldRes.state.nextRunId > 1,
        `real fold failed: ${JSON.stringify(foldRes.result)}`,
    );
    session.state = foldRes.state;
    session.stats.lastInputTokens = 156_000;
    const contents17: GoogleContent[] = [
        ...contents16,
        { role: "model", parts: [{ text: "reply 16" }] },
        { role: "user", parts: [{ text: "turn 17" }] },
    ];
    const p3 = await runPrepare({ contents: contents17, generationConfig: { maxOutputTokens: 4096 } });
    assert.notEqual(p3.googleRoutineT1DedupSuppressed, true, "new foldEpoch unlocks routine T1 nudge");
    assert.equal(p3.nudgeOutcome, "injected");
    assert.ok(p3.googleReplayedInjections?.some((r) => r.kind === "nudge" && r.text === anchoredNudge.text));
    assert.ok(p3.googleWireCommit?.pending.some((p) => p.kind === "nudge" && p.foldEpoch === session.state.nextRunId));

    // R3-M2: commit turn 17's nudge, then send an unannounced history rewrite that drops most history
    // while retaining the anchored turn 17 message -> L496 triggers markCompactionBoundary (reset),
    // so L531+ hard invariant reconciliation MUST undo googleRoutineT1DedupSuppressed and inject fresh nudge!
    commitGoogleWireInjections(session, p3.googleWireCommit!);
    session.stats.lastInputTokens = 179_000;
    // Construct a decimated history keeping turn 17 (knownIncoming >= 1) + 15 brand new pairs (ratio < 0.25 -> triggers L496 rewrite, pendingT1 > 75k).
    const rewrittenContents: GoogleContent[] = [];
    for (let i = 1; i <= 15; i++) {
        rewrittenContents.push({ role: "user", parts: [{ text: `brand new rewritten user ${i}: ${bigText}` }] });
        rewrittenContents.push({ role: "model", parts: [{ text: `brand new rewritten model ${i}: ${bigText}` }] });
    }
    rewrittenContents.push({ role: "user", parts: [{ text: "turn 17" }] }); // retains anchorId from turn 17!
    const p4 = await runPrepare({ contents: rewrittenContents, generationConfig: { maxOutputTokens: 4096 } });
    assert.notEqual(
        p4.googleRoutineT1DedupSuppressed,
        true,
        "R3-M2: post-compaction reset must undo routine T1 dedup suppression",
    );
    assert.equal(p4.googleReplayedInjections, undefined, "R3-M2: reset cleared old entries so nothing replayed");
    assert.equal(p4.nudgeOutcome, "injected", "R3-M2: fresh T1 nudge injected instead of silently dropped");

    // prepareGoogleCountTokens replays live entries read-only without mutating the ledger.
    commitGoogleWireInjections(session, p4.googleWireCommit!);
    const beforeCount = snapshotGoogleWireInjections(session);
    const ct = prepareGoogleCountTokens({ contents: rewrittenContents }, core, config, log, session, "gemini-test");
    const ctParsed = JSON.parse(ct.body as string) as { contents: GoogleContent[] };
    const ctTailText = ctParsed.contents[ctParsed.contents.length - 1]!.parts.map((p) => p.text ?? "").join("");
    assert.ok(ctTailText.includes(p4.googleWireCommit!.pending[0]!.text), "countTokens includes replayed live injection");
    assert.deepEqual(snapshotGoogleWireInjections(session), beforeCount, "countTokens is strictly read-only");
});

test("Round-2 adapter: S3 ephemeral tail parity + R3-M1 non-S3 degenerate retry order and continuity", () => {
    // Part A: S3 (baseCores ends on model turn) + ephemeralTailTexts + acp_loop_* + sysNotes dedup
    const s3Base: CoreMessage[] = [
        { id: "u1", role: "user", contentType: "text", text: "hi" },
        { id: "a1", role: "assistant", contentType: "text", text: "model tail" },
    ];
    const s3WithLoop: CoreMessage[] = [
        ...s3Base,
        { id: "acp_loop_r1_call", role: "assistant", contentType: "tool-call", toolName: "compress", toolCallId: "lc1", text: "{}" },
        { id: "acp_loop_r1_res", role: "user", contentType: "tool-result", toolName: "compress", toolCallId: "lc1", text: "ok" },
    ];
    let provS3: GoogleReplayedInjectionProvenance[] = [];
    const adapterS3 = createGoogleAdapter(
        {},
        undefined,
        undefined,
        "gemini-2.5-pro",
        ["SYS-NOTE-1"],
        {
            replayEntries: [],
            ephemeralTail: [
                { kind: "sysNotes", text: "SYS-NOTE-1" },
                { kind: "nudge", text: "EPHEMERAL-NUDGE" },
            ],
            onReplayProvenance: (r) => {
                provS3 = r;
            },
        },
    );
    const reqS3 = adapterS3.buildRequest(s3WithLoop, "sys", {}) as { contents: GoogleContent[] };
    assert.deepEqual(provS3, []);
    // Strict role alternation: user(u1) -> model(a1) -> user(SYS-NOTE-1 + EPHEMERAL-NUDGE) -> model(acp_loop_r1_call) -> user(acp_loop_r1_res)
    assert.deepEqual(reqS3.contents.map((c) => c.role), ["user", "model", "user", "model", "user"]);
    const allTextsS3 = reqS3.contents.flatMap((c) => c.parts.map((p) => p.text ?? ""));
    assert.equal(allTextsS3.filter((t) => t === "SYS-NOTE-1").length, 1, "S3 sysNote covered by ephemeralTailTexts must NOT duplicate");

    // Part B (R3-M1): Non-S3 (baseCores ends on user turn with committed nudge) + acp_degenerate_retry_r1
    const baseCores: CoreMessage[] = [
        { id: "u1", role: "user", contentType: "text", text: "initial prompt" },
        { id: "a1", role: "assistant", contentType: "tool-call", toolName: "read", toolCallId: "c1", text: "{}" },
        { id: "u2", role: "user", contentType: "tool-result", toolName: "read", toolCallId: "c1", text: "data" },
    ];
    const nudgeText = "[ACP NUDGE] fold earlier turns";
    // Round 1 outbound body: u2 has nudgeText prepended before functionResponse (#3159).
    const r1Built = buildGoogleContentsWithAnchors(baseCores, "gemini-2.5-pro");
    const r1Contents = appendGoogleTextAtIndex(r1Built.contents, 2, nudgeText, "gemini-2.5-pro");
    const r1BodyStr = JSON.stringify({ contents: r1Contents });

    // Round 2 with acp_degenerate_retry_r1
    let provR2: GoogleReplayedInjectionProvenance[] = [];
    const adapterR2 = createGoogleAdapter(
        {},
        undefined,
        undefined,
        "gemini-2.5-pro",
        [],
        {
            replayEntries: [{ anchorId: "u2", kind: "nudge", text: nudgeText, committedSeq: 1, foldEpoch: 1 }],
            onReplayProvenance: (r) => {
                provR2 = r;
            },
        },
    );
    const retryText = "Please produce a visible reply.";
    const r2Req = adapterR2.buildRequest(
        [...baseCores, { id: "acp_degenerate_retry_r1", role: "user", contentType: "text", text: retryText }],
        "sys",
        {},
    ) as { contents: GoogleContent[] };

    // Prefix ordering: [nudgeText, retryText, functionResponse] (nudgeText MUST precede retryText!)
    const r2TailParts = r2Req.contents[2]!.parts;
    assert.equal(r2TailParts[0]!.text, nudgeText, "R3-M1: committed nudge stays ahead of degenerate retry");
    assert.equal(r2TailParts[1]!.text, retryText, "R3-M1: degenerate retry follows committed nudge");
    assert.ok(r2TailParts[2]!.functionResponse, "R3-M1: #3159 keeps functionResponse last");
    assert.equal(provR2.length, 1);

    // Continuity judge between Round 1 and Round 2 MUST be green!
    const verdicts: JudgeVerdict[] = [];
    _setInvariantJudgeForTest(true, (v) => verdicts.push(v));
    try {
        maybeJudgeContinuity(r1BodyStr, JSON.stringify(r2Req), "google", "r3-m1-sess", undefined, r2Req.contents, undefined, provR2);
        assert.equal(verdicts.length, 1);
        assert.equal(verdicts[0]!.ok, true, `R3-M1 continuity judge failed: ${JSON.stringify(verdicts[0]!.violations)}`);
    } finally {
        _setInvariantJudgeForTest(false);
    }
});

test("invariant-judge positive exemptions, R3-M3 pre-fold boundary closure, and 4 negative controls", () => {
    const nudgeText = "[ACP NUDGE] please compress";
    const rogueText = "UNREGISTERED INJECTION";

    // Build Google wire inbound & outbound where u1 has a replayed nudge.
    const inboundGoogle: GoogleRequestBody = {
        contents: [
            { role: "user", parts: [{ text: "msg 1" }] },
            { role: "model", parts: [{ text: "reply 1" }] },
            { role: "user", parts: [{ text: "msg 2" }] },
        ],
    };
    const outboundGoogle: GoogleRequestBody = {
        contents: [
            { role: "user", parts: [{ text: "msg 1" }, { text: nudgeText }] },
            { role: "model", parts: [{ text: "reply 1" }] },
            { role: "user", parts: [{ text: "msg 2" }] },
        ],
    };
    const entry = googleToCore(inboundGoogle).msgs;
    const exit = googleToCore(outboundGoogle).msgs;
    const validProv: GoogleReplayedInjectionProvenance[] = [{ wireIndex: 0, text: nudgeText, kind: "nudge" }];

    // Positive: with valid provenance -> green
    const vPos = judgeInboundOutbound(entry, exit, { replayedGoogleInjections: validProv });
    assert.equal(vPos.ok, true, `expected green with valid provenance, got ${JSON.stringify(vPos.violations)}`);

    // Negative A: WITHOUT provenance -> MUST fail with mid-insertion
    const vNegA = judgeInboundOutbound(entry, exit);
    assert.equal(vNegA.ok, false);
    assert.ok(vNegA.violations.some((v) => v.kind === "mid-insertion"));

    // Negative B: WITH provenance, an unregistered text is still caught red
    const outboundRogue: GoogleRequestBody = {
        contents: [
            { role: "user", parts: [{ text: "msg 1" }, { text: nudgeText }, { text: rogueText }] },
            { role: "model", parts: [{ text: "reply 1" }] },
            { role: "user", parts: [{ text: "msg 2" }] },
        ],
    };
    const vNegB = judgeInboundOutbound(entry, googleToCore(outboundRogue).msgs, { replayedGoogleInjections: validProv });
    assert.equal(vNegB.ok, false);
    assert.ok(vNegB.violations.some((v) => v.kind === "mid-insertion"));

    // Negative C: wrong wireIndex does NOT exempt
    const vNegC = judgeInboundOutbound(entry, exit, {
        replayedGoogleInjections: [{ wireIndex: 2, text: nudgeText, kind: "nudge" }],
    });
    assert.equal(vNegC.ok, false);

    // Negative D: single provenance item consumes AT MOST 1 matching core (duplicate unregistered copy stays red)
    const outboundDup: GoogleRequestBody = {
        contents: [
            { role: "user", parts: [{ text: "msg 1" }, { text: nudgeText }, { text: nudgeText }] },
            { role: "model", parts: [{ text: "reply 1" }] },
            { role: "user", parts: [{ text: "msg 2" }] },
        ],
    };
    const vNegD = judgeInboundOutbound(entry, googleToCore(outboundDup).msgs, { replayedGoogleInjections: validProv });
    assert.equal(vNegD.ok, false);
    assert.ok(vNegD.violations.some((v) => v.kind === "mid-insertion"));

    // R3-M3 Positive: fold point immediately preceded by replayed nudge + reasoning-only model turn -> green!
    const entryFolded = googleToCore({
        contents: [
            { role: "user", parts: [{ text: "m1" }] },
            { role: "model", parts: [{ text: "thinking...", thought: true }] },
            { role: "user", parts: [{ text: "m3 covered" }] },
            { role: "model", parts: [{ text: "m4 covered" }] },
            { role: "user", parts: [{ text: "m5 post-fold tail" }] },
        ],
    }).msgs;
    const coveredIds = new Set([entryFolded[2]!.id, entryFolded[3]!.id]);
    const exitFolded = googleToCore({
        contents: [
            { role: "user", parts: [{ text: "m1" }, { text: nudgeText }] },
            { role: "model", parts: [{ text: "thinking...", thought: true }] },
            { role: "user", parts: [{ text: "[Compressed conversation section] — summary of m3-m4" }] },
            { role: "user", parts: [{ text: "m5 post-fold tail" }] },
        ],
    }).msgs;
    const vFoldPos = judgeInboundOutbound(entryFolded, exitFolded, {
        coveredIds,
        replayedGoogleInjections: [{ wireIndex: 0, text: nudgeText, kind: "nudge" }],
    });
    assert.equal(vFoldPos.ok, true, `R3-M3 expected green before fold point, got ${JSON.stringify(vFoldPos.violations)}`);

    // R3-M3 Negative: unregistered text sitting right before fold point -> MUST still go red!
    const exitFoldedRogue = googleToCore({
        contents: [
            { role: "user", parts: [{ text: "m1" }, { text: nudgeText }, { text: rogueText }] },
            { role: "model", parts: [{ text: "thinking...", thought: true }] },
            { role: "user", parts: [{ text: "[Compressed conversation section] — summary of m3-m4" }] },
            { role: "user", parts: [{ text: "m5 post-fold tail" }] },
        ],
    }).msgs;
    const vFoldNeg = judgeInboundOutbound(entryFolded, exitFoldedRogue, {
        coveredIds,
        replayedGoogleInjections: [{ wireIndex: 0, text: nudgeText, kind: "nudge" }],
    });
    assert.equal(vFoldNeg.ok, false, "R3-M3 negative control: unregistered text before fold point must stay red");
    assert.ok(
        vFoldNeg.violations.some((v) => v.kind === "mid-history-drop" || v.kind === "carrier-drift"),
        `expected mid-history-drop or carrier-drift, got ${JSON.stringify(vFoldNeg.violations)}`,
    );
});

test("concatGoogleContentsSafely and appendGoogleTextToContents preserve role alternation and #3159/#5390", () => {
    const base: GoogleContent[] = [
        { role: "user", parts: [{ functionResponse: { name: "f", response: {}, id: "1" } }] },
    ];
    const loop: GoogleContent[] = [
        { role: "user", parts: [{ text: "retry" }] },
        { role: "model", parts: [{ text: "ok" }] },
    ];
    const mergedVertex = concatGoogleContentsSafely(base, loop, "gemini-2.5-pro");
    assert.equal(mergedVertex.length, 2);
    assert.equal(mergedVertex[0]!.parts[0]!.text, "retry");
    assert.ok(mergedVertex[0]!.parts[1]!.functionResponse);

    const mergedClaude = concatGoogleContentsSafely(base, loop, "claude-sonnet-4-5");
    assert.equal(mergedClaude.length, 2);
    assert.ok(mergedClaude[0]!.parts[0]!.functionResponse);
    assert.equal(mergedClaude[0]!.parts[1]!.text, "retry");

    const s3Out = appendGoogleTextToContents([{ role: "model", parts: [{ text: "hi" }] }], "tail", "gemini-2.5-pro");
    assert.deepEqual(s3Out, [
        { role: "model", parts: [{ text: "hi" }] },
        { role: "user", parts: [{ text: "tail" }] },
    ]);
});

test("M1 regression: e2e HTTP :countTokens passes invariant-judge with replayed injections and respects activeSysNotes", async () => {
    const received: { url: string; body: GoogleRequestBody }[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as GoogleRequestBody;
            received.push({ url: req.url ?? "", body });
            res.writeHead(200, { "content-type": "application/json" });
            if ((req.url ?? "").includes(":countTokens")) {
                res.end(JSON.stringify({ totalTokens: 420 }));
                return;
            }
            res.end(JSON.stringify({
                candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP", index: 0 }],
                usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 },
            }));
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upPort = (upstream.address() as { port: number }).port;
    const upUrl = `http://127.0.0.1:${upPort}`;

    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const proxy = await startServer(makeOpts(upUrl));
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${proxyPort}/bili/${upUrl}`;
    const BASE_SYS = Array.from({ length: 10 }, (_, i) => `count line ${i + 1}`).join("\n");

    const verdicts: JudgeVerdict[] = [];
    _setInvariantJudgeForTest(true, (v) => verdicts.push(v));

    try {
        const sid = "e2e-counttokens-m1";
        const c1 = [{ role: "user", parts: [{ text: "turn 1" }] }];
        const c2 = [
            ...c1,
            { role: "model", parts: [{ text: "reply 1" }] },
            { role: "user", parts: [{ text: "turn 2" }] },
        ];
        // Turn 1 establishes anchor; Turn 2 commits a sysNote onto turn 2.
        assert.equal((await fetch(`${baseUrl}/v1beta/models/gemini-test:generateContent`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({ contents: c1, systemInstruction: { parts: [{ text: BASE_SYS }] } }),
        })).status, 200);
        assert.equal((await fetch(`${baseUrl}/v1beta/models/gemini-test:generateContent`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({ contents: c2, systemInstruction: { parts: [{ text: `${BASE_SYS}\nCOUNT_RULE_A` }] } }),
        })).status, 200);

        const c3 = [
            ...c2,
            { role: "model", parts: [{ text: "reply 2" }] },
            { role: "user", parts: [{ text: "turn 3" }] },
        ];
        // :countTokens with active sysNote MUST replay it AND pass invariant-judge with ZERO violations!
        const ctRes = await fetch(`${baseUrl}/v1beta/models/gemini-test:countTokens`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({ contents: c3, systemInstruction: { parts: [{ text: `${BASE_SYS}\nCOUNT_RULE_A` }] } }),
        });
        assert.equal(ctRes.status, 200);
        const ctSent = received[received.length - 1]!;
        assert.ok(ctSent.url.includes(":countTokens"));
        const ctTurn2Text = (ctSent.body.contents?.[2]?.parts ?? []).map((p) => p.text ?? "").join("");
        assert.ok(ctTurn2Text.includes("COUNT_RULE_A"), "countTokens replays active sysNote onto anchored turn 2");
        assert.ok(verdicts.length >= 3, "invariant-judge ran on generateContent + countTokens");
        for (const v of verdicts) {
            assert.equal(v.ok, true, `M1: countTokens triggered false invariant-judge violation: ${JSON.stringify(v.violations)}`);
        }

        // If stableSystem.google notes were cleared (e.g. anchor reset before a failed turn), countTokens MUST NOT replay stale sysNote.
        const sess = getSession(sid);
        (sess.metadata["stableSystem.google"] as { notes: string[] }).notes = [];
        const ctRes2 = await fetch(`${baseUrl}/v1beta/models/gemini-test:countTokens`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({ contents: c3 }),
        });
        assert.equal(ctRes2.status, 200);
        const ctSent2 = received[received.length - 1]!;
        const ctTurn2TextAfterClear = (ctSent2.body.contents?.[2]?.parts ?? []).map((p) => p.text ?? "").join("");
        assert.ok(!ctTurn2TextAfterClear.includes("COUNT_RULE_A"), "countTokens omits stale sysNote once anchor notes are empty");
    } finally {
        _setInvariantJudgeForTest(false);
        proxy.close();
        proxy.closeIdleConnections?.();
        await once(proxy, "close");
        upstream.close();
        await once(upstream, "close");
    }
});

test("M2 & M3 regression: stale sysNotes do not resurrect after reset+500, and A->B->A->B round-trip preserves repeated diff", async () => {
    let statusToSend = 200;
    const received: GoogleRequestBody[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            received.push(JSON.parse(Buffer.concat(chunks).toString("utf8")) as GoogleRequestBody);
            if (statusToSend !== 200) {
                res.writeHead(statusToSend, { "content-type": "application/json" });
                res.end(JSON.stringify({ error: { code: statusToSend, message: "upstream fail" } }));
                return;
            }
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify({
                candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP", index: 0 }],
                usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 },
            }));
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upPort = (upstream.address() as { port: number }).port;
    const upUrl = `http://127.0.0.1:${upPort}`;

    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const proxy = await startServer(makeOpts(upUrl));
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${proxyPort}/bili/${upUrl}`;

    const post = async (sid: string, contents: unknown[], sys: string) => {
        const res = await fetch(`${baseUrl}/v1beta/models/gemini-test:generateContent`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": sid },
            body: JSON.stringify({ contents, systemInstruction: { parts: [{ text: sys }] } }),
        });
        await res.text();
        return res.status;
    };

    try {
        // --- Part A (M2): reset -> 500 failure -> local edit on new anchor must NOT resurrect OLD_RULE ---
        const sidM2 = "e2e-m2-no-resurrect";
        const SYS_A = Array.from({ length: 12 }, (_, i) => `alpha line ${i + 1}`).join("\n");
        const SYS_B = Array.from({ length: 12 }, (_, i) => `completely replaced beta section ${i + 1}`).join("\n");

        const t1 = [{ role: "user", parts: [{ text: "m2 turn 1" }] }];
        const t2 = [...t1, { role: "model", parts: [{ text: "a1" }] }, { role: "user", parts: [{ text: "m2 turn 2" }] }];
        const t3 = [...t2, { role: "model", parts: [{ text: "a2" }] }, { role: "user", parts: [{ text: "m2 turn 3" }] }];
        const t4 = [...t3, { role: "model", parts: [{ text: "a3" }] }, { role: "user", parts: [{ text: "m2 turn 4" }] }];

        assert.equal(await post(sidM2, t1, SYS_A), 200);
        assert.equal(await post(sidM2, t2, `${SYS_A}\nOLD_RULE_1`), 200);
        assert.ok(readGoogleWireInjections(getSession(sidM2)).entries.some((e) => e.text.includes("OLD_RULE_1")));

        // Turn 3: complete system rewrite resets stableSystem.google.notes = [], then upstream returns 500 (no commit!)
        statusToSend = 500;
        assert.equal(await post(sidM2, t3, SYS_B), 500);
        // Ledger still holds OLD_RULE_1 because Turn 3 failed before 2xx commit.
        assert.ok(readGoogleWireInjections(getSession(sidM2)).entries.some((e) => e.text.includes("OLD_RULE_1")));

        // Turn 4: local edit on new SYS_B returns 200. OLD_RULE_1 MUST NOT replay AND MUST be pruned on commit!
        statusToSend = 200;
        assert.equal(await post(sidM2, t4, `${SYS_B}\nNEW_RULE_2`), 200);
        const sentT4 = received[received.length - 1]!;
        const fullT4Text = (sentT4.contents ?? []).flatMap((c) => c.parts.map((p) => p.text ?? "")).join("\n");
        assert.ok(!fullT4Text.includes("OLD_RULE_1"), "M2: stale OLD_RULE_1 must NOT resurrect on turn 4");
        assert.ok(fullT4Text.includes("NEW_RULE_2"), "M2: fresh NEW_RULE_2 must be injected on turn 4");
        const finalEntriesM2 = readGoogleWireInjections(getSession(sidM2)).entries;
        assert.ok(!finalEntriesM2.some((e) => e.text.includes("OLD_RULE_1")), "M2: stale OLD_RULE_1 pruned on 200 commit");
        assert.ok(finalEntriesM2.some((e) => e.text.includes("NEW_RULE_2")), "M2: NEW_RULE_2 committed");

        // --- Part B (M3): A -> B -> A -> B round-trip produces duplicate diff text that MUST NOT be dropped ---
        const sidM3 = "e2e-m3-roundtrip";
        const BASE_RT = Array.from({ length: 12 }, (_, i) => `base rule ${i + 1}`).join("\n");
        const RT_A = `${BASE_RT}\nMODE=ALPHA`;
        const RT_B = `${BASE_RT}\nMODE=BETA`;

        const r1 = [{ role: "user", parts: [{ text: "rt 1" }] }];
        const r2 = [...r1, { role: "model", parts: [{ text: "ok1" }] }, { role: "user", parts: [{ text: "rt 2" }] }];
        const r3 = [...r2, { role: "model", parts: [{ text: "ok2" }] }, { role: "user", parts: [{ text: "rt 3" }] }];
        const r4 = [...r3, { role: "model", parts: [{ text: "ok3" }] }, { role: "user", parts: [{ text: "rt 4" }] }];
        const r5 = [...r4, { role: "model", parts: [{ text: "ok4" }] }, { role: "user", parts: [{ text: "rt 5" }] }];

        assert.equal(await post(sidM3, r1, RT_A), 200); // anchor = RT_A
        assert.equal(await post(sidM3, r2, RT_B), 200); // diff1: A->B anchored at r2
        assert.equal(await post(sidM3, r3, RT_A), 200); // diff2: B->A anchored at r3
        assert.equal(await post(sidM3, r4, RT_B), 200); // diff3: A->B (same text as diff1!) MUST inject on r4!

        const sentR4 = received[received.length - 1]!;
        const r4TailText = (sentR4.contents?.[sentR4.contents.length - 1]?.parts ?? []).map((p) => p.text ?? "").join("");
        assert.ok(r4TailText.includes("MODE=BETA"), "M3: second A->B transition must NOT be suppressed by Set dedup");

        // Turn 5: steady at RT_B -> replays all 3 notes (r2, r3, r4) byte-identically, NO 4th note on r5 tail!
        assert.equal(await post(sidM3, r5, RT_B), 200);
        const sentR5 = received[received.length - 1]!;
        assert.deepEqual(sentR5.contents!.slice(0, sentR4.contents!.length), sentR4.contents, "M3: turn 5 prefix matches turn 4 byte-for-byte");
        const r5TailText = (sentR5.contents?.[sentR5.contents.length - 1]?.parts ?? []).map((p) => p.text ?? "").join("");
        assert.ok(!r5TailText.includes("MODE=BETA"), "M3: steady turn 5 does not re-inject covered multiset note");

        // Round-2 adapter multiset parity: 2 copies of DIFF_AB in notes with 1 replayed entry still appends 1 copy to tail.
        const diffText = "[System prompt update]\nMODE=BETA";
        const baseCores: CoreMessage[] = [
            { id: "u1", role: "user", contentType: "text", text: "first" },
            { id: "a1", role: "assistant", contentType: "text", text: "reply" },
            { id: "u2", role: "user", contentType: "text", text: "second" },
        ];
        const adapter = createGoogleAdapter(
            { contents: [] },
            "sys",
            undefined,
            "gemini-test",
            [diffText, "[System prompt update]\nMODE=ALPHA", diffText],
            {
                replayEntries: [
                    { anchorId: "u1", kind: "sysNotes", text: diffText, committedSeq: 1 },
                    { anchorId: "u1", kind: "sysNotes", text: "[System prompt update]\nMODE=ALPHA", committedSeq: 2 },
                ],
            },
        );
        const r2Body = adapter.buildRequest(baseCores, "", {}) as { contents: GoogleContent[] };
        const u2Text = r2Body.contents[2]!.parts.map((p) => p.text ?? "").join("\n");
        assert.ok(u2Text.includes("MODE=BETA"), "M3 Round-2 adapter preserves second identical diffText via multiset count");
    } finally {
        proxy.close();
        proxy.closeIdleConnections?.();
        await once(proxy, "close");
        upstream.close();
        await once(upstream, "close");
    }
});

test("M4 regression: R3-M2 foldEpoch reconciliation unsuppresses when only an older foldEpoch nudge survives, and storeUnpromptedGate stays armed", async () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const core = createCore();
    const config = defaultConfig(240_000);
    const opts = makeOpts("http://127.0.0.1:1");
    const session = getSession("m4-foldepoch-reconcile");
    const logs: string[] = [];
    const log = (_lvl: string, msg: string) => { logs.push(msg); };

    const bigText = "y".repeat(12_000);
    const contents: GoogleContent[] = [];
    for (let i = 1; i <= 15; i++) {
        contents.push({ role: "user", parts: [{ text: `m4 user ${i}: ${bigText}` }] });
        contents.push({ role: "model", parts: [{ text: `m4 model ${i}: ${bigText}` }] });
    }
    // Include a real compress tool_call/tool_result pair so stripKernelSummaries genuinely strips acp_summary_b1
    // from finalCores while turn.messages (before stripKernelSummaries) still contains it.
    contents.push({
        role: "model",
        parts: [{ functionCall: { name: "compress", args: { content: "m00001-m00004 m4-early\nInitial exploration completed." }, id: "call_cmp_m4" } }],
    });
    contents.push({
        role: "user",
        parts: [{ functionResponse: { name: "compress", response: { output: "Compressed m00001-m00004 into b1." }, id: "call_cmp_m4" } }],
    });
    contents.push({ role: "model", parts: [{ text: "continued after fold" }] });
    contents.push({ role: "user", parts: [{ text: "m4 turn 16" }] });

    // Pre-seed a turn so kernel sees existing history and bumps nextRunId to 2 via a real fold on m00001-m00004.
    const { msgs: initMsgs } = googleToCore({ contents });
    const seedTurn = core.processTurn({ messages: initMsgs, state: session.state, config, tokenCount: 108_000, renderTags: "text-only" });
    session.state = seedTurn.state;
    const foldRes = core.applyCompression({
        ranges: [{
            startRef: "m00001",
            endRef: "m00004",
            topic: "m4-early",
            summary: "TASK AS OF THIS BLOCK: Initial exploration completed for m4 test.",
        }],
        messages: initMsgs,
        state: session.state,
        config,
    });
    assert.ok(foldRes.state.nextRunId === 2, `expected nextRunId=2, got ${foldRes.state.nextRunId}`);
    foldRes.state.blocks[0]!.compressCallId = "call_cmp_m4";
    session.state = foldRes.state;

    // Ledger has:
    // - E1: old foldEpoch=1 nudge on a STILL-LIVE user message (replayed!)
    // - E2: current foldEpoch=2 nudge whose anchorId is present in turn.messages at L487
    //       (triggering routine T1 dedup suppression) but non-replayable (assistant role),
    //       so replayRes.replayed ONLY contains E1 (foldEpoch=1), NOT E2 (foldEpoch=2).
    //       Without the M4 foldEpoch check, E1 would falsely satisfy `!replayed.some(p => p.kind === "nudge")`!
    const liveOldUserId = initMsgs[6]!.id; // live user message
    const nonReplayableAssistantId = initMsgs[7]!.id; // live assistant message (present in turnCoreIds, skipped by replay)

    commitGoogleWireInjections(session, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set([liveOldUserId, nonReplayableAssistantId]),
        activeSysNotes: [],
        pending: [
            { anchorId: liveOldUserId, kind: "nudge", text: "old-epoch-1-nudge", foldEpoch: 1 },
            { anchorId: nonReplayableAssistantId, kind: "nudge", text: "cur-epoch-2-non-replayable", foldEpoch: 2 },
        ],
    });

    session.state.nudge.lastNudgeShownTokens = 108_000;
    session.stats.lastInputTokens = 156_000;
    session.stats.lastInputTokensSource = "usage";
    const dummyTools = [{ functionDeclarations: [{ name: "read_file", description: "read", parameters: { type: "OBJECT", properties: {} } }] }];
    const p = await prepareGoogle(
        { tools: dummyTools, contents, generationConfig: { maxOutputTokens: 4096 } },
        opts,
        core,
        config,
        defaultPrompts,
        {},
        log,
        session,
        false,
        240_000,
        "gemini-test",
        true,
        true,
        "http://127.0.0.1:1",
        fakeReq({ "x-acp-session": session.id }),
    );
    // E1 (foldEpoch=1) replayed, E2 (foldEpoch=2) did NOT replay ->
    // R3-M2 MUST check foldEpoch===2, undo suppression, log R3-M2 unsuppressed, and inject a fresh nudge!
    assert.ok(p.googleReplayedInjections?.some((r) => r.text === "old-epoch-1-nudge" && r.foldEpoch === 1));
    assert.ok(!p.googleReplayedInjections?.some((r) => r.foldEpoch === 2));
    assert.ok(logs.some((l) => l.includes("R3-M2 unsuppressed")), `expected R3-M2 unsuppressed log, got ${JSON.stringify(logs)}`);
    assert.notEqual(p.googleRoutineT1DedupSuppressed, true, "M4: older foldEpoch=1 replay must NOT mask missing foldEpoch=2 nudge");
    assert.equal(p.nudgeOutcome, "injected", "M4: fresh T1 nudge injected after foldEpoch=2 mismatch");

    // Verify storeUnpromptedGate stays armed when googleRoutineT1DedupSuppressed is true (handle.ts:3767 contract)
    // and decays when neither injected nor dedup-suppressed.
    const gateSess = getSession("m4-gate-check");
    storeUnpromptedGate(gateSess, { nudgeInjected: true, requireNudge: true, requireRecommendation: false });
    const c1 = (gateSess.transient?.unpromptedGate as { credit: number }).credit;
    assert.ok(c1 >= 10, `expected replenished credit, got ${c1}`);
    storeUnpromptedGate(gateSess, { nudgeInjected: false, requireNudge: true, requireRecommendation: false });
    const c2 = (gateSess.transient?.unpromptedGate as { credit: number }).credit;
    assert.equal(c2, c1 - 1, "un-nudged model round decays credit by 1");
});

test("legacy storage fallback (no throw, in-memory replay) and v1internal envelope e2e replay", async () => {
    // Part A: BILI_STORAGE_UNIFIED=legacy with enabled:true degrades cleanly without throwing.
    const dir = mkdtempSync(path.join(tmpdir(), "bili-google-legacy-"));
    const prevMode = process.env.BILI_STORAGE_UNIFIED;
    process.env.BILI_STORAGE_UNIFIED = "legacy";
    try {
        const store = new SessionStore({ enabled: true, dir });
        _setStoreForTest(store);
        const sess = getSession("legacy-fallback-sess");
        const committed = commitGoogleWireInjections(sess, {
            baseEpoch: 0,
            baseSeq: 0,
            liveCoreIds: new Set(["u1"]),
            activeSysNotes: [],
            pending: [{ anchorId: "u1", kind: "nudge", text: "in-mem-nudge", foldEpoch: 1 }],
        });
        assert.equal(committed.committed, true);
        assert.equal(readGoogleWireInjections(sess).entries[0]!.text, "in-mem-nudge");
    } finally {
        if (prevMode === undefined) delete process.env.BILI_STORAGE_UNIFIED;
        else process.env.BILI_STORAGE_UNIFIED = prevMode;
        _setStoreForTest(new SessionStore({ enabled: false }));
        rmSync(dir, { recursive: true, force: true });
    }

    // Part B: v1internal envelope (/v1internal:generateContent) anchors & replays byte-identically.
    const receivedV1: Array<Record<string, unknown>> = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            receivedV1.push(JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>);
            res.writeHead(200, { "content-type": "application/json" });
            res.end(JSON.stringify({
                response: {
                    candidates: [{ content: { role: "model", parts: [{ text: "v1 ok" }] }, finishReason: "STOP", index: 0 }],
                    usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 },
                },
            }));
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upPort = (upstream.address() as { port: number }).port;
    const upUrl = `http://127.0.0.1:${upPort}`;

    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const proxy = await startServer(makeOpts(upUrl));
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${proxyPort}/bili/${upUrl}`;
    const BASE_SYS = Array.from({ length: 10 }, (_, i) => `v1internal sys ${i + 1}`).join("\n");

    try {
        const postV1 = async (contents: unknown[], sys: string) => {
            const res = await fetch(`${baseUrl}/v1internal:generateContent`, {
                method: "POST",
                headers: { "content-type": "application/json", "x-acp-session": "v1internal-replay-sess" },
                body: JSON.stringify({
                    project: "p-test",
                    model: "gemini-test",
                    request: { contents, systemInstruction: { parts: [{ text: sys }] } },
                }),
            });
            await res.text();
            return res.status;
        };
        const c1 = [{ role: "user", parts: [{ text: "v1 turn 1" }] }];
        const c2 = [...c1, { role: "model", parts: [{ text: "r1" }] }, { role: "user", parts: [{ text: "v1 turn 2" }] }];
        const c3 = [...c2, { role: "model", parts: [{ text: "r2" }] }, { role: "user", parts: [{ text: "v1 turn 3" }] }];

        assert.equal(await postV1(c1, BASE_SYS), 200);
        assert.equal(await postV1(c2, `${BASE_SYS}\nV1_NOTE`), 200);
        assert.equal(await postV1(c3, `${BASE_SYS}\nV1_NOTE`), 200);

        const req2Contents = (receivedV1[1]!.request as { contents: GoogleContent[] }).contents;
        const req3Contents = (receivedV1[2]!.request as { contents: GoogleContent[] }).contents;
        assert.deepEqual(req3Contents.slice(0, req2Contents.length), req2Contents, "v1internal prefix matches byte-for-byte");
    } finally {
        proxy.close();
        proxy.closeIdleConnections?.();
        await once(proxy, "close");
        upstream.close();
        await once(upstream, "close");
    }
});

test("invariant-judge with multi-part googleToCore split (functionResponse + multiple texts + inlineData) at same wireIndex", () => {
    const inboundContents: GoogleContent[] = [
        { role: "user", parts: [{ text: "inspect image and tool" }] },
        { role: "model", parts: [{ functionCall: { name: "stat", args: {}, id: "c1" } }] },
        {
            role: "user",
            parts: [
                { text: "user note part A" },
                { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } },
                { text: "user note part B" },
                { functionResponse: { name: "stat", response: { ok: true }, id: "c1" } },
            ],
        },
        { role: "model", parts: [{ text: "seen" }] },
        { role: "user", parts: [{ text: "next step" }] },
    ];
    const replayedText = "[ACP] Remember to compress old ranges.";
    const outboundContents = appendGoogleTextAtIndex(inboundContents, 2, replayedText, "gemini-2.5-pro");

    // Verify #3159 satisfied AND [textA, inlineData, textB] relative order preserved!
    const outParts = outboundContents[2]!.parts;
    assert.equal(outParts[0]!.text, "user note part A");
    assert.ok(outParts[1]!.inlineData);
    assert.equal(outParts[2]!.text, "user note part B");
    assert.equal(outParts[3]!.text, replayedText);
    assert.ok(outParts[4]!.functionResponse);

    const entryCores = googleToCore({ contents: inboundContents }).msgs;
    const exitCores = googleToCore({ contents: outboundContents }).msgs;
    // Positive: exact wireIndex=2 provenance exempts ONLY the replayed text core among the split multi-part user turn.
    const vOk = judgeInboundOutbound(
        entryCores,
        exitCores,
        {
            replayedGoogleInjections: [{ wireIndex: 2, text: replayedText, kind: "nudge", foldEpoch: 1 }],
        },
    );
    assert.equal(vOk.ok, true, `multi-part split should pass invariant-judge: ${JSON.stringify(vOk.violations)}`);

    // Negative: tampering with real user text "user note part B" at the SAME wireIndex MUST still be caught!
    const tamperedContents = outboundContents.map((c, idx) =>
        idx === 2
            ? { ...c, parts: c.parts.map((p) => (p.text === "user note part B" ? { text: "TAMPERED USER TEXT" } : p)) }
            : c,
    );
    const vTampered = judgeInboundOutbound(
        entryCores,
        googleToCore({ contents: tamperedContents }).msgs,
        {
            replayedGoogleInjections: [{ wireIndex: 2, text: replayedText, kind: "nudge", foldEpoch: 1 }],
        },
    );
    assert.equal(vTampered.ok, false, "tampered real user text at same wireIndex must NOT be hidden by replay provenance");
});

test("Outer-R2 M1 regression: same-anchor repeated sysNotes (A->B->A->B after compaction/500) commit in full order, replay byte-identically, and pass Round-2 continuity", () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    const sess = getSession("r2-m1-same-anchor-multiset");
    const activeSys = ["DIFF_AB", "DIFF_BA", "DIFF_AB"];
    // All 3 notes land on the same tail anchor u5 (e.g. after compaction reset or double-500).
    const commitRes = commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u5"]),
        activeSysNotes: activeSys,
        pending: [
            { anchorId: "u5", kind: "sysNotes", text: "DIFF_AB" },
            { anchorId: "u5", kind: "sysNotes", text: "DIFF_BA" },
            { anchorId: "u5", kind: "sysNotes", text: "DIFF_AB" },
        ],
    });
    assert.equal(commitRes.committed, true);
    assert.deepEqual(commitRes.droppedPending, []);
    const state = readGoogleWireInjections(sess);
    assert.deepEqual(
        state.entries.map((e) => e.text),
        ["DIFF_AB", "DIFF_BA", "DIFF_AB"],
        "M1: 3rd note DIFF_AB on same anchor u5 MUST NOT be deduplicated away",
    );

    // Concurrent duplicate commit with same activeSys must be idempotent (no 4th entry, no droppedPending).
    const dupRes = commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u5"]),
        activeSysNotes: activeSys,
        pending: [
            { anchorId: "u5", kind: "sysNotes", text: "DIFF_AB" },
            { anchorId: "u5", kind: "sysNotes", text: "DIFF_BA" },
            { anchorId: "u5", kind: "sysNotes", text: "DIFF_AB" },
        ],
    });
    assert.equal(dupRes.committed, false);
    assert.deepEqual(dupRes.droppedPending, []);
    assert.equal(readGoogleWireInjections(sess).entries.length, 3);

    // Next turn & Round-2 loop: u5 replays all 3 in exact order, nothing duplicated at tail, continuity green!
    const baseCores: CoreMessage[] = [
        { id: "u5", role: "user", contentType: "text", text: "hello" },
    ];
    const r1Built = buildGoogleContentsWithAnchors(baseCores, "gemini-2.5-pro");
    let r1Contents = r1Built.contents;
    for (const t of activeSys) r1Contents = appendGoogleTextToContents(r1Contents, t, "gemini-2.5-pro");

    let prov: GoogleReplayedInjectionProvenance[] = [];
    const adapter = createGoogleAdapter({}, undefined, undefined, "gemini-2.5-pro", activeSys, {
        replayEntries: state.entries,
        onReplayProvenance: (r) => {
            prov = r;
        },
    });
    const r2Cores: CoreMessage[] = [
        ...baseCores,
        { id: "acp_loop_r1_call", role: "assistant", contentType: "tool-call", toolName: "compress", toolCallId: "lc1", text: "{}" },
        { id: "acp_loop_r1_res", role: "user", contentType: "tool-result", toolName: "compress", toolCallId: "lc1", text: "ok" },
    ];
    const r2Req = adapter.buildRequest(r2Cores, "sys", {}) as { contents: GoogleContent[] };
    assert.deepEqual(r2Req.contents[0], r1Contents[0], "M1: Round-2 u5 must match Round-1 byte-for-byte");
    assert.equal(prov.length, 3);
    const verdicts: JudgeVerdict[] = [];
    _setInvariantJudgeForTest(true, (v) => verdicts.push(v));
    try {
        maybeJudgeContinuity(
            JSON.stringify({ contents: r1Contents }),
            JSON.stringify(r2Req),
            "google",
            "r2-m1-same-anchor-multiset",
            undefined,
            r2Req.contents,
            undefined,
            prov,
        );
        assert.equal(verdicts.length, 1);
        assert.equal(verdicts[0]!.ok, true, `M1 Round-2 continuity must be green: ${JSON.stringify(verdicts[0]!.violations)}`);
    } finally {
        _setInvariantJudgeForTest(false);
    }
});

test("Outer-R2 M2 regression: folding earlier sysNote anchor stops out-of-order replay of later sysNotes and re-anchors canonical order at tail", () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    const sess = getSession("r2-m2-sysnote-order");
    const activeSys = ["DIFF_A_TO_B", "DIFF_B_TO_C"];

    // Turn 2 anchored DIFF_A_TO_B on u2; Turn 3 anchored DIFF_B_TO_C on u3.
    commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u2", "u3"]),
        activeSysNotes: activeSys,
        pending: [
            { anchorId: "u2", kind: "sysNotes", text: "DIFF_A_TO_B" },
            { anchorId: "u3", kind: "sysNotes", text: "DIFF_B_TO_C" },
        ],
    });
    assert.equal(readGoogleWireInjections(sess).entries.length, 2);

    // Fold removes u2 while u3 remains live, and u4 is the new tail user turn.
    const postFoldCores: CoreMessage[] = [
        { id: "u3", role: "user", contentType: "text", text: "turn 3" },
        { id: "a3", role: "assistant", contentType: "text", text: "reply 3" },
        { id: "u4", role: "user", contentType: "text", text: "turn 4" },
    ];
    const built = buildGoogleContentsWithAnchors(postFoldCores, "gemini-2.5-pro");
    const replayRes = replayGoogleWireInjections(built.contents, built.anchors, readGoogleWireInjections(sess).entries, {
        model: "gemini-2.5-pro",
        activeSysNotes: activeSys,
    });
    // MUST NOT replay DIFF_B_TO_C at u3 when DIFF_A_TO_B@u2 is folded away!
    assert.equal(replayRes.replayedSysNoteCount, 0, "M2: broken sysNotes prefix must halt replay at cursor 0");
    assert.equal(replayRes.replayed.length, 0);
    assert.deepEqual(
        replayRes.contents[0]!.parts.map((p) => p.text),
        ["turn 3"],
        "M2: u3 must NOT carry out-of-order DIFF_B_TO_C",
    );

    // Caller appends activeSys.slice(replayedSysNoteCount) in canonical order onto u4 and commits.
    let out = replayRes.contents;
    const pending = activeSys.slice(replayRes.replayedSysNoteCount).map((text) => {
        out = appendGoogleTextToContents(out, text, "gemini-2.5-pro");
        return { anchorId: "u4", kind: "sysNotes" as const, text };
    });
    assert.deepEqual(
        out[2]!.parts.map((p) => p.text),
        ["turn 4", "DIFF_A_TO_B", "DIFF_B_TO_C"],
        "M2: u4 carries canonical order [DIFF_A_TO_B, DIFF_B_TO_C]",
    );
    const snap = readGoogleWireInjections(sess);
    commitGoogleWireInjections(sess, {
        baseEpoch: snap.epoch,
        baseSeq: snap.nextSeq,
        liveCoreIds: new Set(["u3", "u4"]),
        activeSysNotes: activeSys,
        pending,
    });
    // Old out-of-order DIFF_B_TO_C@u3 must be pruned; ledger now holds [DIFF_A_TO_B@u4, DIFF_B_TO_C@u4].
    const afterCommit = readGoogleWireInjections(sess);
    assert.deepEqual(
        afterCommit.entries.map((e) => `${e.anchorId}:${e.text}`),
        ["u4:DIFF_A_TO_B", "u4:DIFF_B_TO_C"],
    );
});

test("Outer-R2 M3 regression: 32-cap & oversize (>16384 chars) rejected pending injections flow to Round-2 ephemeralTail without loss, duplication, or continuity drift", () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    const sess = getSession("r2-m3-dropped-pending");

    // Fill ledger to MAX_GOOGLE_WIRE_INJECTIONS (32) with live nudges on u1..u32.
    const liveIds = new Set<string>(["u33"]);
    const fillPending = [];
    for (let i = 1; i <= MAX_GOOGLE_WIRE_INJECTIONS; i++) {
        const id = `u${i}`;
        liveIds.add(id);
        fillPending.push({ anchorId: id, kind: "nudge" as const, text: `old-nudge-${i}`, foldEpoch: 1 });
    }
    commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: liveIds,
        activeSysNotes: [],
        pending: fillPending,
    });
    assert.equal(readGoogleWireInjections(sess).entries.length, MAX_GOOGLE_WIRE_INJECTIONS);

    // Turn 33 appends both a new sysNote and a new nudge onto u33, but ledger is full (32/32).
    const capRes = commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: MAX_GOOGLE_WIRE_INJECTIONS,
        liveCoreIds: liveIds,
        activeSysNotes: ["SYS-AT-CAP"],
        pending: [
            { anchorId: "u33", kind: "sysNotes", text: "SYS-AT-CAP" },
            { anchorId: "u33", kind: "nudge", text: "NUDGE-AT-CAP", foldEpoch: 2 },
        ],
    });
    assert.equal(capRes.committed, false);
    assert.deepEqual(capRes.droppedPending, [
        { kind: "sysNotes", text: "SYS-AT-CAP" },
        { kind: "nudge", text: "NUDGE-AT-CAP" },
    ]);

    // Round-2 adapter receives droppedPending via ephemeralTail -> matches Round-1 byte-for-byte, no duplicate SYS-AT-CAP at loop tail!
    const baseCores: CoreMessage[] = [
        { id: "u33", role: "user", contentType: "text", text: "turn 33" },
    ];
    const r1Built = buildGoogleContentsWithAnchors(baseCores, "gemini-2.5-pro");
    let r1Contents = appendGoogleTextToContents(r1Built.contents, "SYS-AT-CAP", "gemini-2.5-pro");
    r1Contents = appendGoogleTextToContents(r1Contents, "NUDGE-AT-CAP", "gemini-2.5-pro");

    const adapter = createGoogleAdapter({}, undefined, undefined, "gemini-2.5-pro", ["SYS-AT-CAP"], {
        replayEntries: readGoogleWireInjections(sess).entries,
        ephemeralTail: capRes.droppedPending,
    });
    const r2Cores: CoreMessage[] = [
        ...baseCores,
        { id: "acp_loop_r1_call", role: "assistant", contentType: "tool-call", toolName: "compress", toolCallId: "lc1", text: "{}" },
        { id: "acp_loop_r1_res", role: "user", contentType: "tool-result", toolName: "compress", toolCallId: "lc1", text: "ok" },
    ];
    const r2Req = adapter.buildRequest(r2Cores, "sys", {}) as { contents: GoogleContent[] };
    assert.deepEqual(r2Req.contents[0], r1Contents[0], "M3: Round-2 u33 preserves cap-rejected sysNote + nudge verbatim");
    const allTexts = r2Req.contents.flatMap((c) => c.parts.map((p) => p.text ?? ""));
    assert.equal(allTexts.filter((t) => t === "SYS-AT-CAP").length, 1, "M3: SYS-AT-CAP must NOT be duplicated after loopCores");
    const verdictsM3: JudgeVerdict[] = [];
    _setInvariantJudgeForTest(true, (v) => verdictsM3.push(v));
    try {
        maybeJudgeContinuity(
            JSON.stringify({ contents: r1Contents }),
            JSON.stringify(r2Req),
            "google",
            "r2-m3-dropped-pending",
            undefined,
            r2Req.contents,
        );
        assert.equal(verdictsM3.length, 1);
        assert.equal(verdictsM3[0]!.ok, true, `M3 Round-2 continuity must be green: ${JSON.stringify(verdictsM3[0]!.violations)}`);
    } finally {
        _setInvariantJudgeForTest(false);
    }

    // Oversize sysNote (>16384 chars) followed by normal sysNote: both stay out of ledger as contiguous droppedPending!
    const sess2 = getSession("r2-m3-oversize");
    const hugeNote = "H".repeat(20_000);
    const smallNote = "SMALL-FOLLOWUP-DIFF";
    const overRes = commitGoogleWireInjections(sess2, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u1"]),
        activeSysNotes: [hugeNote, smallNote],
        pending: [
            { anchorId: "u1", kind: "sysNotes", text: hugeNote },
            { anchorId: "u1", kind: "sysNotes", text: smallNote },
        ],
    });
    assert.equal(overRes.committed, false);
    assert.equal(readGoogleWireInjections(sess2).entries.length, 0, "oversize sysNote halts subsequent sysNotes to keep ledger a contiguous prefix");
    assert.deepEqual(overRes.droppedPending, [
        { kind: "sysNotes", text: hugeNote },
        { kind: "sysNotes", text: smallNote },
    ]);

    // A-Minor-1 regression: concatGoogleContentsSafely preserves [textA, inlineData, textB, retryText, functionResponse] order.
    const mixedBase: GoogleContent[] = [
        {
            role: "user",
            parts: [
                { text: "textA" },
                { inlineData: { mimeType: "image/png", data: "iVBORw0KGgo=" } },
                { text: "textB" },
                { functionResponse: { name: "stat", response: { ok: true }, id: "c1" } },
            ],
        },
    ];
    const retryLoop: GoogleContent[] = [{ role: "user", parts: [{ text: "retryText" }] }];
    const merged = concatGoogleContentsSafely(mixedBase, retryLoop, "gemini-2.5-pro");
    assert.equal(merged.length, 1);
    assert.equal(merged[0]!.parts[0]!.text, "textA");
    assert.ok(merged[0]!.parts[1]!.inlineData);
    assert.equal(merged[0]!.parts[2]!.text, "textB");
    assert.equal(merged[0]!.parts[3]!.text, "retryText");
    assert.ok(merged[0]!.parts[4]!.functionResponse);
});

test("Outer-R3 M1 regression: concurrent divergent sysNotes (committedSeq > baseSeq) halts pending commit to droppedPending, and replay rejects inverted wireIndex", () => {
    _setStoreForTest(new SessionStore({ enabled: false }));

    // Part A: concurrent divergent sysNotes commit (R1 commits D1@u2, R2 with activeSys=[X1] must NOT append X1 after D1).
    const sess = getSession("r3-m1-concurrent-sys");
    commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u2"]),
        activeSysNotes: ["D1"],
        pending: [{ anchorId: "u2", kind: "sysNotes", text: "D1" }],
    });
    const r2Res = commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u2", "u3"]),
        activeSysNotes: ["X1"],
        pending: [{ anchorId: "u3", kind: "sysNotes", text: "X1" }],
    });
    // Ledger retains concurrent D1 without appending conflicting X1; X1 flows to droppedPending for R2's own Round-2!
    assert.equal(r2Res.committed, false);
    assert.deepEqual(readGoogleWireInjections(sess).entries.map((e) => e.text), ["D1"]);
    assert.deepEqual(r2Res.droppedPending, [{ kind: "sysNotes", text: "X1" }]);

    // Round-2 of R2 keeps X1 on u3 via ephemeralTail and passes continuity judge!
    const baseCores: CoreMessage[] = [
        { id: "u2", role: "user", contentType: "text", text: "turn 2" },
        { id: "a2", role: "assistant", contentType: "text", text: "reply 2" },
        { id: "u3", role: "user", contentType: "text", text: "turn 3" },
    ];
    const r1Built = buildGoogleContentsWithAnchors(baseCores, "gemini-2.5-pro");
    const r1Contents = appendGoogleTextToContents(r1Built.contents, "X1", "gemini-2.5-pro");
    const adapter = createGoogleAdapter({}, undefined, undefined, "gemini-2.5-pro", ["X1"], {
        replayEntries: readGoogleWireInjections(sess).entries,
        ephemeralTail: r2Res.droppedPending,
    });
    const r2Cores: CoreMessage[] = [
        ...baseCores,
        { id: "acp_loop_r1_call", role: "assistant", contentType: "tool-call", toolName: "compress", toolCallId: "lc1", text: "{}" },
        { id: "acp_loop_r1_res", role: "user", contentType: "tool-result", toolName: "compress", toolCallId: "lc1", text: "ok" },
    ];
    const r2Req = adapter.buildRequest(r2Cores, "sys", {}) as { contents: GoogleContent[] };
    assert.deepEqual(r2Req.contents.slice(0, 3), r1Contents, "R3-M1: Round-2 matches Round-1 byte-for-byte");
    const allTexts = r2Req.contents.flatMap((c) => c.parts.map((p) => p.text ?? ""));
    assert.equal(allTexts.filter((t) => t === "X1").length, 1, "R3-M1: X1 must NOT duplicate after loopCores");
    const verdicts: JudgeVerdict[] = [];
    _setInvariantJudgeForTest(true, (v) => verdicts.push(v));
    try {
        maybeJudgeContinuity(JSON.stringify({ contents: r1Contents }), JSON.stringify(r2Req), "google", "r3-m1-concurrent-sys", undefined, r2Req.contents);
        assert.equal(verdicts.length, 1);
        assert.equal(verdicts[0]!.ok, true, `R3-M1 continuity failed: ${JSON.stringify(verdicts[0]!.violations)}`);
    } finally {
        _setInvariantJudgeForTest(false);
    }

    // Part B: inverted wireIndex guard in replayGoogleWireInjections + commitGoogleWireInjections prevention & self-healing (Outer-R4 M1).
    const built = buildGoogleContentsWithAnchors(baseCores, "gemini-2.5-pro");
    const invReplay = replayGoogleWireInjections(
        built.contents,
        built.anchors,
        [
            { anchorId: "u3", kind: "sysNotes", text: "S1", committedSeq: 1 },
            { anchorId: "u2", kind: "sysNotes", text: "S2", committedSeq: 2 },
        ],
        { model: "gemini-2.5-pro", activeSysNotes: ["S1", "S2"] },
    );
    assert.equal(invReplay.replayedSysNoteCount, 1, "inverted wireIndex S2@u2 < S1@u3 must halt sysNotes replay");
    assert.deepEqual(invReplay.replayed.map((r) => r.text), ["S1"]);

    // Stage 1 prevention: concurrent R2 (S1@u4) commits first, then R1 (shorter history {u3}, S1@u3 + S2@u3) commits.
    // Because u4 is not in R1's liveCoreWireIndex, R1 MUST NOT create an inverted [S1@u4, S2@u3] ledger.
    const sessInv = getSession("r4-m1-wireindex-order");
    commitGoogleWireInjections(sessInv, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u3", "u4"]),
        liveCoreWireIndex: new Map([["u3", 0], ["u4", 2]]),
        activeSysNotes: ["S1"],
        pending: [{ anchorId: "u4", kind: "sysNotes", text: "S1" }],
    });
    const r1ShorterRes = commitGoogleWireInjections(sessInv, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u3"]),
        liveCoreWireIndex: new Map([["u3", 0]]),
        activeSysNotes: ["S1", "S2"],
        pending: [
            { anchorId: "u3", kind: "sysNotes", text: "S1" },
            { anchorId: "u3", kind: "sysNotes", text: "S2" },
        ],
    });
    assert.equal(r1ShorterRes.committed, false);
    assert.deepEqual(
        readGoogleWireInjections(sessInv).entries.map((e) => `${e.anchorId}:${e.text}`),
        ["u4:S1"],
        "R4-M1 Stage 1: concurrent shorter request must NOT append inverted S2@u3 after S1@u4",
    );
    assert.deepEqual(r1ShorterRes.droppedPending, [
        { kind: "sysNotes", text: "S1" },
        { kind: "sysNotes", text: "S2" },
    ]);

    // Stage 2 self-healing: even if a pre-existing ledger somehow holds inverted [S1@u4, S2@u3],
    // a normal turn with liveCoreWireIndex={u3:0, u4:2, u5:4} prunes S2@u3 and commits S2@u5 in one shot!
    const sessHeal = getSession("r4-m1-self-heal");
    commitGoogleWireInjections(sessHeal, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u3", "u4"]),
        activeSysNotes: ["S1", "S2"],
        pending: [
            { anchorId: "u4", kind: "sysNotes", text: "S1" },
            { anchorId: "u3", kind: "sysNotes", text: "S2" },
        ],
    });
    const snapHeal = readGoogleWireInjections(sessHeal);
    const healRes = commitGoogleWireInjections(sessHeal, {
        baseEpoch: snapHeal.epoch,
        baseSeq: snapHeal.nextSeq,
        liveCoreIds: new Set(["u3", "u4", "u5"]),
        liveCoreWireIndex: new Map([["u3", 0], ["u4", 2], ["u5", 4]]),
        activeSysNotes: ["S1", "S2"],
        pending: [{ anchorId: "u5", kind: "sysNotes", text: "S2" }],
    });
    assert.equal(healRes.committed, true);
    assert.deepEqual(healRes.droppedPending, []);
    assert.deepEqual(
        readGoogleWireInjections(sessHeal).entries.map((e) => `${e.anchorId}:${e.text}`),
        ["u4:S1", "u5:S2"],
        "R4-M1 Stage 2: normal turn self-heals inverted S2@u3 by pruning it and anchoring S2@u5",
    );
});

test("Outer-R3 M2 (A) regression: oversize sysNote + trailing nudge on same tail route together to droppedPending preserving [sysNote, nudge] order in Round-2", () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    const sess = getSession("r3-m2-a-order");
    const hugeNote = "X".repeat(20_000);
    const nudgeText = "[ACP NUDGE] compress earlier turns";

    const commitRes = commitGoogleWireInjections(sess, {
        baseEpoch: 0,
        baseSeq: 0,
        liveCoreIds: new Set(["u2"]),
        activeSysNotes: [hugeNote],
        pending: [
            { anchorId: "u2", kind: "sysNotes", text: hugeNote },
            { anchorId: "u2", kind: "nudge", text: nudgeText, foldEpoch: 1 },
        ],
    });
    assert.equal(commitRes.committed, false);
    assert.equal(readGoogleWireInjections(sess).entries.length, 0, "trailing nudge after rejected sysNote must not jump ahead into ledger");
    assert.deepEqual(commitRes.droppedPending, [
        { kind: "sysNotes", text: hugeNote },
        { kind: "nudge", text: nudgeText },
    ]);

    const baseCores: CoreMessage[] = [{ id: "u2", role: "user", contentType: "text", text: "hello" }];
    const r1Built = buildGoogleContentsWithAnchors(baseCores, "gemini-2.5-pro");
    let r1Contents = appendGoogleTextToContents(r1Built.contents, hugeNote, "gemini-2.5-pro");
    r1Contents = appendGoogleTextToContents(r1Contents, nudgeText, "gemini-2.5-pro");

    const adapter = createGoogleAdapter({}, undefined, undefined, "gemini-2.5-pro", [hugeNote], {
        replayEntries: readGoogleWireInjections(sess).entries,
        ephemeralTail: commitRes.droppedPending,
    });
    const r2Cores: CoreMessage[] = [
        ...baseCores,
        { id: "acp_loop_r1_call", role: "assistant", contentType: "tool-call", toolName: "compress", toolCallId: "lc1", text: "{}" },
        { id: "acp_loop_r1_res", role: "user", contentType: "tool-result", toolName: "compress", toolCallId: "lc1", text: "ok" },
    ];
    const r2Req = adapter.buildRequest(r2Cores, "sys", {}) as { contents: GoogleContent[] };
    assert.deepEqual(r2Req.contents[0]!.parts.map((p) => p.text), ["hello", hugeNote, nudgeText], "exact [hello, hugeNote, nudge] order preserved");
    const verdicts: JudgeVerdict[] = [];
    _setInvariantJudgeForTest(true, (v) => verdicts.push(v));
    try {
        maybeJudgeContinuity(JSON.stringify({ contents: r1Contents }), JSON.stringify(r2Req), "google", "r3-m2-a-order", undefined, r2Req.contents);
        assert.equal(verdicts.length, 1);
        assert.equal(verdicts[0]!.ok, true, `R3-M2-A continuity must be green: ${JSON.stringify(verdicts[0]!.violations)}`);
    } finally {
        _setInvariantJudgeForTest(false);
    }
});

test("Outer-R3 M2 (B) regression: Round-1 fold removing earlier sysNote anchor skips out-of-order ephemeralTail sysNote and re-appends canonical [DIFF_1, DIFF_2] at tail", () => {
    // Turn 2 anchored DIFF_1@u2; Turn 3 had ephemeralTail=[DIFF_2, NUDGE_3] (e.g. S3 or cap-rejected).
    // Round-1 compress folded u2 away, so Round-2 baseCores only contains u3+a3.
    const postFoldBase: CoreMessage[] = [
        { id: "u3", role: "user", contentType: "text", text: "turn 3" },
        { id: "a3", role: "assistant", contentType: "text", text: "model tail" },
    ];
    const r2Cores: CoreMessage[] = [
        ...postFoldBase,
        { id: "acp_loop_r1_call", role: "assistant", contentType: "tool-call", toolName: "compress", toolCallId: "lc1", text: "{}" },
        { id: "acp_loop_r1_res", role: "user", contentType: "tool-result", toolName: "compress", toolCallId: "lc1", text: "ok" },
    ];
    const adapter = createGoogleAdapter({}, undefined, undefined, "gemini-2.5-pro", ["DIFF_1", "DIFF_2"], {
        replayEntries: [{ anchorId: "u2", kind: "sysNotes", text: "DIFF_1", committedSeq: 1 }],
        ephemeralTail: [
            { kind: "sysNotes", text: "DIFF_2" },
            { kind: "nudge", text: "NUDGE_3" },
        ],
    });
    const r2Req = adapter.buildRequest(r2Cores, "sys", {}) as { contents: GoogleContent[] };
    const allTexts = r2Req.contents.flatMap((c) => c.parts.map((p) => p.text ?? "").filter(Boolean));
    assert.equal(allTexts.filter((t) => t === "DIFF_1").length, 1, "DIFF_1 appears exactly once");
    assert.equal(allTexts.filter((t) => t === "DIFF_2").length, 1, "DIFF_2 appears exactly once (no duplicate)");
    assert.equal(allTexts.filter((t) => t === "NUDGE_3").length, 1, "NUDGE_3 still preserved");
    assert.ok(
        allTexts.indexOf("DIFF_1") < allTexts.indexOf("DIFF_2"),
        `canonical diff order DIFF_1 < DIFF_2 violated: ${JSON.stringify(allTexts)}`,
    );
});
