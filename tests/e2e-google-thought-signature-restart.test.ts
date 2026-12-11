import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { once } from "node:events";
import { defaultConfig } from "acp-kernel";
import { googleToCore } from "acp-kernel/wire";
import { startServer } from "../src/server.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import { _resetSessionsForTest, getSession, listSessions, markDirty, snapshotMessages } from "../src/session.ts";
import type { ProxyOptions } from "../src/config.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";

function listen(server: http.Server): Promise<void> {
    if (server.listening) return Promise.resolve();
    return once(server, "listening").then(() => undefined);
}

function close(server: http.Server): Promise<void> {
    server.closeAllConnections?.();
    const { promise, resolve, reject } = Promise.withResolvers<void>();
    server.close((error) => (error ? reject(error) : resolve()));
    return promise;
}

type GooglePart = {
    text?: string;
    thought?: boolean;
    thoughtSignature?: string;
    functionCall?: { name: string; args?: unknown; id?: string };
    functionResponse?: { name: string; response?: unknown; id?: string };
};
type GoogleContent = { role: string; parts: GooglePart[] };

function v1InternalFrame(parts: GooglePart[], finishReason?: string): string {
    const candidate: Record<string, unknown> = { content: { role: "model", parts }, index: 0 };
    if (finishReason) candidate.finishReason = finishReason;
    return `data: ${JSON.stringify({
        response: {
            candidates: [candidate],
            modelVersion: "gemini-4-neon-high",
            usageMetadata: { promptTokenCount: 4000, cachedContentTokenCount: 0, candidatesTokenCount: 40, totalTokenCount: 4040 },
        },
    })}\n\n`;
}

/** Enforces Gemini's thought_signature contract: every model content carrying
 *  any functionCall part MUST carry a non-empty thoughtSignature on its first
 *  functionCall (or earlier part in that content), otherwise return 400. */
function checkGeminiThoughtSignatures(contents: GoogleContent[]): string | null {
    for (let i = 0; i < contents.length; i++) {
        const c = contents[i]!;
        if (c.role !== "model" || !Array.isArray(c.parts)) continue;
        const firstFcIdx = c.parts.findIndex((p) => p && typeof p === "object" && p.functionCall !== undefined);
        if (firstFcIdx === -1) continue;
        const signed = c.parts.slice(0, firstFcIdx + 1).some(
            (p) => typeof p.thoughtSignature === "string" && p.thoughtSignature.length > 0,
        );
        if (!signed) {
            const name = c.parts[firstFcIdx]?.functionCall?.name ?? "unknown";
            return `Function call is missing a thought_signature in functionCall parts. Additional data, function call \`${name}\`, position ${i + 1}.`;
        }
    }
    return null;
}

function makeOptions(upstreamPort: number): ProxyOptions {
    return {
        port: 0,
        host: "127.0.0.1",
        upstream: "http://127.0.0.1",
        routes: { [`http://127.0.0.1:${upstreamPort}`]: { models: { "gemini-4-neon-high": { context: 150000 } } } } as ProxyOptions["routes"],
        modelContextLimit: 150000,
        // preserveRecentMessages: 1 protects only the trailing sibling pair (m00007 + m00009),
        // leaving Turn 2's signed lead (m00006 + m00008) unprotected so compressing m00002-m00008
        // genuinely exercises the #7913 turn-integrity boundary (reverts fail with HTTP 400).
        kernelConfig: defaultConfig(150000, {
            preserveRecentMessages: 1,
            preserveRecentTokens: 100,
            compress: { minCompressRange: 50, maxSummaryLength: 20000, minSummaryLength: 10 },
        }),
        compress: { injectTool: true, injectNudge: false },
        promptCache: { routing: "auto" },
        sessionHeader: "x-acp-session",
        log: false,
        debug: false,
        passthrough: false,
        autoUpdate: false,
        autoRestartOnUpdate: false,
        advisoryCheck: false,
        releaseNotesCheck: false,
        compat: { roles: {} },
        streamErrorShape: "protocol",
        passthroughSource: null,
        updateTag: "latest",
        mitm: { enabled: false, domains: [] },
    };
}

function buildAntigravityHistory(): GoogleContent[] {
    const pad = "x".repeat(400);
    return [
        { role: "user", parts: [{ text: `Initial prompt ${pad}` }] },
        {
            role: "model",
            parts: [
                { functionCall: { name: "default_api:run_command", args: { cmd: "ls" }, id: "call_1a" }, thoughtSignature: "SIG_TURN_1" },
                { functionCall: { name: "default_api:read_file", args: { path: "a.ts" }, id: "call_1b" } },
            ],
        },
        {
            role: "user",
            parts: [
                { functionResponse: { name: "default_api:run_command", id: "call_1a", response: { output: `out1 ${pad}` } } },
                { functionResponse: { name: "default_api:read_file", id: "call_1b", response: { output: `out2 ${pad}` } } },
            ],
        },
        {
            role: "model",
            parts: [
                { functionCall: { name: "default_api:run_command", args: { cmd: "git status" }, id: "call_2a" }, thoughtSignature: "SIG_TURN_2" },
                { functionCall: { name: "default_api:read_file", args: { path: "b.ts" }, id: "call_2b" } },
            ],
        },
        {
            role: "user",
            parts: [
                { functionResponse: { name: "default_api:run_command", id: "call_2a", response: { output: `out3 ${pad}` } } },
                { functionResponse: { name: "default_api:read_file", id: "call_2b", response: { output: `out4 ${pad}` } } },
            ],
        },
    ];
}

test("e2e google v1internal: parallel tool calls + compress across protected boundary + restart resume stays 200 with valid thoughtSignature", async () => {
    setRegistryForTest({});
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "bili-sig-e2e-"));
    let reqCount = 0;
    let sigErrors = 0;
    const upstreamPayloads: string[] = [];

    const mockUpstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { request?: { contents?: GoogleContent[] }; contents?: GoogleContent[] };
            const contents = raw.request?.contents ?? raw.contents ?? [];
            upstreamPayloads.push(JSON.stringify(contents));
            reqCount++;

            const sigErr = checkGeminiThoughtSignatures(contents);
            if (sigErr) {
                sigErrors++;
                res.writeHead(400, { "content-type": "application/json" });
                res.end(JSON.stringify({ error: { code: 400, message: sigErr, status: "INVALID_ARGUMENT" } }));
                return;
            }

            res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
            if (reqCount === 1) {
                // Request 1: emit compress covering turn 1 AND straddling turn 2's signed lead (m00002..m00008).
                res.write(v1InternalFrame([
                    {
                        functionCall: {
                            name: "compress",
                            id: "call_cmp_1",
                            args: { content: "m00002-m00008 parallel turns\nTurn 1 ran ls and read a.ts." },
                        },
                        thoughtSignature: "SIG_COMPRESS_CALL",
                    },
                ], "STOP"));
            } else {
                // Re-request after compress AND post-restart turn: emit a normal tool call.
                res.write(v1InternalFrame([
                    {
                        functionCall: {
                            name: "default_api:read_file",
                            id: `call_next_${reqCount}`,
                            args: { path: "done.ts" },
                        },
                        thoughtSignature: `SIG_NEXT_${reqCount}`,
                    },
                ], "STOP"));
            }
            res.end();
        });
    });

    await new Promise<void>((resolve) => mockUpstream.listen(0, "127.0.0.1", resolve));
    const upstreamPort = (mockUpstream.address() as { port: number }).port;
    const upstreamOrigin = `http://127.0.0.1:${upstreamPort}`;
    const convId = "11111111-2222-4333-8444-555555555555";
    const history = buildAntigravityHistory();

    let server1: http.Server | null = null;
    let server2: http.Server | null = null;

    try {
        // --- Phase 1: run server 1, trigger compress across protected boundary ---
        _resetSessionsForTest();
        const store1 = new SessionStore({ dir: tmpDir, debounceMs: 5, enabled: true });
        _setStoreForTest(store1);
        server1 = await startServer(makeOptions(upstreamPort));
        await listen(server1);
        const port1 = (server1.address() as { port: number }).port;

        const body1 = {
            model: "gemini-4-neon-high",
            project: "test-proj",
            userAgent: "antigravity",
            request: {
                sessionId: convId,
                contents: history,
                systemInstruction: { parts: [{ text: `You are a helpful coding assistant.\nConversation ID: ${convId}` }] },
                tools: [{ functionDeclarations: [{ name: "default_api:run_command" }, { name: "default_api:read_file" }] }],
                generationConfig: { maxOutputTokens: 8192 },
            },
        };
        const resp1 = await fetch(`http://127.0.0.1:${port1}/bili/${upstreamOrigin}/v1internal:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify(body1),
        });
        const text1 = await resp1.text();
        assert.equal(resp1.status, 200, `Phase 1 failed with ${resp1.status}: ${text1}`);
        assert.equal(sigErrors, 0, "Zero thought_signature 400s during compress + re-request");
        assert.ok(reqCount >= 2, `Expected compress loop re-request, saw reqCount=${reqCount}`);
        assert.ok(text1.includes("default_api:read_file"), "Follow-up tool call returned after compress");

        // Verify compression ACTUALLY created an active block (not a protected-zone no-op):
        // Turn 1 folded into summary, while Turn 2's signed lead stayed intact.
        const liveSess1 = listSessions().find((s) => s.id === convId);
        assert.ok(liveSess1, "Session 1 must exist");
        const active1 = liveSess1.state.blocks.filter((b) => b.active);
        assert.equal(active1.length, 1, "Phase 1 must create exactly 1 active block");
        const reReqPayload = upstreamPayloads[1] ?? "";
        assert.ok(reReqPayload.includes("Turn 1 ran ls and read a.ts."), "Re-request carries folded Turn 1 summary");
        assert.ok(/Withdrawn.*turn/i.test(reReqPayload), "Compress receipt confirms #7913 turn-integrity withdrawal fired (non-vacuous)");
        assert.ok(!reReqPayload.includes("call_1a"), "Turn 1 raw call must be folded away");
        assert.ok(reReqPayload.includes("SIG_TURN_2"), "Turn 2 signed lead must be withdrawn and stay intact");

        // Flush to SQLite and simulate full service restart.
        await store1.flushAll(listSessions());
        await close(server1);
        server1 = null;
        _resetSessionsForTest();

        // --- Phase 2: cold-load restart against the SAME SQLite store ---
        const store2 = new SessionStore({ dir: tmpDir, debounceMs: 5, enabled: true });
        _setStoreForTest(store2);
        server2 = await startServer(makeOptions(upstreamPort));
        await listen(server2);
        const port2 = (server2.address() as { port: number }).port;

        const historyTurn2: GoogleContent[] = [
            ...history,
            {
                role: "model",
                parts: [{ functionCall: { name: "default_api:read_file", args: { path: "done.ts" }, id: "call_next_2" }, thoughtSignature: "SIG_NEXT_2" }],
            },
            {
                role: "user",
                parts: [{ functionResponse: { name: "default_api:read_file", id: "call_next_2", response: { output: "file contents" } } }],
            },
        ];
        const resp2 = await fetch(`http://127.0.0.1:${port2}/bili/${upstreamOrigin}/v1internal:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({ ...body1, request: { ...body1.request, contents: historyTurn2 } }),
        });
        const text2 = await resp2.text();
        assert.equal(resp2.status, 200, `Phase 2 post-restart failed with ${resp2.status}: ${text2}`);
        assert.equal(sigErrors, 0, "Zero thought_signature 400s after restart cold-load");
        assert.ok(text2.includes("default_api:read_file"), "Tool call completes cleanly after restart");
        const postRestartPayload = upstreamPayloads[upstreamPayloads.length - 1] ?? "";
        assert.ok(postRestartPayload.includes("Turn 1 ran ls and read a.ts."), "Cold-loaded block summary persists after restart");
        assert.ok(!postRestartPayload.includes("call_1a"), "Turn 1 stays folded after restart");
        assert.ok(postRestartPayload.includes("SIG_TURN_2"), "Turn 2 stays signed after restart");
        await store2.flushAll(listSessions());
    } finally {
        if (server1) await close(server1).catch(() => undefined);
        if (server2) await close(server2).catch(() => undefined);
        _setStoreForTest(new SessionStore({ enabled: false }));
        _resetSessionsForTest();
        await close(mockUpstream).catch(() => undefined);
        fs.rmSync(tmpDir, { recursive: true, force: true });
    }
});

test("e2e google v1internal: cold-load self-heals legacy persisted split block (0.1.219 index.db shape) without 400", async () => {
    setRegistryForTest({});
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "bili-sig-legacy-"));
    let sigErrors = 0;
    let sawRescuedLeadSig = false;
    let lastUpstreamPayload = "";

    const mockUpstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { request?: { contents?: GoogleContent[] }; contents?: GoogleContent[] };
            const contents = raw.request?.contents ?? raw.contents ?? [];
            lastUpstreamPayload = JSON.stringify(contents);
            const sigErr = checkGeminiThoughtSignatures(contents);
            if (sigErr) {
                sigErrors++;
                res.writeHead(400, { "content-type": "application/json" });
                res.end(JSON.stringify({ error: { code: 400, message: sigErr, status: "INVALID_ARGUMENT" } }));
                return;
            }
            if (lastUpstreamPayload.includes("SIG_TURN_2")) sawRescuedLeadSig = true;
            res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
            res.write(v1InternalFrame([{ text: "Recovered cleanly!" }], "STOP"));
            res.end();
        });
    });

    await new Promise<void>((resolve) => mockUpstream.listen(0, "127.0.0.1", resolve));
    const upstreamPort = (mockUpstream.address() as { port: number }).port;
    const upstreamOrigin = `http://127.0.0.1:${upstreamPort}`;
    const convId = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
    const history = buildAntigravityHistory();
    const { msgs } = googleToCore({ contents: history });

    let server: http.Server | null = null;

    try {
        // Seed a legacy pre-0.1.219-fix broken block in SQLite:
        // folds msgs[1..5] (turn 1 + turn 2's SIGNED lead call msgs[5] + its result msgs[7]),
        // while leaving turn 2's UNSIGNED sibling msgs[6] and its result msgs[8] uncovered!
        _resetSessionsForTest();
        const store1 = new SessionStore({ dir: tmpDir, debounceMs: 5, enabled: true });
        _setStoreForTest(store1);
        const sess = getSession(convId, { protocol: "google" });
        const badCovered = [msgs[1]!.id, msgs[2]!.id, msgs[3]!.id, msgs[4]!.id, msgs[5]!.id, msgs[7]!.id];
        sess.state.blocks.push({
            blockId: "b1",
            runId: "r1",
            tier: 1,
            summary: "Legacy split fold",
            directMessageIds: badCovered,
            effectiveMessageIds: badCovered,
            directBlockIds: [],
            createdAt: Date.now() - 60_000,
            compressedTokens: 1000,
            survivedCount: 0,
            generation: "young",
            active: true,
            startSeq: 1,
            endSeq: 7,
        });
        snapshotMessages(sess, msgs);
        markDirty(sess);
        await store1.writeNow(sess);
        await store1.flushAll([]);
        _resetSessionsForTest();

        // Cold-load from the pre-corrupted SQLite store and send a request!
        const store2 = new SessionStore({ dir: tmpDir, debounceMs: 5, enabled: true });
        _setStoreForTest(store2);
        server = await startServer(makeOptions(upstreamPort));
        await listen(server);
        const port = (server.address() as { port: number }).port;

        const resp = await fetch(`http://127.0.0.1:${port}/bili/${upstreamOrigin}/v1internal:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
                model: "gemini-4-neon-high",
                project: "test-proj",
                userAgent: "antigravity",
                request: {
                    sessionId: convId,
                    contents: history,
                    systemInstruction: { parts: [{ text: `You are a helpful coding assistant.\nConversation ID: ${convId}` }] },
                    tools: [{ functionDeclarations: [{ name: "default_api:run_command" }, { name: "default_api:read_file" }] }],
                    generationConfig: { maxOutputTokens: 8192 },
                },
            }),
        });
        const bodyText = await resp.text();
        assert.equal(resp.status, 200, `Legacy split recovery failed with ${resp.status}: ${bodyText}`);
        assert.equal(sigErrors, 0, "Zero thought_signature 400s on legacy split block cold-load");
        assert.ok(lastUpstreamPayload.includes("Legacy split fold"), "Must genuinely cold-load the seeded legacy split block (not a new pfa session)");
        assert.ok(!lastUpstreamPayload.includes("call_1a"), "Turn 1 stays folded under the cold-loaded legacy block");
        assert.ok(sawRescuedLeadSig, "Rescued SIG_TURN_2 lead signature reached upstream intact");
        await store2.flushAll(listSessions());
    } finally {
        if (server) await close(server).catch(() => undefined);
        _setStoreForTest(new SessionStore({ enabled: false }));
        _resetSessionsForTest();
        await close(mockUpstream).catch(() => undefined);
        fs.rmSync(tmpDir, { recursive: true, force: true });
    }
});
