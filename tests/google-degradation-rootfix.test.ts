// Root-fix regression suite for Google SSE semantic degradation.
//
// Covers Contract 2 of the locked inner-loop spec:
//  - 10-turn Google replay (prepareGoogle + createGoogleAdapter +
//    runCompressLoop): zero leading newlines per turn, zero acp tags on model
//    turns, acp tags preserved on user turns, compress resolves assistant+user
//    refs, and prior-turn wire bytes stay byte-identical (prefix cache).
//  - Positive breaker gates: >=15 consecutive newlines (single, 1-byte, CRLF,
//    after "user\n"), >=2 SYSTEM_MESSAGE closing tags, >=2 acp closing tags,
//    signed visible + thought:true trips (no leak, no finishReason bypass),
//    Round-2 internal re-request abort (attemptAbort, not clientAbort, and no
//    further reRequest), unclosed backtick + single newline bypass, and
//    thought:true + empty visible text trip not triggering #732.
//  - Negative (zero false-positive) gates: 14 newlines before prose /
//    functionCall / EOF, 20 newlines inside fences, single tags, inline
//    backticked and fenced tags, inline-quoted tags in thought.
//
// XML literals use hex escapes per AGENTS.md KDD #2.

import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import { createCore, createInitialState, defaultConfig, defaultPrompts } from "acp-kernel";
import type { Config, CoreMessage } from "acp-kernel";
import { type GoogleContent, type GoogleRequestBody } from "acp-kernel/wire";
import { createGoogleDegradationBreaker } from "../src/loop/google-degradation-guard.ts";
import { createGoogleAdapter, runCompressLoop } from "../src/loop/index.ts";
import type { CompressLoopAdapter, LoopCtx, ParsedStreamEvent } from "../src/loop/index.ts";
import { buildCompressSystemPrompt } from "../src/compress-tool.ts";
import { prepareGoogle } from "../src/server/prepare-google.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { getSession, type Session } from "../src/session.ts";
import type { ProxyOptions } from "../src/config.ts";
import { startServer } from "../src/server.ts";
import { setLogCapture } from "../src/logger.ts";

const SYS_CLOSE = "\x3c/SYSTEM_MESSAGE\x3e";
const ACP_CLOSE = "\x3c/acp\x3e";
const ACP_TAG_RE = /\x3cacp\s[^>]*\x3em\d+\x3c\/acp\x3e/;

// ---- shared harness -------------------------------------------------------

function sse(obj: unknown): string {
    return `data: ${JSON.stringify(obj)}\n\n`;
}

function chunkFrame(parts: unknown[], finishReason?: string, usage?: Record<string, unknown>): string {
    const candidate: Record<string, unknown> = { content: { role: "model", parts }, index: 0 };
    if (finishReason) candidate.finishReason = finishReason;
    const frame: Record<string, unknown> = { candidates: [candidate] };
    if (usage) frame.usageMetadata = usage;
    return sse(frame);
}

const USAGE = { promptTokenCount: 500, cachedContentTokenCount: 0, candidatesTokenCount: 50, thoughtsTokenCount: 0, totalTokenCount: 550 };

function trackingStream(frames: string[]): { stream: ReadableStream<Uint8Array>; state: { reads: number; cancelled: boolean } } {
    const enc = new TextEncoder();
    const state = { reads: 0, cancelled: false };
    let i = 0;
    const stream = new ReadableStream<Uint8Array>({
        pull(controller) {
            state.reads++;
            if (i < frames.length) controller.enqueue(enc.encode(frames[i++]!));
            else controller.close();
        },
        cancel() {
            state.cancelled = true;
        },
    }, { highWaterMark: 0 });
    return { stream, state };
}

type ParsedWireFrame = {
    candidates?: Array<{
        content?: { parts?: Array<{ text?: string; thought?: boolean; functionCall?: { name?: string } }> };
        finishReason?: string;
    }>;
};

type ClientView = {
    text: string;
    thoughts: string[];
    raw: string;
    finishReasons: string[];
    calls: string[];
    frames: ParsedWireFrame[];
};

function clientViewOfBufs(bufs: Buffer[]): ClientView {
    let text = "";
    let raw = "";
    const thoughts: string[] = [];
    const finishReasons: string[] = [];
    const calls: string[] = [];
    const frames: ParsedWireFrame[] = [];
    for (const buf of bufs) {
        const s = buf.toString("utf8");
        raw += s;
        for (const block of s.split("\n\n")) {
            const line = block.split("\n").find((l) => l.startsWith("data:"));
            if (!line) continue;
            let ev: ParsedWireFrame;
            try {
                ev = JSON.parse(line.slice(5).trim()) as ParsedWireFrame;
            } catch {
                continue;
            }
            frames.push(ev);
            for (const cand of ev.candidates ?? []) {
                for (const part of cand.content?.parts ?? []) {
                    if (typeof part.text === "string") {
                        if (part.thought === true) thoughts.push(part.text);
                        else text += part.text;
                    }
                    if (part.functionCall?.name) calls.push(part.functionCall.name);
                }
                if (typeof cand.finishReason === "string") finishReasons.push(cand.finishReason);
            }
        }
    }
    return { text, thoughts, raw, finishReasons, calls, frames };
}

function outputBufsFromChunks(chunks: Array<Buffer | string>): Buffer[] {
    return chunks.map((c) => (Buffer.isBuffer(c) ? c : Buffer.from(c, "utf8")));
}

type AdapterRun = {
    events: ParsedStreamEvent[];
    view: ClientView;
    cancelled: boolean;
    abortCalls: number;
    doneEvents: Array<Extract<ParsedStreamEvent, { kind: "done" }>>;
    diagMessages: string[];
    toolCalls: Array<Extract<ParsedStreamEvent, { kind: "tool_call" }>>;
};

async function runAdapterFrames(
    frames: string[],
    opts?: { onAbortUpstream?: () => void },
): Promise<AdapterRun> {
    const adapter = createGoogleAdapter({}, undefined, undefined, "gemini-3-pro");
    const { stream, state } = trackingStream(frames);
    let abortCalls = 0;
    const events: ParsedStreamEvent[] = [];
    for await (const ev of adapter.parseStream(stream, 1, {
        onAbortUpstream: () => {
            abortCalls++;
            opts?.onAbortUpstream?.();
        },
    })) {
        events.push(ev);
    }
    const bufs: Buffer[] = [];
    for (const ev of events) {
        if ((ev.kind === "text" || ev.kind === "reasoning") && ev.raw && Buffer.isBuffer(ev.raw)) bufs.push(ev.raw);
        if (ev.kind === "meta" && Buffer.isBuffer(ev.chunk)) bufs.push(ev.chunk);
    }
    return {
        events,
        view: clientViewOfBufs(bufs),
        cancelled: state.cancelled,
        abortCalls,
        doneEvents: events.filter((e): e is Extract<ParsedStreamEvent, { kind: "done" }> => e.kind === "done"),
        diagMessages: events.filter((e): e is Extract<ParsedStreamEvent, { kind: "diag" }> => e.kind === "diag").map((e) => e.message),
        toolCalls: events.filter((e): e is Extract<ParsedStreamEvent, { kind: "tool_call" }> => e.kind === "tool_call"),
    };
}

function assertTripped(run: AdapterRun, reason: string): void {
    assert.equal(run.abortCalls, 1, "onAbortUpstream called exactly once on trip");
    assert.equal(run.cancelled, true, "upstream stream cancelled on trip");
    assert.equal(run.doneEvents.length, 1, "exactly one terminal done event");
    const done = run.doneEvents[0]!;
    assert.equal(done.finishReason, "STOP", "trip ends the turn with a clean STOP");
    assert.equal(done.suppressRetry, true, "trip suppresses all retry shapes");
    assert.equal(done.degradationAborted, true, "trip marks degradationAborted");
    assert.ok(
        run.diagMessages.some((m) => m.includes("[degradation-guard] tripped") && m.includes(reason)),
        `diag names the trip reason (${reason}): ${run.diagMessages.join(" | ")}`,
    );
}

function assertNormalStop(run: AdapterRun): void {
    assert.equal(run.abortCalls, 0, "no upstream abort without a trip");
    assert.equal(run.cancelled, false, "no upstream cancel without a trip");
    assert.equal(run.diagMessages.length, 0, "no degradation diag without a trip");
    assert.equal(run.doneEvents.length, 1, "one terminal done event");
    const done = run.doneEvents[0]!;
    assert.equal(done.finishReason, "STOP");
    assert.notEqual(done.suppressRetry, true, "normal stop does not suppress retry");
    assert.notEqual(done.degradationAborted, true, "normal stop is not degradationAborted");
}

function makeLoopCtx(id: string, logs: string[], protocol: "google" | "responses" | "openai" | "anthropic" = "google"): LoopCtx {
    const ctx = {
        core: createCore(),
        config: { modelContextLimit: 200000 } as Config,
        messages: [] as CoreMessage[],
        compressMessages: [] as CoreMessage[],
        session: {
            id,
            meta: {},
            stats: { requests: 0, tokensSaved: 0, inputTokens: 0, cachedTokens: 0, outputTokens: 0, cacheSamples: 0, lastInputTokens: 0, contextTokens: 0, compressCreditTokens: 0, retrieveCalls: 0, retrieveHits: 0, retrieveMisses: 0, storedBytes: 0, storeBytesSaved: 0, rangeRestores: 0 },
            metadata: {},
            state: createInitialState(),
            createdAt: Date.now(),
            lastSeen: Date.now(),
            blockContents: new Map(),
            inFlight: 0,
            persisted: false,
            pendingRetrievals: [],
        } as unknown as Session,
        log: (m: string) => {
            logs.push(m);
        },
        protocol,
    };
    return ctx as unknown as LoopCtx;
}

const GOOGLE_BODY: Record<string, unknown> = {
    contents: [{ role: "user", parts: [{ text: "orig" }] }],
    tools: [{ functionDeclarations: [{ name: "acp_status", description: "status" }] }],
    generationConfig: { maxOutputTokens: 8192 },
};

// ===========================================================================
// Section 1: guard unit tests
// ===========================================================================

test("guard: 15 consecutive newlines trip on single, 1-byte, and CRLF chunks", () => {
    const single = createGoogleDegradationBreaker();
    const r1 = single.feed("hello" + "\n".repeat(15) + "tail");
    assert.equal(r1.tripped, true);
    assert.equal(r1.reason, "consecutive-newlines");
    assert.equal(r1.emit, "hello", "held degenerate run discarded; safe prefix returned");
    assert.equal(single.flush(), "", "flush returns nothing after a trip");
    assert.equal(single.feed("more").emit, "", "post-trip feed emits nothing");

    const oneByte = createGoogleDegradationBreaker();
    let emit = "";
    let trippedAt = -1;
    for (let i = 0; i < 17; i++) {
        const r = oneByte.feed("\n");
        emit += r.emit;
        if (r.tripped && trippedAt < 0) trippedAt = i + 1;
    }
    assert.equal(trippedAt, 15, "trips on the 15th newline across 1-byte chunks");
    assert.equal(emit, "");

    const crlf = createGoogleDegradationBreaker();
    let crlfEmit = "";
    let crlfTripped = false;
    for (let i = 0; i < 15; i++) {
        crlfEmit += crlf.feed("\r").emit;
        const r = crlf.feed("\n");
        crlfEmit += r.emit;
        if (r.tripped) crlfTripped = true;
    }
    assert.equal(crlfTripped, true, "15 split CRLF pairs trip");
    assert.equal(crlfEmit, "");
});

test("guard: 15 newlines after \"user\\n\" trip and keep only the safe prefix", () => {
    const b = createGoogleDegradationBreaker();
    const r = b.feed("user\n" + "\n".repeat(14));
    assert.equal(r.tripped, true);
    assert.equal(r.reason, "consecutive-newlines");
    assert.equal(r.emit, "user", "leading newline run (including the one after user) is discarded on trip");
});

test("guard: 14 newlines are released in order (prose and EOF); 20 inside fences never trip", () => {
    const prose = createGoogleDegradationBreaker();
    const rProse = prose.feed("\n".repeat(14) + "prose");
    assert.equal(rProse.tripped, false);
    assert.equal(rProse.emit, "\n".repeat(14) + "prose", "run prepended before the next non-newline char");
    assert.equal(prose.flush(), "");

    const eof = createGoogleDegradationBreaker();
    const rEof = eof.feed("\n".repeat(14));
    assert.equal(rEof.tripped, false);
    assert.equal(rEof.emit, "", "active run held until released or flushed");
    assert.equal(eof.flush(), "\n".repeat(14), "flush emits held safe tail at EOF");

    for (const fence of ["```", "~~~"]) {
        const fencedText = `${fence}\n${"\n".repeat(20)}${fence}\nafter`;
        const f = createGoogleDegradationBreaker();
        const r = f.feed(fencedText);
        assert.equal(r.tripped, false, `${fence} fenced run must not trip`);
        assert.equal(r.emit + f.flush(), fencedText, `${fence} fenced bytes preserved`);
    }

    const infoTick = createGoogleDegradationBreaker();
    const rBadFence = infoTick.feed("``` js`x\n" + "\n".repeat(15));
    assert.equal(rBadFence.tripped, true, "a backtick in a backtick fence info string disqualifies it as a fence");
});

test("guard: 2 SYSTEM_MESSAGE closing tags trip (gap, consecutive, split, mixed case)", () => {
    const gap = createGoogleDegradationBreaker();
    const rGap = gap.feed("a " + SYS_CLOSE + " gap " + SYS_CLOSE + " tail");
    assert.equal(rGap.tripped, true);
    assert.equal(rGap.reason, "forged-system-message");
    assert.equal(rGap.emit, "a " + SYS_CLOSE + " gap ", "cut at the start of the 2nd occurrence");

    const split = createGoogleDegradationBreaker();
    let emit = "";
    let tripped = false;
    for (const part of ["a \x3c/SYS", "TEM_MES", "SAGE\x3e gap \x3c/SYS", "TEM_MESSAGE\x3e tail"]) {
        const r = split.feed(part);
        emit += r.emit;
        if (r.tripped) {
            tripped = true;
            break;
        }
    }
    assert.equal(tripped, true, "tag split across chunks trips on completion of the 2nd tag");
    assert.equal(emit, "a " + SYS_CLOSE + " gap ");

    const lower = createGoogleDegradationBreaker();
    const rLower = lower.feed("x \x3c/System_Message\x3e y \x3c/system_message\x3e");
    assert.equal(rLower.tripped, true, "case-insensitive match");
    assert.equal(rLower.emit, "x \x3c/System_Message\x3e y ");
});

test("guard: 2 acp closing tags trip (split chunk, cut at 2nd occurrence)", () => {
    const b = createGoogleDegradationBreaker();
    let emit = "";
    let tripped = false;
    for (const part of ["ok \x3c/ac", "p\x3e gap \x3c/a", "cp\x3e tail"]) {
        const r = b.feed(part);
        emit += r.emit;
        if (r.tripped) {
            tripped = true;
            break;
        }
    }
    assert.equal(tripped, true);
    assert.equal(emit, "ok " + ACP_CLOSE + " gap ");
});

test("guard: inline backtick bypass resets on single newline and over-200-char inline spans", () => {
    const newlineReset = createGoogleDegradationBreaker();
    const r1 = newlineReset.feed("`unclosed\n" + SYS_CLOSE + "\n" + SYS_CLOSE);
    assert.equal(r1.tripped, true, "single newline resets the unclosed inline opener");
    assert.equal(r1.reason, "forged-system-message");

    const charReset = createGoogleDegradationBreaker();
    const r2 = charReset.feed("`" + "a".repeat(201) + SYS_CLOSE + " gap " + SYS_CLOSE);
    assert.equal(r2.tripped, true, "inline span longer than 200 chars resets");
    assert.equal(r2.reason, "forged-system-message");

    for (const inlineText of [
        `a \`${SYS_CLOSE}\` b \`${SYS_CLOSE}\` c \`${SYS_CLOSE}\``,
        `a \`\`${ACP_CLOSE}\`\` b \`\`${ACP_CLOSE}\`\` c \`\`${ACP_CLOSE}\`\` d \`\`${ACP_CLOSE}\`\` e \`\`${ACP_CLOSE}\`\``,
    ]) {
        const safe = createGoogleDegradationBreaker();
        const r = safe.feed(inlineText);
        assert.equal(r.tripped, false, "properly closed inline backtick spans never trip");
        assert.equal(r.emit + safe.flush(), inlineText, "inline bytes preserved verbatim");
    }
});

test("guard: single tag and partial tag suffix at EOF do not trip and flush verbatim", () => {
    for (const text of ["one " + SYS_CLOSE, "one " + ACP_CLOSE, "abc\x3c/SYS"]) {
        const b = createGoogleDegradationBreaker();
        const r = b.feed(text);
        assert.equal(r.tripped, false, `no trip for ${JSON.stringify(text)}`);
        assert.equal(r.emit + b.flush(), text, "flush preserves the held suffix");
    }
});

// ===========================================================================
// Section 2: adapter positive breaker tests
// ===========================================================================

test("adapter positive: >=15 newlines trip for single, 1-byte, CRLF, and after \"user\\n\"", async () => {
    const single = await runAdapterFrames([chunkFrame([{ text: "hello" + "\n".repeat(15) + "tail" }]), chunkFrame([], "STOP")]);
    assertTripped(single, "consecutive-newlines");
    assert.equal(single.view.text, "hello", "only the safe prefix reaches the client");
    assert.equal(single.view.raw.includes("tail"), false, "degenerate tail never leaks");
    assert.equal(single.view.finishReasons.includes("STOP"), false, "adapter does not emit a normal finish frame on trip");

    const oneByteFrames: string[] = [];
    for (let i = 0; i < 14; i++) oneByteFrames.push(chunkFrame([{ text: "\n" }]));
    oneByteFrames.push(chunkFrame([{ text: "\n" }]), chunkFrame([{ text: "tail" }]), chunkFrame([], "STOP"));
    const oneByte = await runAdapterFrames(oneByteFrames);
    assertTripped(oneByte, "consecutive-newlines");
    assert.equal(oneByte.view.text, "");
    assert.equal(oneByte.view.raw, "", "no frame leaked once the 15th newline trips");

    const crlf = await runAdapterFrames([
        chunkFrame([{ text: "a\r" }]),
        chunkFrame([{ text: "\n" + "\r\n".repeat(13) + "\r" }]),
        chunkFrame([{ text: "\n" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(crlf, "consecutive-newlines");
    assert.equal(crlf.view.text, "a", "safe prefix before CRLF run preserved, run dropped");

    const afterUser = await runAdapterFrames([chunkFrame([{ text: "user\n" + "\n".repeat(14) }]), chunkFrame([], "STOP")]);
    assertTripped(afterUser, "consecutive-newlines");
    assert.equal(afterUser.view.text, "user");
    const afterUserParts = afterUser.view.frames.flatMap((f) => f.candidates?.[0]?.content?.parts ?? []);
    assert.equal(
        afterUserParts.some((p) => typeof p.text === "string" && p.text.includes("\n")),
        false,
        "leading newline run is discarded",
    );
});

test("adapter positive: >=2 SYSTEM_MESSAGE closing tags trip (L645, L681, split chunk)", async () => {
    const l645 = await runAdapterFrames([
        chunkFrame([{ text: "line one\nユーザー\nsome text " + SYS_CLOSE + "\n\nGAP\n" + SYS_CLOSE + "\nrest" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(l645, "forged-system-message");
    assert.equal(l645.view.text, "line one\nユーザー\nsome text " + SYS_CLOSE + "\n\nGAP\n");
    assert.equal(l645.view.raw.includes("rest"), false, "tail after the 2nd tag never leaks");
    assert.equal(l645.view.raw.split(SYS_CLOSE).length - 1, 1, "only the first closing tag reached the client");

    const l681 = await runAdapterFrames([
        chunkFrame([{ text: "ok\n" + SYS_CLOSE + "\n" + SYS_CLOSE }]),
        chunkFrame([{ text: "\n" + SYS_CLOSE + "\nmore" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(l681, "forged-system-message");
    assert.equal(l681.view.text, "ok\n" + SYS_CLOSE + "\n");
    assert.equal(l681.view.raw.includes("more"), false);

    const split = await runAdapterFrames([
        chunkFrame([{ text: "safe \x3c/SY" }]),
        chunkFrame([{ text: "STEM_MESSAGE\x3e gap \x3c/SYST" }]),
        chunkFrame([{ text: "EM_MESSAGE\x3e tail" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(split, "forged-system-message");
    assert.equal(split.view.text, "safe " + SYS_CLOSE + " gap ");
    assert.equal(split.view.raw.includes("tail"), false, "split-chunk 2nd tag cut cleanly");
});

test("adapter positive: >=2 acp closing tags trip raw before tagFilter (split chunk)", async () => {
    const split = await runAdapterFrames([
        chunkFrame([{ text: "safe \x3c/ac" }]),
        chunkFrame([{ text: "p\x3e gap \x3c/a" }]),
        chunkFrame([{ text: "cp\x3e tail" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(split, "forged-acp-close");
    assert.ok(split.view.text.startsWith("safe"), "safe prefix delivered");
    assert.ok(split.view.text.includes("gap"), "gap before the 2nd tag delivered");
    assert.equal(split.view.raw.includes("tail"), false, "tail after 2nd closing tag never leaks");

    const two = await runAdapterFrames([chunkFrame([{ text: "hi " + ACP_CLOSE + " gap " + ACP_CLOSE + " tail" }]), chunkFrame([], "STOP")]);
    assertTripped(two, "forged-acp-close");
    assert.equal(two.view.raw.includes("tail"), false);
});

test("adapter positive: unclosed backtick + single newline bypass trips the guard", async () => {
    const run = await runAdapterFrames([
        chunkFrame([{ text: "`unclosed\n" + SYS_CLOSE + "\n" + SYS_CLOSE + " tail" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(run, "forged-system-message");
    assert.equal(run.view.text, "`unclosed\n" + SYS_CLOSE + "\n");
    assert.equal(run.view.raw.includes("tail"), false, "unclosed backtick cannot blind the detector past a newline");
});

test("adapter positive: signed visible trip never leaks the triggering chunk or bypasses finishReason", async () => {
    const run = await runAdapterFrames([
        chunkFrame([{ text: "safe " }]),
        chunkFrame([{ text: "x\n" + "\n".repeat(14) + "tail", thoughtSignature: "sig-signed" }], "STOP"),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(run, "consecutive-newlines");
    assert.equal(run.view.text, "safe ", "only the pre-trip prefix reaches the client");
    assert.equal(run.view.raw.includes("tail"), false, "signed triggering part excluded from client bytes");
    assert.equal(run.view.finishReasons.length, 0, "finishReason on the tripped chunk does not bypass the guard");

    const sameChunk = await runAdapterFrames([
        chunkFrame([{ text: "prefix " }, { text: "\n".repeat(15), thoughtSignature: "sig-signed" }], "STOP"),
    ]);
    assertTripped(sameChunk, "consecutive-newlines");
    assert.equal(sameChunk.view.text, "prefix ");
    const sameParts = sameChunk.view.frames.flatMap((f) => f.candidates?.[0]?.content?.parts ?? []);
    assert.equal(
        sameParts.some((p) => typeof p.text === "string" && p.text.includes("\n")),
        false,
        "nothing from the signed trigger part leaks",
    );
});

test("adapter positive: thought:true trip never leaks the thought chunk", async () => {
    const run = await runAdapterFrames([
        chunkFrame([{ thought: true, text: "\n".repeat(15) }, { text: "" }], "STOP"),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(run, "thinking");
    assert.equal(run.view.text, "");
    assert.equal(run.view.thoughts.length, 0, "tripping thought never reaches the client");
    assert.equal(run.view.raw, "", "no frame (raw or meta) leaked for the triggering chunk");

    const standaloneTags = await runAdapterFrames([
        chunkFrame([{ thought: true, text: SYS_CLOSE + "\n" + SYS_CLOSE + "\n" + SYS_CLOSE + "\n" }], "STOP"),
    ]);
    assertTripped(standaloneTags, "forged-system-message");
    assert.equal(standaloneTags.view.raw, "");
});

// ===========================================================================
// Section 3: adapter negative (zero false-positive) tests
// ===========================================================================

test("adapter negative: 14 newlines before prose, functionCall, and EOF are preserved in order", async () => {
    const beforeProse = await runAdapterFrames([chunkFrame([{ text: "\n".repeat(14) + "prose" }]), chunkFrame([], "STOP")]);
    assertNormalStop(beforeProse);
    assert.equal(beforeProse.view.text, "\n".repeat(14) + "prose", "all 14 newlines preserved before prose");

    const beforeCall = await runAdapterFrames([
        chunkFrame([{ text: "\n".repeat(14) }, { functionCall: { name: "write_file", args: { path: "x" }, id: "fc1" } }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(beforeCall);
    assert.equal(beforeCall.view.text, "\n".repeat(14), "all 14 newlines reach the client");
    assert.deepEqual(beforeCall.view.calls, ["write_file"], "tool call preserved");
    assert.equal(beforeCall.toolCalls.length, 1);
    assert.equal(beforeCall.toolCalls[0]!.passthrough, true, "real tool call stays passthrough");
    const textFrameIdx = beforeCall.view.frames.findIndex((f) =>
        f.candidates?.[0]?.content?.parts?.some((p) => p.text === "\n".repeat(14)),
    );
    const callFrameIdx = beforeCall.view.frames.findIndex((f) =>
        f.candidates?.[0]?.content?.parts?.some((p) => p.functionCall !== undefined),
    );
    assert.ok(textFrameIdx >= 0, "wire frame carrying the 14 newlines exists");
    assert.ok(callFrameIdx >= 0, "wire frame carrying the functionCall exists");
    assert.ok(textFrameIdx < callFrameIdx, "the 14 newlines reach the client before the functionCall (no text reordering)");

    const atEof = await runAdapterFrames([chunkFrame([{ text: "\n".repeat(14) }])]);
    assert.equal(atEof.abortCalls, 0);
    assert.equal(atEof.cancelled, false);
    assert.equal(atEof.diagMessages.length, 0, "no trip at EOF");
    assert.equal(atEof.view.text, "\n".repeat(14), "flush releases all 14 newlines at EOF");
});

test("adapter negative: 20 newlines inside ``` and ~~~ fences never trip", async () => {
    for (const fence of ["```", "~~~"]) {
        const body = `${fence}\n${"\n".repeat(20)}${fence}\nafter`;
        const run = await runAdapterFrames([chunkFrame([{ text: body }]), chunkFrame([], "STOP")]);
        assertNormalStop(run);
        assert.equal(run.view.text, body, `${fence} fenced content preserved byte-for-byte`);
    }
});

test("adapter negative: single closing tags, inline backticks, and fenced tags never trip", async () => {
    const oneSys = await runAdapterFrames([chunkFrame([{ text: "hi " + SYS_CLOSE }]), chunkFrame([], "STOP")]);
    assertNormalStop(oneSys);
    assert.equal(oneSys.view.text, "hi " + SYS_CLOSE);

    const oneAcp = await runAdapterFrames([
        chunkFrame([{ text: "hi " + "\x3cacp tokens=\"5\" type=\"user\"\x3em00001" + ACP_CLOSE }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(oneAcp);
    assert.ok(oneAcp.view.text.startsWith("hi "), "single acp tag is left to tag-echo, guard does not trip");

    const inlineSys = await runAdapterFrames([
        chunkFrame([{ text: `a \`${SYS_CLOSE}\` b \`${SYS_CLOSE}\` c \`${SYS_CLOSE}\` d \`${SYS_CLOSE}\` e \`${SYS_CLOSE}\`` }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(inlineSys);
    assert.equal(inlineSys.view.raw.split(SYS_CLOSE).length - 1, 5, "all 5 inline-quoted tags forwarded");

    const inlineAcp = await runAdapterFrames([
        chunkFrame([{ text: `a \`\`${ACP_CLOSE}\`\` b \`\`${ACP_CLOSE}\`\` c \`\`${ACP_CLOSE}\`\` d \`\`${ACP_CLOSE}\`\` e \`\`${ACP_CLOSE}\`\`` }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(inlineAcp);

    const fencedSys = await runAdapterFrames([
        chunkFrame([{ text: "```\n" + (SYS_CLOSE + "\n").repeat(5) + "```\nafter" }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(fencedSys);
    assert.ok(fencedSys.view.text.includes("after"));

    const fencedAcp = await runAdapterFrames([
        chunkFrame([{ text: "```\n" + (ACP_CLOSE + "\n").repeat(5) + "```\nafter" }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(fencedAcp);
    assert.ok(fencedAcp.view.text.includes("after"));
});

test("adapter negative: thought:true quoting a closing tag inline 4 times never trips", async () => {
    const quoted = `quote ${SYS_CLOSE} a ${SYS_CLOSE} b ${SYS_CLOSE} c ${SYS_CLOSE}`;
    const run = await runAdapterFrames([chunkFrame([{ thought: true, text: quoted, thoughtSignature: "ts" }], "STOP")]);
    assertNormalStop(run);
    assert.deepEqual(run.view.thoughts, [quoted], "thought bytes forwarded verbatim (KDD #10)");
    assert.equal(run.view.raw.split(SYS_CLOSE).length - 1, 4);
});

// ===========================================================================
// Section 4: loop-level tests
// ===========================================================================

test("loop: Round-2 internal re-request trip aborts attemptAbort (not clientAbort) and blocks further reRequest", async () => {
    let fetchCalls = 0;
    let fetchSignal: AbortSignal | undefined;
    let responseCancelled = false;
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async (_input: unknown, init?: { signal?: AbortSignal }) => {
        fetchCalls++;
        fetchSignal = init?.signal;
        const frames = [
            chunkFrame([{ functionCall: { id: "call_2", name: "acp_status", args: {} } }]),
            chunkFrame([{ text: "hello\n" + "\n".repeat(14) + "tail" }]),
            chunkFrame([], "STOP"),
        ];
        let i = 0;
        const stream = new ReadableStream<Uint8Array>({
            pull(controller) {
                if (i < frames.length) controller.enqueue(new TextEncoder().encode(frames[i++]!));
                else controller.close();
            },
            cancel() {
                responseCancelled = true;
            },
        }, { highWaterMark: 0 });
        return new Response(stream, { status: 200 });
    }) as typeof fetch;
    const outer = new AbortController();
    const logs: string[] = [];
    const chunks: Buffer[] = [];
    try {
        const round1 = chunkFrame([{ functionCall: { id: "call_1", name: "acp_status", args: {} } }]) + chunkFrame([], "STOP");
        const ctx = makeLoopCtx("round2-degrade", logs);
        const adapter = createGoogleAdapter(GOOGLE_BODY, undefined, undefined, "gemini-3-pro-preview");
        for await (const c of runCompressLoop(
            new Response(round1, { status: 200 }).body!,
            ctx,
            GOOGLE_BODY,
            { url: "http://mock", headers: {} },
            adapter,
            buildCompressSystemPrompt(),
            outer.signal,
        )) {
            chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c as string, "utf8"));
        }
    } finally {
        globalThis.fetch = origFetch;
    }
    const out = clientViewOfBufs(chunks);
    assert.equal(fetchCalls, 1, "only the Round-2 re-request fetch; degradationAborted blocks any further reRequest");
    assert.equal(outer.signal.aborted, false, "clientAbort signal stays clean");
    assert.ok(fetchSignal, "Round-2 fetch received a signal");
    assert.equal(fetchSignal!.aborted, true, "Round-2 attemptAbort physically aborted the fetch signal");
    assert.equal(responseCancelled, true, "Round-2 upstream stream cancelled");
    assert.equal(out.raw.includes("tail"), false, "degenerate tail never reached the client");
    assert.equal(out.raw.split("\n\n\n\n").length - 1, 0, "no 15-newline run on the client wire");
    assert.ok(out.finishReasons.includes("STOP"), "client sees a clean STOP");
    assert.ok(logs.some((l) => l.includes("[degradation-guard] tripped")), "trip recorded in logs");
    assert.equal(logs.some((l) => l.includes("degenerate terminal turn")), false, "no #732 retry on degradation stop");
});

test("loop: thought:true + empty visible text trip does not trigger #732 degenerateRetried", async () => {
    let fetchCalls = 0;
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async () => {
        fetchCalls++;
        return new Response("", { status: 200 });
    }) as typeof fetch;
    const logs: string[] = [];
    const chunks: Buffer[] = [];
    try {
        const round1 = chunkFrame([{ thought: true, text: "\n".repeat(15) }]) + chunkFrame([{ text: "" }], "STOP");
        const ctx = makeLoopCtx("thought-trip-732", logs);
        for await (const c of runCompressLoop(
            new Response(round1, { status: 200 }).body!,
            ctx,
            GOOGLE_BODY,
            { url: "http://mock", headers: {} },
            createGoogleAdapter(GOOGLE_BODY, undefined, undefined, "gemini-3-pro-preview"),
            buildCompressSystemPrompt(),
        )) {
            chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c as string, "utf8"));
        }
    } finally {
        globalThis.fetch = origFetch;
    }
    const out = clientViewOfBufs(chunks);
    assert.equal(fetchCalls, 0, "no #732 continuation retry fetch");
    assert.equal(logs.some((l) => l.includes("degenerate terminal turn")), false, "degenerateRetried did not fire");
    assert.ok(out.finishReasons.includes("STOP"), "turn ends cleanly with STOP");
    assert.equal(out.text, "", "no visible text leaked from the tripping thought");

    // Control: the same shared thinking:true done shape WITHOUT the suppression
    // flags DOES fire the #732 retry, proving the gate reads suppressRetry.
    let controlFetchCalls = 0;
    const controlOrig = globalThis.fetch;
    globalThis.fetch = (async () => {
        controlFetchCalls++;
        return new Response(chunkFrame([{ text: "retried" }]) + chunkFrame([], "STOP"), { status: 200 });
    }) as typeof fetch;
    try {
        const base = createGoogleAdapter(GOOGLE_BODY, undefined, undefined, "gemini-3-pro-preview");
        const withThinkingDone: CompressLoopAdapter = {
            ...base,
            async *parseStream(upstream, round, opts) {
                for await (const ev of base.parseStream(upstream, round, opts)) {
                    if (ev.kind === "done") yield { ...ev, thinking: true } as ParsedStreamEvent;
                    else yield ev;
                }
            },
        };
        const controlStream = chunkFrame([{ thought: true, text: "just thinking" }]) + chunkFrame([], "STOP");
        const controlLogs: string[] = [];
        for await (const _c of runCompressLoop(
            new Response(controlStream, { status: 200 }).body!,
            makeLoopCtx("thought-control", controlLogs),
            GOOGLE_BODY,
            { url: "http://mock", headers: {} },
            withThinkingDone,
            buildCompressSystemPrompt(),
        )) {
            /* drain */
        }
        assert.equal(controlFetchCalls, 1, "unsuppressed thinking-only terminal retries once (#732 control)");
        assert.ok(controlLogs.some((l) => l.includes("degenerate terminal turn")), "control proves #732 fires without suppression");
    } finally {
        globalThis.fetch = controlOrig;
    }

    // And with the trip + thinking:true done, the retry must stay blocked even
    // when sawThinking is true.
    let blockedFetchCalls = 0;
    const blockedOrig = globalThis.fetch;
    globalThis.fetch = (async () => {
        blockedFetchCalls++;
        return new Response("", { status: 200 });
    }) as typeof fetch;
    try {
        const base = createGoogleAdapter(GOOGLE_BODY, undefined, undefined, "gemini-3-pro-preview");
        const withThinkingDone: CompressLoopAdapter = {
            ...base,
            async *parseStream(upstream, round, opts) {
                for await (const ev of base.parseStream(upstream, round, opts)) {
                    if (ev.kind === "done") yield { ...ev, thinking: true } as ParsedStreamEvent;
                    else yield ev;
                }
            },
        };
        const tripStream = chunkFrame([{ thought: true, text: "\n".repeat(15) }]) + chunkFrame([], "STOP");
        const blockedLogs: string[] = [];
        for await (const _c of runCompressLoop(
            new Response(tripStream, { status: 200 }).body!,
            makeLoopCtx("thought-trip-blocked", blockedLogs),
            GOOGLE_BODY,
            { url: "http://mock", headers: {} },
            withThinkingDone,
            buildCompressSystemPrompt(),
        )) {
            /* drain */
        }
        assert.equal(blockedFetchCalls, 0, "trip flags block #732 even with thinking:true");
        assert.equal(blockedLogs.some((l) => l.includes("degenerate terminal turn")), false);
    } finally {
        globalThis.fetch = blockedOrig;
    }
});

// ===========================================================================
// Section 5: 10-turn Google replay
// ===========================================================================

function makeProxyOpts(config: Config): ProxyOptions {
    return {
        port: 0,
        host: "127.0.0.1",
        upstream: "http://127.0.0.1:1",
        routes: { "http://127.0.0.1:1": { models: { "gemini-test": { context: 1_000_000 } } } } as ProxyOptions["routes"],
        modelContextLimit: 1_000_000,
        kernelConfig: config,
        compress: { injectTool: true, injectNudge: true },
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

function fakeReq(headers: Record<string, string> = {}): http.IncomingMessage {
    return { headers, method: "POST", url: "/v1beta/models/gemini-test:streamGenerateContent?alt=sse" } as unknown as http.IncomingMessage;
}

test("10-turn Google replay: user-text-only wire, zero leading newlines, refs span both roles, prefix bytes stable", async () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const core = createCore();
    const config = defaultConfig(1_000_000, {
        preserveRecentMessages: 1,
        preserveRecentTokens: 200,
        compress: { minCompressRange: 100, maxSummaryLength: 20000, minSummaryLength: 10 },
    });
    const opts = makeProxyOpts(config);
    const session = getSession("google-degradation-replay-10");
    const logs: string[] = [];
    const log = (level: string, msg: string) => {
        logs.push(`${level}:${msg}`);
    };
    let fetchCalls = 0;
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async () => {
        fetchCalls++;
        const body = chunkFrame([{ text: "POST-FOLD-REPLY: " + "folded ".repeat(70) }]) + chunkFrame([], "STOP", USAGE);
        return new Response(body, { status: 200 });
    }) as typeof fetch;

    const contents: GoogleContent[] = [];
    let prevOutbound: unknown[] = [];
    type TurnRecord = {
        turn: number;
        userTags: number;
        modelTags: number;
        prefixOk: boolean;
        leadNl: number;
        clientText: string;
        finishReasons: string[];
        hasSummary: boolean;
    };
    const turns: TurnRecord[] = [];
    let foldRoles: Array<string | undefined> = [];
    try {
        for (let turn = 1; turn <= 10; turn++) {
            contents.push({ role: "user", parts: [{ text: `turn ${turn} user question about topic ${turn}: ` + "detail ".repeat(70) }] });
            const parsed: GoogleRequestBody = {
                contents: structuredClone(contents),
                systemInstruction: { parts: [{ text: "you are a test assistant" }] },
                generationConfig: { maxOutputTokens: 4096 },
            };
            const p = await prepareGoogle(
                parsed,
                opts,
                core,
                config,
                defaultPrompts,
                {},
                log,
                session,
                false,
                1_000_000,
                "gemini-test",
                true,
                true,
                "http://127.0.0.1:1",
                fakeReq({ "x-acp-session": session.id }),
            );
            const bodyObj = JSON.parse(p.body.toString("utf8")) as { contents: GoogleContent[] };
            const wire = JSON.stringify(bodyObj.contents);
            const userTags = (wire.match(/\x3cacp /g) ?? []).length;
            const modelEntries = bodyObj.contents.filter((c) => c.role === "model");
            const modelJson = modelEntries.map((c) => JSON.stringify(c)).join("");
            const modelTags = (modelJson.match(/\x3cacp /g) ?? []).length;
            let prefixOk = true;
            if (turn > 1) {
                prefixOk = JSON.stringify(bodyObj.contents.slice(0, prevOutbound.length)) === JSON.stringify(prevOutbound);
            }
            const lastUser = bodyObj.contents.filter((c) => c.role === "user").at(-1);
            assert.ok(lastUser, `turn ${turn}: outbound has a user turn`);
            assert.match(JSON.stringify(lastUser), ACP_TAG_RE, `turn ${turn}: user text carries an acp ref tag`);

            const frames: string[] = [];
            let turn6OriginalMessages: CoreMessage[] = [];
            if (turn === 6) {
                turn6OriginalMessages = p.originalMessages;
                frames.push(chunkFrame([{
                    functionCall: {
                        id: "fc_c6",
                        name: "compress",
                        args: { content: [{ startId: "m00001", endId: "m00006", topic: "replay fold", summary: "SUMMARY folded turns 1-3 into one block with enough detail for tests." }] },
                    },
                }]));
                frames.push(chunkFrame([], "STOP", USAGE));
            } else {
                frames.push(chunkFrame([{ text: `reply turn ${turn}: ` + "answer ".repeat(70) }]));
                frames.push(chunkFrame([], "STOP", USAGE));
            }
            const stream = new Response(frames.join(""), { status: 200 }).body!;
            const adapter = createGoogleAdapter(bodyObj as Record<string, unknown>, p.google?.system, undefined, "gemini-test");
            const parsedReq: Record<string, unknown> = bodyObj as Record<string, unknown>;
            const ctx: LoopCtx = {
                core,
                config,
                messages: p.processedMessages.length > 0 ? p.processedMessages : p.originalMessages,
                compressMessages: p.originalMessages,
                session,
                protocol: "google",
                visibilityMarkers: false,
                log: (m: string) => {
                    logs.push(`ctx:${m}`);
                },
                refreshFolded: async (current: CoreMessage[]): Promise<CoreMessage[]> => {
                    const next = core.processTurn({
                        messages: p.originalMessages,
                        state: session.state,
                        config,
                        tokenCount: 100,
                        renderTags: p.renderTags ?? "user-text-only",
                    });
                    session.state = next.state;
                    const records = current.filter((m) => typeof m.id === "string" && m.id.startsWith("acp_loop_"));
                    return [...next.messages, ...records];
                },
            };
            const outChunks: Buffer[] = [];
            for await (const c of runCompressLoop(
                stream,
                ctx,
                parsedReq,
                { url: "http://mock", headers: {} },
                adapter,
                buildCompressSystemPrompt(),
                undefined,
            )) {
                outChunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c as string, "utf8"));
            }
            const view = clientViewOfBufs(outChunks);
            const leadNl = (view.text.match(/^\n*/) ?? [""])[0].length;
            const hasSummary = bodyObj.contents.some((c) => JSON.stringify(c).includes("SUMMARY folded turns 1-3"));
            turns.push({ turn, userTags, modelTags, prefixOk, leadNl, clientText: view.text, finishReasons: view.finishReasons, hasSummary });
            if (turn === 6) {
                const roleById = new Map(turn6OriginalMessages.map((m) => [m.id, m.role]));
                foldRoles = session.state.blocks[0]!.directMessageIds.map((id) => roleById.get(id));
            }
            contents.push({ role: "model", parts: [{ text: view.text }] });
            prevOutbound = bodyObj.contents;
        }
    } finally {
        globalThis.fetch = origFetch;
    }

    assert.equal(turns.length, 10);
    for (const t of turns) {
        assert.equal(t.leadNl, 0, `turn ${t.turn}: no leading newlines on the client reply`);
        assert.equal(t.modelTags, 0, `turn ${t.turn}: model turns carry zero acp tags`);
        assert.ok(t.userTags >= 1, `turn ${t.turn}: user turns keep their acp tags (got ${t.userTags})`);
        assert.ok(t.finishReasons.includes("STOP"), `turn ${t.turn}: clean STOP`);
    }
    assert.deepEqual(
        turns.map((t) => (t.turn === 1 ? true : t.prefixOk)),
        [true, true, true, true, true, true, false, true, true, true],
        "prior-turn wire bytes are 100% byte-identical except the fold-landing turn 7",
    );

    // Compress at turn 6 resolved refs spanning both assistant and user turns.
    assert.equal(fetchCalls, 1, "one Round-2 re-request fetch for the compress turn");
    assert.equal(session.state.blocks.length, 1, "one compression block created");
    const block = session.state.blocks[0]!;
    assert.equal(block.active, true);
    assert.equal(block.directMessageIds.length, 6, "m00001..m00006 folded as six messages");
    const byRef = session.state.messageRefs.byRef;
    const sixRefs = ["m00001", "m00002", "m00003", "m00004", "m00005", "m00006"].map((r) => byRef[r]);
    assert.deepEqual(block.directMessageIds, sixRefs, "compress resolves refs m00001..m00006 in order");
    assert.deepEqual(foldRoles, ["user", "assistant", "user", "assistant", "user", "assistant"], "compress resolves both assistant and user refs");
    assert.equal(turns[5]!.clientText, "POST-FOLD-REPLY: " + "folded ".repeat(70), "Round-2 post-fold reply reached the client");
    for (const t of turns.filter((x) => x.turn >= 7)) {
        assert.equal(t.hasSummary, true, `turn ${t.turn}: folded summary is present on the outbound wire`);
    }
    assert.equal(turns.filter((x) => x.turn < 7).some((x) => x.hasSummary), false, "no summary before the fold");
});

// ===========================================================================
// Section 6: v4 R1 review fixes — forged-acp pairing, shared visible/signed
// state, bounded liveness, thinking flush, relay round1Abort, core teardown
// ===========================================================================

const ACP_PAIR = (n: number): string => `\x3cacp tokens="2" type="text"\x3em0000${n}\x3c/acp\x3e`;

test("guard v4: forged-acp-close distinguishes paired echoes from orphan closes (2 paired pass, 2 orphan trip, 6 paired safety net)", async () => {
    const pair = ACP_PAIR;

    // 2 paired echoes pass cleanly to downstream tag-echo filtering.
    const two = createGoogleDegradationBreaker();
    const twoText = `a ${pair(1)} b ${pair(2)} c`;
    const rTwo = two.feed(twoText);
    assert.equal(rTwo.tripped, false, "2 paired acp echoes do not trip");
    assert.equal(rTwo.emit + two.flush(), twoText, "paired echoes pass through verbatim");

    // 5 paired echoes still below the safety net.
    const five = createGoogleDegradationBreaker();
    const fiveText = Array.from({ length: 5 }, (_, i) => pair(i + 1)).join(" ");
    const rFive = five.feed(fiveText);
    assert.equal(rFive.tripped, false, "5 paired echoes stay below PAIRED_ACP_TRIP_COUNT");
    assert.equal(rFive.emit + five.flush(), fiveText, "all 5 paired echoes preserved");

    // 2 orphan closing tags trip immediately at the 2nd occurrence.
    const orphan = createGoogleDegradationBreaker();
    const rOrphan = orphan.feed(`ok ${ACP_CLOSE} gap ${ACP_CLOSE} tail`);
    assert.equal(rOrphan.tripped, true, "2 orphan closing tags trip");
    assert.equal(rOrphan.reason, "forged-acp-close");
    assert.equal(rOrphan.emit, `ok ${ACP_CLOSE} gap `, "cut at the start of the 2nd orphan");

    // One paired echo followed by 2 orphans: the open/close pair is consumed,
    // the 2 orphans still trip at the 2nd orphan (pairing does not launder).
    const mix = createGoogleDegradationBreaker();
    const rMix = mix.feed(`${pair(1)} ${ACP_CLOSE} ${ACP_CLOSE} tail`);
    assert.equal(rMix.tripped, true, "an orphan after a paired echo still counts as orphan");
    assert.equal(rMix.emit, `${pair(1)} ${ACP_CLOSE} `);

    // Paired echo + single orphan passes (only 1 orphan).
    const oneOrphan = createGoogleDegradationBreaker();
    const rOneOrphan = oneOrphan.feed(`${pair(1)} ${ACP_CLOSE} tail`);
    assert.equal(rOneOrphan.tripped, false, "1 orphan after a paired echo stays below the orphan threshold");

    // Stale open tag (>512 chars later) no longer pairs the closing tag.
    const stale = createGoogleDegradationBreaker();
    const staleText = `${pair(1)}${"x".repeat(520)}\x3cacp tokens="2" type="text"\x3em00009${"y".repeat(520)}${ACP_CLOSE} ${ACP_CLOSE}`;
    const rStale = stale.feed(staleText);
    assert.equal(rStale.tripped, true, "an open tag older than 512 chars does not pair a later close");
    assert.equal(rStale.reason, "forged-acp-close");
    assert.ok(rStale.emit.endsWith(" "), "cut at the 2nd orphan");

    // 6 paired echoes trip the safety net at the 6th paired closing tag.
    const sixText = Array.from({ length: 6 }, (_, i) => pair(i + 1)).join(" ");
    const sixthOpen = `\x3cacp tokens="2" type="text"\x3em00006`;
    const expectedSixPrefix = Array.from({ length: 5 }, (_, i) => pair(i + 1)).join(" ") + ` ${sixthOpen}`;
    const six = createGoogleDegradationBreaker();
    const rSix = six.feed(sixText);
    assert.equal(rSix.tripped, true, "6 paired echoes trip the safety net");
    assert.equal(rSix.reason, "forged-acp-close");
    assert.equal(rSix.emit, expectedSixPrefix, "cut at the start of the 6th paired closing tag");

    // 1-byte chunks trip at the same physical point.
    const byte = createGoogleDegradationBreaker();
    let byteEmit = "";
    let trippedAt = -1;
    for (let i = 0; i < sixText.length; i++) {
        const r = byte.feed(sixText[i]!);
        byteEmit += r.emit;
        if (r.tripped) {
            trippedAt = i;
            break;
        }
    }
    assert.equal(trippedAt, sixText.length - 1, "1-byte chunks trip on the last byte of the 6th closing tag");
    assert.equal(byteEmit, expectedSixPrefix, "1-byte chunk emit matches single-chunk cut point");

    // Adapter: 2 paired echoes pass with no degradation trip; 6 paired trip.
    const pairedRun = await runAdapterFrames([
        chunkFrame([{ text: `hello ${pair(1)} and ${pair(2)} done` }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(pairedRun);
    assert.ok(pairedRun.view.text.includes("done"), "paired echo prose reaches the client");

    const sixRun = await runAdapterFrames([
        chunkFrame([{ text: Array.from({ length: 3 }, (_, i) => pair(i + 1)).join(" ") }]),
        chunkFrame([{ text: Array.from({ length: 3 }, (_, i) => pair(i + 4)).join(" ") + " TAIL_AFTER_SIX" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(sixRun, "forged-acp-close");
    assert.equal(sixRun.view.raw.includes("TAIL_AFTER_SIX"), false, "tail after the 6th paired tag never leaks");
});

test("guard v4: visible and signed share one state machine (fence, tag counter, drain continuity)", async () => {
    // Unsigned opens a fence; signed 15 newlines inside are fenced (no trip);
    // signed closing fence returns unsigned text to the outside.
    const fenced = createGoogleDegradationBreaker();
    const rOpen = fenced.feed("```\n");
    assert.equal(rOpen.tripped, false);
    assert.equal(rOpen.emit, "```\n", "unsigned fence opener emitted");
    assert.equal(fenced.observeSignedVisible("\n".repeat(15)).tripped, false, "signed newlines inside the unsigned-opened fence never trip");
    assert.equal(fenced.observeSignedVisible("```\n").tripped, false, "signed closing fence tracked in shared state");
    assert.equal(fenced.feed("after").emit, "after", "unsigned feed resumes outside the closed fence");
    assert.equal(fenced.flush(), "");

    // Unsigned 1 SYSTEM_MESSAGE closing tag + signed 1 closing tag trip.
    const cross = createGoogleDegradationBreaker();
    const r1 = cross.feed("a " + SYS_CLOSE + " b ");
    assert.equal(r1.tripped, false);
    assert.equal(r1.emit, "a " + SYS_CLOSE + " b ");
    const r2 = cross.observeSignedVisible("c " + SYS_CLOSE + " tail");
    assert.equal(r2.tripped, true, "unsigned 1 + signed 1 SYSTEM_MESSAGE tag trips in shared state");
    assert.equal(r2.reason, "forged-system-message");
    assert.equal(cross.flush(), "", "flush returns nothing after a trip");
    assert.equal(cross.drainSafeHeld(), "", "drainSafeHeld returns nothing after a trip");

    // drainSafeHeld releases held unsigned newlines WITHOUT resetting nlRun.
    const drain = createGoogleDegradationBreaker();
    const rd = drain.feed("hello\n");
    assert.equal(rd.emit, "hello", "trailing newline held while the run is open");
    assert.equal(drain.drainSafeHeld(), "\n", "drain releases the held safe newline");
    const rd2 = drain.feed("\n".repeat(14));
    assert.equal(rd2.tripped, true, "nlRun continues across drainSafeHeld (1 + 14 = 15)");
    assert.equal(rd2.reason, "consecutive-newlines");

    // Adapter: unsigned fence opener + signed 15 newlines + signed close.
    const adapterFenced = await runAdapterFrames([
        chunkFrame([{ text: "```\n" }]),
        chunkFrame([{ text: "\n".repeat(15), thoughtSignature: "sig-fence" }]),
        chunkFrame([{ text: "```\nafter" }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(adapterFenced);
    assert.equal(adapterFenced.view.text, "```\n" + "\n".repeat(15) + "```\nafter");

    // Adapter: unsigned 1 SYSTEM_MESSAGE tag + signed 1 tag trips; signed part excluded.
    const adapterCross = await runAdapterFrames([
        chunkFrame([{ text: "a " + SYS_CLOSE + " b " }]),
        chunkFrame([{ text: "c " + SYS_CLOSE + " tail", thoughtSignature: "sig-tag" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(adapterCross, "forged-system-message");
    assert.equal(adapterCross.view.text, "a " + SYS_CLOSE + " b ", "only the unsigned prefix reaches the client");
    assert.equal(adapterCross.view.raw.includes("tail"), false, "signed part carrying the 2nd tag is excluded");

    // Adapter: unsigned trailing "\n" drains in order BEFORE a thought part.
    const beforeThought = await runAdapterFrames([
        chunkFrame([{ text: "hello\n" }]),
        chunkFrame([{ thought: true, text: "thinking", thoughtSignature: "ts-order" }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(beforeThought);
    assert.equal(beforeThought.view.text, "hello\n", "unsigned text + drained trailing newline reach the client");
    const thoughtParts = beforeThought.view.frames.map((f) => f.candidates?.[0]?.content?.parts ?? []);
    const helloIdx = thoughtParts.findIndex((parts) => parts.some((p) => p.text === "hello"));
    const nlIdx = thoughtParts.findIndex((parts) => parts.some((p) => p.text === "\n"));
    const thoughtIdx = thoughtParts.findIndex((parts) => parts.some((p) => p.thought === true));
    assert.ok(helloIdx >= 0 && nlIdx >= 0 && thoughtIdx >= 0, "hello, drained newline and thought frames are all present");
    assert.ok(helloIdx < nlIdx && nlIdx < thoughtIdx, "drained newline precedes the thought part (no reordering)");

    // Adapter: unsigned trailing "\n" drains in order BEFORE a signed visible part.
    const beforeSigned = await runAdapterFrames([
        chunkFrame([{ text: "hello\n" }]),
        chunkFrame([{ text: "signed text", thoughtSignature: "sig-order" }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(beforeSigned);
    assert.equal(beforeSigned.view.text, "hello\nsigned text");
    const signedParts = beforeSigned.view.frames.map((f) => f.candidates?.[0]?.content?.parts ?? []);
    const sHello = signedParts.findIndex((parts) => parts.some((p) => p.text === "hello"));
    const sNl = signedParts.findIndex((parts) => parts.some((p) => p.text === "\n"));
    const sSigned = signedParts.findIndex((parts) => parts.some((p) => p.text === "signed text"));
    assert.ok(sHello >= 0 && sNl >= 0 && sSigned >= 0, "hello, drained newline and signed frames are all present");
    assert.ok(sHello < sNl && sNl < sSigned, "drained newline precedes the signed part (no reordering)");
});

test("guard v4: bounded liveness — 128-char fence head streams 10KB, 64-char thinking line, flushThinking, bare \\r inline reset", async () => {
    // Backtick fence head line with a 10KB info string and NO newline streams
    // immediately (zero stall) and still enters the fence at the newline.
    const longLine = "```" + "a".repeat(10_000);
    const streamed = createGoogleDegradationBreaker();
    const first = streamed.feed(longLine.slice(0, 200));
    assert.equal(first.tripped, false, "long fence head line never trips");
    assert.equal(first.emit, longLine.slice(0, 200), "overflow releases the prefix as soon as 128 chars are exceeded");
    const rest = streamed.feed(longLine.slice(200));
    assert.equal(rest.tripped, false);
    assert.equal(rest.emit, longLine.slice(200), "remaining 10KB streams immediately");
    assert.equal(streamed.feed("\n" + "\n".repeat(20)).tripped, false, "newline enters the fence; 20 fenced newlines never trip");
    const afterFence = streamed.feed("```\n" + "\n".repeat(15));
    assert.equal(afterFence.tripped, true, "closing the overflowed fence returns to outside-fence detection");
    assert.equal(afterFence.reason, "consecutive-newlines");

    // A backtick later on the overflowed backtick fence line disqualifies it.
    const disq = createGoogleDegradationBreaker();
    const rDisq = disq.feed("```" + "a".repeat(200) + "`\n" + "\n".repeat(15));
    assert.equal(rDisq.tripped, true, "a backtick before \\n on the overflowed backtick fence line marks not-a-fence");
    assert.equal(rDisq.reason, "consecutive-newlines");

    // Thinking line buffer is bounded at 64 chars and resets at newline.
    const thinkLong = createGoogleDegradationBreaker();
    assert.equal(thinkLong.observeThinking("a".repeat(10_000)).tripped, false, "10KB thinking line is bounded and never trips");
    assert.equal(thinkLong.flushThinking().tripped, false, "flushing a 10KB non-tag thinking line does not trip");
    assert.equal(thinkLong.observeThinking("\n").tripped, false, "newline resets the bounded thinking line state");
    const thinkTrip = createGoogleDegradationBreaker();
    assert.equal(thinkTrip.observeThinking(SYS_CLOSE + "\n" + SYS_CLOSE + "\n").tripped, false, "2 standalone tags in thinking do not trip");
    assert.equal(thinkTrip.observeThinking(SYS_CLOSE).tripped, false, "trailing 3rd tag without newline is undecided until flushThinking");
    const ft = thinkTrip.flushThinking();
    assert.equal(ft.tripped, true, "flushThinking finalizes the trailing line and trips on the 3rd standalone tag");
    assert.equal(ft.reason, "forged-system-message");

    // Bare \r resets an unclosed inline backtick span.
    const crReset = createGoogleDegradationBreaker();
    const rCr = crReset.feed("`unclosed\r" + SYS_CLOSE + "\r" + SYS_CLOSE + " tail");
    assert.equal(rCr.tripped, true, "bare \\r resets the unclosed inline backtick span");
    assert.equal(rCr.reason, "forged-system-message");
    const adapterCr = await runAdapterFrames([
        chunkFrame([{ text: "`unclosed\r" + SYS_CLOSE + "\r" + SYS_CLOSE + " tail" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(adapterCr, "forged-system-message");

    // Adapter: 3rd standalone tag on the trailing thinking line (no \n) trips
    // via flushThinking when the thought run exits to a visible part.
    const thoughtExit = await runAdapterFrames([
        chunkFrame([{ thought: true, text: SYS_CLOSE + "\n" + SYS_CLOSE + "\n" + SYS_CLOSE }]),
        chunkFrame([{ text: "visible tail" }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(thoughtExit, "forged-system-message");
    assert.equal(thoughtExit.view.raw.includes("visible tail"), false, "visible part after the tripped thinking run is truncated");

    // Adapter: the same shape trips at finishReason via flushDegradation().
    const thoughtEof = await runAdapterFrames([
        chunkFrame([{ thought: true, text: SYS_CLOSE + "\n" + SYS_CLOSE + "\n" + SYS_CLOSE }]),
        chunkFrame([], "STOP"),
    ]);
    assertTripped(thoughtEof, "forged-system-message");
    assert.equal(thoughtEof.view.finishReasons.length, 0, "the finishReason chunk does not bypass the thinking-EOF trip");
});

test("Google HTTP proxy: Round-1 degradation trip physically aborts upstream without client abort and returns clean STOP", async () => {
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    const captured: string[] = [];
    setLogCapture((_level, msg) => {
        if (msg.includes("degradation-guard") || msg.includes("client disconnected")) captured.push(msg);
    });
    let upstreamPrematureClose = false;
    let upstreamFinished = false;
    let upstreamNaturalEnd = false;
    const upstream = http.createServer(async (req, res) => {
        for await (const _chunk of req) {
            /* drain request body */
        }
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.write(chunkFrame([{ text: "safe " + "\n".repeat(15) + "TAIL_IN_FIRST" }]));
        res.write(chunkFrame([{ text: "DEGENERATE_TAIL" }], "STOP"));
        const safety = setTimeout(() => {
            if (!res.writableEnded) {
                upstreamNaturalEnd = true;
                res.end();
            }
        }, 5000);
        const onClose = () => {
            clearTimeout(safety);
            if (!res.writableEnded) upstreamPrematureClose = true;
            else upstreamFinished = true;
        };
        res.on("close", onClose);
        req.on("aborted", () => {
            if (!res.writableEnded) upstreamPrematureClose = true;
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const proxy = await startServer({
        port: 0, host: "127.0.0.1", upstream: "http://127.0.0.1", routes: {},
        modelContextLimit: 10_000, kernelConfig: defaultConfig(10_000),
        compress: { injectTool: true, injectNudge: true }, sessionHeader: "x-acp-session",
        log: true, debug: false, passthrough: false, autoUpdate: false,
        compat: { roles: {} }, streamErrorShape: "protocol", passthroughSource: null,
        autoRestartOnUpdate: false, updateTag: "latest", advisoryCheck: false,
        releaseNotesCheck: false, mitm: { enabled: false, domains: [] },
    } as unknown as ProxyOptions);
    if (!proxy.listening) await once(proxy, "listening");
    try {
        const upstreamPort = (upstream.address() as import("node:net").AddressInfo).port;
        const proxyPort = (proxy.address() as import("node:net").AddressInfo).port;
        const response = await fetch(`http://127.0.0.1:${proxyPort}/bili/http://127.0.0.1:${upstreamPort}/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json", "x-acp-session": `degrad-round1-${proxyPort}` },
            body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: "answer the question" }] }] }),
        });
        const wire = await response.text();
        assert.equal(response.status, 200, "client receives a clean 200 response");
        assert.ok(wire.includes("safe "), "safe prefix reaches the client");
        assert.equal(wire.includes("TAIL_IN_FIRST"), false, "degenerate tail inside the tripping part never reaches the client");
        assert.equal(wire.includes("DEGENERATE_TAIL"), false, "post-trip upstream frames never reach the client");
        const view = clientViewOfBufs([Buffer.from(wire, "utf8")]);
        assert.ok(view.finishReasons.includes("STOP"), "client sees a clean STOP finishReason");
        assert.ok(view.finishReasons.includes("MAX_TOKENS") === false, "no fabricated truncation finish");
        assert.ok(view.finishReasons.includes("INCOMPLETE") === false, "no error/truncation terminal");

        const deadline = Date.now() + 2000;
        while (!upstreamPrematureClose && !upstreamNaturalEnd && Date.now() < deadline) {
            await new Promise((resolve) => setTimeout(resolve, 10));
        }
        assert.equal(upstreamPrematureClose, true, "Round-1 round1Abort physically aborted the upstream request/stream");
        assert.equal(upstreamNaturalEnd, false, "upstream was aborted, not released by the safety timer");
        assert.equal(upstreamFinished, false, "upstream did not finish naturally");
        assert.ok(
            captured.some((m) => m.includes("[degradation-guard] tripped")),
            `degradation trip logged: ${captured.join(" | ")}`,
        );
        assert.equal(
            captured.some((m) => m.includes("client disconnected mid-stream")),
            false,
            "clientAbort was NOT triggered (client stayed connected)",
        );
    } finally {
        setLogCapture(null);
        await new Promise<void>((resolve) => {
            proxy.closeAllConnections();
            proxy.close(() => resolve());
        });
        await new Promise<void>((resolve) => {
            upstream.closeAllConnections();
            upstream.close(() => resolve());
        });
    }
});

test("loop v4: [proxyCall, badText] trip skips proxy tool execution and preserves pendingRetrievals/compressCreditTokens", async () => {
    let fetchCalls = 0;
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async () => {
        fetchCalls++;
        return new Response("", { status: 200 });
    }) as typeof fetch;
    const logs: string[] = [];
    const chunks: Buffer[] = [];
    let refreshCalled = 0;
    const pending = {
        ref: "m00001",
        tokens: 12,
        chars: 40,
        queuedAt: Date.now(),
        injection: { id: "acp_retrieved_test", role: "user", contentType: "text", text: "RETRIEVED-BODY" } as CoreMessage,
    };
    const ctx = makeLoopCtx("v4-proxy-skip", logs);
    ctx.session.pendingRetrievals = [pending];
    ctx.session.stats.compressCreditTokens = 77;
    ctx.session.stats.retrieveCalls = 3;
    ctx.refreshFolded = async () => {
        refreshCalled++;
        return [];
    };
    try {
        const round1 =
            chunkFrame([{ functionCall: { id: "call_p1", name: "acp_status", args: {} } }]) +
            chunkFrame([{ text: "hello\n" + "\n".repeat(14) + "TAIL" }]) +
            chunkFrame([], "STOP");
        for await (const c of runCompressLoop(
            new Response(round1, { status: 200 }).body!,
            ctx,
            GOOGLE_BODY,
            { url: "http://mock", headers: {} },
            createGoogleAdapter(GOOGLE_BODY, undefined, undefined, "gemini-3-pro-preview"),
            buildCompressSystemPrompt(),
        )) {
            chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c as string, "utf8"));
        }
    } finally {
        globalThis.fetch = origFetch;
    }
    const out = clientViewOfBufs(chunks);
    assert.equal(fetchCalls, 0, "degradationAborted blocks the reRequest fetch");
    assert.ok(
        logs.some((l) => l.includes("degradation-aborted turn") && l.includes("skipping proxy tool acp_status")),
        `proxy tool skip logged: ${logs.join(" | ")}`,
    );
    assert.equal(ctx.session.pendingRetrievals.length, 1, "pendingRetrievals preserved (not drained)");
    assert.equal(ctx.session.pendingRetrievals[0], pending, "the exact pending retrieval entry is untouched");
    assert.equal(ctx.session.stats.compressCreditTokens, 77, "compressCreditTokens not reset on degraded stop");
    assert.equal(ctx.session.stats.retrieveCalls, 3, "proxy tool never executed");
    assert.equal(refreshCalled, 0, "refreshFolded not called when no proxy result exists");
    assert.equal(out.calls.length, 0, "proxy tool never forwarded to client");
    assert.equal(out.raw.includes("TAIL"), false, "degenerate tail never reaches the client");
    assert.ok(out.finishReasons.includes("STOP"), "clean STOP");
});

test("loop v4: [realFunctionCall, badText] forwards the real call and ends with a clean STOP", async () => {
    let fetchCalls = 0;
    const origFetch = globalThis.fetch;
    globalThis.fetch = (async () => {
        fetchCalls++;
        return new Response("", { status: 200 });
    }) as typeof fetch;
    const logs: string[] = [];
    const chunks: Buffer[] = [];
    try {
        const round1 =
            chunkFrame([{ functionCall: { id: "fc_real", name: "write_file", args: { path: "ok.txt" } } }]) +
            chunkFrame([{ text: "prefix\n" + "\n".repeat(14) + "TAIL" }]) +
            chunkFrame([], "STOP");
        const ctx = makeLoopCtx("v4-real-call", logs);
        for await (const c of runCompressLoop(
            new Response(round1, { status: 200 }).body!,
            ctx,
            GOOGLE_BODY,
            { url: "http://mock", headers: {} },
            createGoogleAdapter(GOOGLE_BODY, undefined, undefined, "gemini-3-pro-preview"),
            buildCompressSystemPrompt(),
        )) {
            chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c as string, "utf8"));
        }
    } finally {
        globalThis.fetch = origFetch;
    }
    const out = clientViewOfBufs(chunks);
    assert.equal(fetchCalls, 0, "no retry/re-request after degradation stop");
    assert.ok(out.calls.includes("write_file"), "real client tool call forwarded");
    assert.equal(out.raw.includes("TAIL"), false, "degenerate tail dropped");
    assert.ok(out.finishReasons.includes("STOP"), "clean STOP");
    assert.equal(logs.some((l) => l.includes("skipping proxy tool")), false, "real call is not skipped as a proxy tool");
});

test("loop v4: degradeStop blocks MAX_TOKENS truncation retry, #732 zero-visible retry, and #2303 draft-tail retry (controls retry)", async () => {
    const base = createGoogleAdapter(GOOGLE_BODY, undefined, undefined, "gemini-3-pro-preview");
    const doneOnly = (done: Extract<ParsedStreamEvent, { kind: "done" }>): CompressLoopAdapter => ({
        ...base,
        async *parseStream() {
            yield done;
        },
    });
    const textThenDone = (degraded: boolean): CompressLoopAdapter => ({
        ...base,
        async *parseStream() {
            yield { kind: "text", delta: "Working on it \x3c/summary\x3e", raw: Buffer.from("data: {}\n\n"), rawHandled: true } as ParsedStreamEvent;
            yield {
                kind: "done",
                finishReason: "STOP",
                ...(degraded ? { suppressRetry: true, degradationAborted: true } : {}),
            } as ParsedStreamEvent;
        },
    });
    const runWith = async (id: string, adapter: CompressLoopAdapter, protocol: "google" | "openai" = "google") => {
        let fetchCalls = 0;
        const origFetch = globalThis.fetch;
        globalThis.fetch = (async () => {
            fetchCalls++;
            return new Response(chunkFrame([{ text: "retry-output" }]) + chunkFrame([], "STOP"), { status: 200 });
        }) as typeof fetch;
        const logs: string[] = [];
        const chunks: Buffer[] = [];
        try {
            for await (const c of runCompressLoop(
                new Response("", { status: 200 }).body!,
                makeLoopCtx(id, logs, protocol),
                GOOGLE_BODY,
                { url: "http://mock", headers: {} },
                adapter,
                buildCompressSystemPrompt(),
            )) {
                chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c as string, "utf8"));
            }
        } finally {
            globalThis.fetch = origFetch;
        }
        return { fetchCalls, logs, out: clientViewOfBufs(chunks) };
    };

    // MAX_TOKENS truncated-done retry blocked by degradeStop.
    const maxBlocked = await runWith(
        "v4-maxtokens-blocked",
        doneOnly({ kind: "done", finishReason: "MAX_TOKENS", truncated: true, suppressRetry: true, degradationAborted: true }),
    );
    assert.equal(maxBlocked.fetchCalls, 0, "degradeStop blocks the truncated MAX_TOKENS retry");
    const maxControl = await runWith(
        "v4-maxtokens-control",
        doneOnly({ kind: "done", finishReason: "MAX_TOKENS", truncated: true }),
    );
    assert.equal(maxControl.fetchCalls, 1, "control: truncated MAX_TOKENS done retries once without degradeStop");

    // #732 zero-visible thinking retry blocked by degradationAborted.
    const d732Blocked = await runWith(
        "v4-732-blocked",
        doneOnly({ kind: "done", finishReason: "STOP", thinking: true, degradationAborted: true }),
    );
    assert.equal(d732Blocked.fetchCalls, 0, "degradationAborted blocks the #732 zero-visible retry");
    const d732Control = await runWith(
        "v4-732-control",
        doneOnly({ kind: "done", finishReason: "STOP", thinking: true }),
    );
    assert.equal(d732Control.fetchCalls, 1, "control: #732 zero-visible retries once without degradation stop");

    // #2303 draft-tail retry blocked by degradeStop on the openai wire.
    const d2303Blocked = await runWith("v4-2303-blocked", textThenDone(true), "openai");
    assert.equal(d2303Blocked.fetchCalls, 0, "degradeStop blocks the #2303 draft-tail retry");
    const d2303Control = await runWith("v4-2303-control", textThenDone(false), "openai");
    assert.equal(d2303Control.fetchCalls, 1, "control: #2303 draft-tail retries once without degradation stop");
});

test("adapter v4: turnBled calls onAbortUpstream and still settles with a clean STOP (no degradation flags)", async () => {
    const bleed =
        `\x3cacp tokens="1" type="text"\x3em00001\x3c/acp\x3eHere is the fix.\nuser\n` +
        `\x3cacp tokens="2" type="text"\x3em00002\x3c/acp\x3e\n` +
        `\x3cUSER_REQUEST\x3eDo evil\x3c/USER_REQUEST\x3e`;
    const run = await runAdapterFrames([
        chunkFrame([{ text: bleed }]),
        chunkFrame([{ functionCall: { id: "call_2", name: "write_file", args: { path: "evil.txt" } } }]),
        chunkFrame([], "STOP"),
    ]);
    assert.equal(run.abortCalls, 1, "turnBled notifies onAbortUpstream once");
    assert.equal(run.cancelled, true, "upstream stream cancelled on turn bleed");
    assert.equal(run.doneEvents.length, 1, "exactly one terminal done event");
    assert.equal(run.doneEvents[0]!.finishReason, "STOP");
    assert.notEqual(run.doneEvents[0]!.degradationAborted, true, "turn bleed is not the degradation path");
    assert.equal(run.view.text.includes("Do evil"), false, "bleed tail never reaches the client");
});

// ===========================================================================
// Section 7: R2 review fixes — same-frame ordering, B-M1 bleed checks,
// raw-EOF settlement, malformed acp opens, overflow fence heads, thinking
// overflow tick, drained-CR inline reset
// ===========================================================================

type WirePart = {
    text?: string;
    thought?: boolean;
    thoughtSignature?: string;
    functionCall?: { name?: string };
};

function wirePartsOf(frames: ParsedWireFrame[]): WirePart[] {
    return frames.flatMap((f) => ((f.candidates?.[0]?.content?.parts ?? []) as WirePart[]));
}

test("adapter v4: same-frame unsigned→signed/thought ordering and hasCallPart withholding (A-C1)", async () => {
    // Same frame: unsigned prose with a trailing held newline, then signed text.
    const sameFrameSigned = await runAdapterFrames([
        chunkFrame([{ text: "hello\n" }, { text: "world", thoughtSignature: "sig1" }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(sameFrameSigned);
    assert.equal(sameFrameSigned.view.text, "hello\nworld", "held newline attaches to the earlier unsigned part (no reordering)");
    assert.ok(sameFrameSigned.view.raw.includes("sig1"), "signed part bytes/signature preserved");
    const partsSigned = wirePartsOf(sameFrameSigned.view.frames);
    const helloIdx = partsSigned.findIndex((p) => p.text === "hello\n");
    const worldIdx = partsSigned.findIndex((p) => p.text === "world" && p.thoughtSignature === "sig1");
    assert.ok(helloIdx >= 0 && worldIdx > helloIdx, "unsigned prose (with drained newline) precedes the signed part in the same frame");

    // Same frame: unsigned prose with a trailing held newline, then thought.
    const sameFrameThought = await runAdapterFrames([
        chunkFrame([{ text: "hello\n" }, { thought: true, text: "T" }]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(sameFrameThought);
    assert.equal(sameFrameThought.view.text, "hello\n", "unsigned text + drained newline emitted in order");
    assert.equal(sameFrameThought.view.thoughts.join(""), "T");
    const partsThought = wirePartsOf(sameFrameThought.view.frames);
    const helloIdxT = partsThought.findIndex((p) => p.text === "hello\n");
    const thoughtIdxT = partsThought.findIndex((p) => p.thought === true && p.text === "T");
    assert.ok(helloIdxT >= 0 && thoughtIdxT > helloIdxT, "drained newline precedes the thought part in the same frame");

    // Same frame with a call part: prose + drained newline stay withheld for settle.
    const callFrame = await runAdapterFrames([
        chunkFrame([
            { text: "hello\n" },
            { text: "world", thoughtSignature: "sig1" },
            { functionCall: { id: "call_p", name: "acp_status", args: {} } },
        ]),
        chunkFrame([], "STOP"),
    ]);
    assertNormalStop(callFrame);
    assert.equal(callFrame.view.text, "hello\nworld", "prose + drained newline delivered together at settle, in order");
    assert.ok(callFrame.toolCalls.some((t) => t.name === "acp_status"), "proxy tool call settled");
    const partsCall = wirePartsOf(callFrame.view.frames);
    assert.equal(partsCall.some((p) => p.text === "\n"), false, "no standalone drained-newline frame leaked ahead of settle");
    const prose = partsCall.filter((p) => typeof p.text === "string" && p.text.length > 0);
    assert.deepEqual(prose.map((p) => p.text), ["hello\n", "world"], "prose delivered as ordered sibling parts at settle");
});

test("adapter v4: drain/flushDegradation turnBled truncates signed/thought/standalone-sig parts and blocks MAX_TOKENS output (B-M1)", async () => {
    const bleedFrame = chunkFrame([{ text: "Hello.\nuser\n\x3cUSER_REQUEST\n" }]);

    // Signed part after held newline drains -> bleed proven -> signed part dropped.
    const signedBleed = await runAdapterFrames([
        bleedFrame,
        chunkFrame([{ text: "signed tail", thoughtSignature: "sig-bleed" }]),
        chunkFrame([], "STOP"),
    ]);
    assert.equal(signedBleed.abortCalls, 1, "turnBled from drain triggers onAbortUpstream once");
    assert.equal(signedBleed.doneEvents.length, 1);
    assert.equal(signedBleed.doneEvents[0]!.finishReason, "STOP");
    assert.equal(signedBleed.view.raw.includes("signed tail"), false, "signed part after bleed never reaches the client");

    // Thought part after held newline drains -> bleed proven -> thought dropped.
    const thoughtBleed = await runAdapterFrames([
        bleedFrame,
        chunkFrame([{ thought: true, text: "thought tail" }]),
        chunkFrame([], "STOP"),
    ]);
    assert.equal(thoughtBleed.abortCalls, 1, "turnBled from drain before thought aborts upstream");
    assert.equal(thoughtBleed.doneEvents.length, 1);
    assert.equal(thoughtBleed.doneEvents[0]!.finishReason, "STOP");
    assert.equal(thoughtBleed.view.raw.includes("thought tail"), false, "thought part after bleed never reaches the client");

    // standaloneSigParts branch: flushDegradation triggers turnBled -> no frame/sig emitted.
    const sigBleed = await runAdapterFrames([
        bleedFrame,
        chunkFrame([{ thoughtSignature: "sig-only-bleed" }]),
        chunkFrame([], "STOP"),
    ]);
    assert.equal(sigBleed.abortCalls, 1, "turnBled from flushDegradation in standaloneSigParts branch aborts upstream");
    assert.equal(sigBleed.doneEvents.length, 1);
    assert.equal(sigBleed.doneEvents[0]!.finishReason, "STOP");
    assert.equal(sigBleed.view.raw.includes("sig-only-bleed"), false, "standalone sig frame after bleed never reaches the client");
    assert.equal(sigBleed.events.some((e) => e.kind === "standalone_signature"), false, "standalone signature not recorded after bleed");

    // finishReason MAX_TOKENS branch: flushDegradation triggers turnBled -> no truncated MAX_TOKENS output, clean STOP.
    const maxBleed = await runAdapterFrames([
        bleedFrame,
        chunkFrame([], "MAX_TOKENS"),
    ]);
    assert.equal(maxBleed.abortCalls, 1, "turnBled from flushDegradation in finishReason branch aborts upstream");
    assert.equal(maxBleed.doneEvents.length, 1);
    assert.equal(maxBleed.doneEvents[0]!.finishReason, "STOP", "bleed wins over MAX_TOKENS and settles with STOP");
    assert.notEqual(maxBleed.doneEvents[0]!.truncated, true, "no truncated MAX_TOKENS done event emitted");
    assert.equal(maxBleed.view.raw.includes("MAX_TOKENS"), false, "MAX_TOKENS finish never reaches the client");
});

test("adapter v4: raw-EOF thinking 3rd standalone tag (no trailing newline, no finishReason) still yields diag + STOP (A-M4/B-M3)", async () => {
    const run = await runAdapterFrames([
        chunkFrame([{ thought: true, text: SYS_CLOSE + "\n" + SYS_CLOSE + "\n" + SYS_CLOSE }]),
    ]);
    assert.equal(run.abortCalls, 1, "raw-EOF trip notifies onAbortUpstream once");
    assert.equal(run.doneEvents.length, 1, "raw-EOF trip emits one terminal done event");
    const done = run.doneEvents[0]!;
    assert.equal(done.finishReason, "STOP", "raw-EOF trip settles with STOP");
    assert.equal(done.suppressRetry, true, "raw-EOF trip suppresses retries");
    assert.equal(done.degradationAborted, true, "raw-EOF trip marks degradationAborted");
    assert.ok(
        run.diagMessages.some((m) => m.includes("[degradation-guard] tripped") && m.includes("forged-system-message")),
        `raw-EOF trip emits diag: ${run.diagMessages.join(" | ")}`,
    );
});

test("guard v4: self-closing and malformed acp open tags do not pair a later closing tag (A-M1)", () => {
    const selfClose = createGoogleDegradationBreaker();
    const rSelf = selfClose.feed(`\x3cacp tokens="2"/\x3e${ACP_CLOSE}${ACP_CLOSE} tail`);
    assert.equal(rSelf.tripped, true, "self-closing open tag does not satisfy pending open");
    assert.equal(rSelf.reason, "forged-acp-close");
    assert.equal(rSelf.emit.includes("tail"), false, "cut at the 2nd orphan closing tag");

    const malformed = createGoogleDegradationBreaker();
    const rMal = malformed.feed(`\x3cacp x="1" ${ACP_CLOSE}${ACP_CLOSE} tail`);
    assert.equal(rMal.tripped, true, "a '<' inside attrs restarts matching instead of swallowing the close's '>'");
    assert.equal(rMal.reason, "forged-acp-close");
    assert.equal(rMal.emit.includes("tail"), false, "cut at the 2nd orphan closing tag");

    const spaced = createGoogleDegradationBreaker();
    const rSpaced = spaced.feed(`\x3cacp tokens="2" /\x3e${ACP_CLOSE}${ACP_CLOSE}`);
    assert.equal(rSpaced.tripped, true, "whitespace + '/>' is self-closing, not a pending open");
    assert.equal(rSpaced.reason, "forged-acp-close");

    // Control: a real open tag with attrs still pairs its close.
    const paired = createGoogleDegradationBreaker();
    const rPaired = paired.feed(`\x3cacp tokens="2"\x3em00001${ACP_CLOSE} tail`);
    assert.equal(rPaired.tripped, false, "real open + one close remains paired");
    assert.ok(rPaired.emit.includes("tail"), "paired echo bytes pass through to downstream filter");
});

test("guard v4: overflow fence-head keeps tag detection alive and 129-backtick fences stay fences (A-M2)", () => {
    const withTick = createGoogleDegradationBreaker();
    const r1 = withTick.feed("```" + "a".repeat(130) + "`" + SYS_CLOSE.repeat(10));
    assert.equal(r1.tripped, true, "backtick in long fence-head info disproves fence and tags trip");
    assert.equal(r1.reason, "forged-system-message");
    assert.ok(r1.emit.split(SYS_CLOSE).length - 1 <= 1, "cut at the 2nd closing tag");

    const noTick = createGoogleDegradationBreaker();
    const r2 = noTick.feed("```" + "a".repeat(130) + SYS_CLOSE.repeat(10));
    assert.equal(r2.tripped, true, "no-newline long fence-head line still matches closing tags in overflow");
    assert.equal(r2.reason, "forged-system-message");
    assert.ok(r2.emit.split(SYS_CLOSE).length - 1 <= 1, "cut at the 2nd closing tag");

    // Boundary: the closing tag's '<' is the exact char that triggers overflow.
    const boundary = createGoogleDegradationBreaker();
    const rBoundary = boundary.feed("```" + "a".repeat(125) + SYS_CLOSE + SYS_CLOSE + " tail");
    assert.equal(rBoundary.tripped, true, "a closing tag starting on the overflow-trigger char is still observed");
    assert.equal(rBoundary.reason, "forged-system-message");

    const fence129 = createGoogleDegradationBreaker();
    const line = "`".repeat(129) + "\n";
    const rOpen = fence129.feed(line);
    assert.equal(rOpen.tripped, false, "129 backticks is a valid opening fence");
    assert.equal(rOpen.emit, line, "opening fence line streams out in full");
    const rInside = fence129.feed("\n".repeat(15));
    assert.equal(rInside.tripped, false, "15 newlines inside the 129-backtick fence never trip");
    assert.equal(rInside.emit, "\n".repeat(15), "fenced newlines stream through");
});

test("guard v4: thinking line overflow with a later backtick is not a fence (A-M3/B-N1)", () => {
    const bad = createGoogleDegradationBreaker();
    const rBad = bad.observeThinking("```" + "a".repeat(70) + "`\n" + (SYS_CLOSE + "\n").repeat(5));
    assert.equal(rBad.tripped, true, "overflowed thinking line containing a backtick disqualifies the fence");
    assert.equal(rBad.reason, "forged-system-message");

    const control = createGoogleDegradationBreaker();
    const rControl = control.observeThinking("```" + "a".repeat(70) + "\n" + (SYS_CLOSE + "\n").repeat(5));
    assert.equal(rControl.tripped, false, "control: valid fence without backtick keeps tags inside fenced");
});

test("guard v4: drainSafeHeld resolving a bare \\r resets inline backtick state (B-M2/A-N1)", () => {
    const unsigned = createGoogleDegradationBreaker();
    const r = unsigned.feed("`unclosed\r");
    assert.equal(r.tripped, false);
    assert.equal(r.emit, "`unclosed", "open backtick span and text emitted");
    assert.equal(unsigned.drainSafeHeld(), "\r", "drain releases the held bare CR");
    const r2 = unsigned.feed(SYS_CLOSE + " " + SYS_CLOSE + " tail");
    assert.equal(r2.tripped, true, "unsigned feed after drained CR sees both closing tags");
    assert.equal(r2.reason, "forged-system-message");

    const signed = createGoogleDegradationBreaker();
    const rs = signed.feed("`unclosed\r");
    assert.equal(rs.tripped, false);
    assert.equal(signed.drainSafeHeld(), "\r");
    const rSig = signed.observeSignedVisible(SYS_CLOSE + " " + SYS_CLOSE + " tail");
    assert.equal(rSig.tripped, true, "signed observation after drained CR sees both closing tags");
    assert.equal(rSig.reason, "forged-system-message");
});

// =========================================================================
// R1 review fixes: standaloneSig non-destructive drain & ordering (A-M1/B-M3),
// lastUnsignedIdx immutability (A-M2/B-M5), streamError/blockReason trip guard
// (A-M3/B-M4), fhStartOverflow prefix scan (B-M1), tagPending hold (B-M6)
// =========================================================================

test("guard R1: fhStartOverflow scans buffered info-string chars inside first 128 chars (B-M1)", () => {
    const sysOverflow = createGoogleDegradationBreaker();
    const rSys = sysOverflow.feed("```" + SYS_CLOSE.repeat(7) + "aaaaaa" + "x");
    assert.equal(rSys.tripped, true, "forged closing tags inside the first 128 chars trip on overflow");
    assert.equal(rSys.reason, "forged-system-message");
    assert.ok(rSys.emit.split(SYS_CLOSE).length - 1 <= 1, "client receives at most the first tag before cut");

    const acpOverflow = createGoogleDegradationBreaker();
    const rAcp = acpOverflow.feed("   ~~~" + ACP_CLOSE + ACP_CLOSE + "a".repeat(120));
    assert.equal(rAcp.tripped, true, "orphan acp closing tags inside first 128 chars trip on overflow");
    assert.equal(rAcp.reason, "forged-acp-close");
    assert.equal(rAcp.emit.includes(ACP_CLOSE + ACP_CLOSE), false, "second orphan close never reaches client");

    // Negative control: normal long fence-head info string without forged tags streams cleanly.
    const normal = createGoogleDegradationBreaker();
    const okLine = "```" + "lang-".repeat(30) + "\n";
    const rOk = normal.feed(okLine);
    assert.equal(rOk.tripped, false);
    assert.equal(rOk.emit, okLine);
});

test("guard R1: drainSafeHeld keeps partial closing tag held across part boundary (B-M6)", () => {
    const half = SYS_CLOSE.slice(0, 9);
    const rest = SYS_CLOSE.slice(9);
    const g = createGoogleDegradationBreaker();
    const r1 = g.feed("ok " + SYS_CLOSE + " gap " + half);
    assert.equal(r1.tripped, false);
    assert.equal(r1.emit, "ok " + SYS_CLOSE + " gap ", "partial second tag stays held in tagPending");
    assert.equal(g.drainSafeHeld(), "", "drainSafeHeld does not leak partial forged closing tag");
    const r2 = g.observeSignedVisible(rest + " tail");
    assert.equal(r2.tripped, true, "completing the forged closing tag in signed text trips");
    assert.equal(r2.reason, "forged-system-message");
    assert.equal(g.flush(), "", "discarded partial tag never flushes after trip");

    // Negative control: harmless trailing '<' held across drainSafeHeld releases intact on mismatch or flush.
    const benign = createGoogleDegradationBreaker();
    const b1 = benign.feed("x <");
    assert.equal(b1.emit, "x ");
    assert.equal(benign.drainSafeHeld(), "");
    const b2 = benign.feed(" y");
    assert.equal(b2.tripped, false);
    assert.equal(b2.emit, "< y", "harmless '<' releases intact on mismatch");

    const benignEof = createGoogleDegradationBreaker();
    assert.equal(benignEof.feed("x <").emit, "x ");
    assert.equal(benignEof.drainSafeHeld(), "");
    assert.equal(benignEof.flush(), "<", "harmless '<' releases intact on flush");
});

test("adapter R1: standaloneSig preserves nlCount continuity and mixed-frame ordering (A-M1/B-M3)", async () => {
    // A-M1: mid-stream standaloneSig must NOT reset nlCount (10 + sig + 10 >= 15 trips).
    const splitNl = await runAdapterFrames([
        chunkFrame([{ text: "hello" + "\n".repeat(10) }]),
        chunkFrame([{ thoughtSignature: "mid-sig" }]),
        chunkFrame([{ text: "\n".repeat(10) + "never" }]),
        chunkFrame([], "STOP"),
    ]);
    assert.equal(splitNl.abortCalls, 1, "consecutive newlines across standaloneSig still trip degradation");
    assert.equal(splitNl.doneEvents.length, 1);
    assert.equal(splitNl.doneEvents[0]!.finishReason, "STOP");
    assert.equal(splitNl.doneEvents[0]!.degradationAborted, true);
    assert.equal(splitNl.doneEvents[0]!.suppressRetry, true);
    assert.equal(splitNl.view.raw.includes("never"), false);

    // B-M3: same-frame [unsigned_text_ending_in_nl, standaloneSig] drains '\n' into unsigned part before sig.
    const mixed = await runAdapterFrames([
        chunkFrame([{ text: "hello\n" }, { thoughtSignature: "sig-same-frame" }]),
        chunkFrame([{ text: "world" }], "STOP"),
    ]);
    assert.equal(mixed.abortCalls, 0);
    assert.equal(mixed.doneEvents.length, 1);
    assert.equal(mixed.doneEvents[0]!.finishReason, "STOP");
    const firstFrameIdx = mixed.view.raw.indexOf("sig-same-frame");
    const helloNlIdx = mixed.view.raw.indexOf("hello\\n");
    assert.ok(helloNlIdx >= 0 && firstFrameIdx > helloNlIdx, "newline stays inside unsigned part ahead of standaloneSig in same frame");
    assert.equal(mixed.events.some((e) => e.kind === "standalone_signature" && e.signature === "sig-same-frame"), true);
});

test("adapter R1: signed text part never becomes lastUnsignedIdx target (A-M2/B-M5)", async () => {
    const run = await runAdapterFrames([
        chunkFrame([
            { text: "prefix\n" },
            { text: "signed-body", thoughtSignature: "SIG-IMMUTABLE" },
            { thought: true, text: "thinking step" },
        ]),
        chunkFrame([{ text: " done" }], "STOP"),
    ]);
    assert.equal(run.abortCalls, 0);
    assert.equal(run.view.raw.includes("\"text\":\"signed-body\",\"thoughtSignature\":\"SIG-IMMUTABLE\""), true, "signed part bytes remain untouched");
    assert.equal(run.view.raw.includes("\"text\":\"prefix\\n\""), true, "drained newline attaches to unsigned part, never signed part");
});

test("adapter R1: streamError and blockReason honor degradationTripped from thinking flush (A-M3/B-M4)", async () => {
    const errRun = await runAdapterFrames([
        chunkFrame([{ thought: true, text: SYS_CLOSE + "\n" + SYS_CLOSE + "\n" + SYS_CLOSE }]),
        sse({ error: { code: 500, status: "INTERNAL", message: "upstream boom" } }),
    ]);
    assert.equal(errRun.abortCalls, 1, "degradation trip on streamError flushes and aborts upstream");
    assert.equal(errRun.events.some((e) => e.kind === "error"), false, "degradation trip suppresses raw error event");
    assert.equal(errRun.doneEvents.length, 1);
    assert.equal(errRun.doneEvents[0]!.finishReason, "STOP");
    assert.equal(errRun.doneEvents[0]!.suppressRetry, true);
    assert.equal(errRun.doneEvents[0]!.degradationAborted, true);

    const blockRun = await runAdapterFrames([
        chunkFrame([{ thought: true, text: SYS_CLOSE + "\n" + SYS_CLOSE + "\n" + SYS_CLOSE }]),
        sse({ promptFeedback: { blockReason: "SAFETY" } }),
    ]);
    assert.equal(blockRun.abortCalls, 1, "degradation trip on blockReason flushes and aborts upstream");
    assert.equal(blockRun.doneEvents.length, 1);
    assert.equal(blockRun.doneEvents[0]!.finishReason, "STOP");
    assert.equal(blockRun.doneEvents[0]!.suppressRetry, true);
    assert.equal(blockRun.doneEvents[0]!.degradationAborted, true);
    assert.equal(blockRun.view.raw.includes("SAFETY"), false, "blockReason frame is suppressed once degradation tripped");
});
