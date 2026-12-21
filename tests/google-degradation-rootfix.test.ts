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
import type http from "node:http";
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

function makeLoopCtx(id: string, logs: string[], protocol: "google" | "responses" = "google"): LoopCtx {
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
