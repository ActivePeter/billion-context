import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { createCore } from "../src/compress.js";
import { createInitialState } from "../src/state.js";
import { defaultConfig } from "../src/config.js";
import { prune } from "../src/prune.js";
import { hideConsumedCompressCalls } from "../src/hide-consumed.js";
import { hideAbsorbedMessages } from "../src/absorb.js";
import { truncateLargeToolOutputs } from "../src/truncate-tools.js";
import { coreToGoogle, googleToCore } from "../src/wire/google.js";
import type { BiliMessage } from "../src/wire/bili-message.js";
import type { CompressionBlock, CompressionState, CoreMessage } from "../src/types.js";

function user(id: string, text = `user-${id} ` + "u".repeat(120)): BiliMessage {
  return { id, role: "user", contentType: "text", text } as BiliMessage;
}

function signedCall(
  id: string,
  callId: string,
  name = "run_command",
  sig = `sig-${id}`,
  rawOnly = false,
): BiliMessage {
  const m: BiliMessage = {
    id,
    role: "assistant",
    contentType: "tool-call",
    toolName: name,
    toolCallId: callId,
    text: JSON.stringify({ cmd: id }),
    rawGoogleParts: [
      {
        functionCall: { name, args: { cmd: id }, id: callId },
        thoughtSignature: sig,
      },
    ],
  };
  if (!rawOnly) m.googleThoughtSignature = sig;
  return m;
}

function unsignedCall(
  id: string,
  callId: string,
  name = "read_file",
): BiliMessage {
  return {
    id,
    role: "assistant",
    contentType: "tool-call",
    toolName: name,
    toolCallId: callId,
    text: JSON.stringify({ path: id }),
    rawGoogleParts: [{ functionCall: { name, args: { path: id }, id: callId } }],
  };
}

function toolResult(
  id: string,
  callId: string,
  name: string,
): BiliMessage {
  return {
    id,
    role: "tool",
    contentType: "tool-result",
    toolName: name,
    toolCallId: callId,
    text: `result-${id}`,
    rawGoogleParts: [
      {
        functionResponse: {
          name,
          id: callId,
          response: { output: `result-${id}` },
        },
      },
    ],
  };
}

function activeBlock(overrides: Partial<CompressionBlock>): CompressionBlock {
  return {
    blockId: "b1",
    runId: "r1",
    tier: 1,
    summary: "compressed earlier context",
    directMessageIds: [],
    effectiveMessageIds: [],
    directBlockIds: [],
    createdAt: 1000,
    compressedTokens: 1000,
    survivedCount: 0,
    generation: "young",
    active: true,
    ...overrides,
  };
}

function assertEveryModelToolTurnSigned(messages: CoreMessage[]): void {
  const contents = coreToGoogle(messages as BiliMessage[]);
  for (let i = 0; i < contents.length; i++) {
    const c = contents[i]!;
    if (c.role !== "model") continue;
    const firstFcIdx = c.parts.findIndex((p) => p.functionCall !== undefined);
    if (firstFcIdx === -1) continue;
    const hasSig = c.parts.slice(0, firstFcIdx + 1).some(
      (p) => typeof p.thoughtSignature === "string" && p.thoughtSignature.length > 0,
    );
    assert.ok(
      hasSig,
      `contents[${i}] leading functionCall [${c.parts[firstFcIdx]?.functionCall?.name}] has NO thoughtSignature`,
    );
  }
}

describe("Gemini thought_signature recovery & defense-in-depth", () => {
  it("prune rescues pre-existing persisted split block (cold-load / restart after legacy 0.1.219 fold)", () => {
    // Reproduces the exact live n239 failure shape (0644af56 / 9d6ac6bd / 18cf4ea8 / 6dc05a5d):
    // b1 folded the signed lead call (c1) and its result (r1), while leaving unsigned sibling (c2)
    // and its result (r2) outside effectiveMessageIds.
    const u0 = user("u0");
    const u1 = user("u1");
    const c1 = signedCall("c1", "call_1", "run_command", "SIG_LEAD_1");
    const c2 = unsignedCall("c2", "call_2", "read_file");
    const r1 = toolResult("r1", "call_1", "run_command");
    const r2 = toolResult("r2", "call_2", "read_file");
    const u2 = user("u2");
    const msgs: BiliMessage[] = [u0, u1, c1, c2, r1, r2, u2];

    const state: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({
          blockId: "b1",
          directMessageIds: ["u1", "c1", "r1"],
          effectiveMessageIds: ["u1", "c1", "r1"],
          startSeq: 1,
          endSeq: 4,
        }),
      ],
    };

    const pruned = prune(msgs, state);
    const ids = pruned.map((m) => m.id);
    // u1 stays folded, while the split turn [c1, c2, r1, r2] is rescued intact.
    assert.ok(!ids.includes("u1"), "non-split folded message stays folded");
    assert.ok(ids.includes("c1"), "signed lead call must be rescued");
    assert.ok(ids.includes("c2"), "unsigned sibling call stays visible");
    assert.ok(ids.includes("r1"), "signed lead call result must be rescued so stripOrphanedToolCalls keeps c1");
    assert.ok(ids.includes("r2"), "unsigned sibling result stays visible");
    assertEveryModelToolTurnSigned(pruned);
  });

  it("prune rescues turn split by ledgerSeq interval claim (startSeq..endSeq)", () => {
    const u0 = { ...user("u0"), ledgerSeq: 0 } as BiliMessage;
    const c1 = { ...signedCall("c1", "call_1", "run_command", "SIG_SEQ"), ledgerSeq: 1 } as BiliMessage;
    const c2 = { ...unsignedCall("c2", "call_2", "read_file"), ledgerSeq: 2 } as BiliMessage;
    const r1 = { ...toolResult("r1", "call_1", "run_command"), ledgerSeq: 3 } as BiliMessage;
    const r2 = { ...toolResult("r2", "call_2", "read_file"), ledgerSeq: 4 } as BiliMessage;
    const msgs = [u0, c1, c2, r1, r2];

    // Block covers seq 1..1 via positional interval while c2/r2 sit outside.
    const state: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({
          blockId: "b1",
          directMessageIds: ["some_older_reminted_id"],
          effectiveMessageIds: ["some_older_reminted_id"],
          startSeq: 1,
          endSeq: 1,
        }),
      ],
    };

    const pruned = prune(msgs, state);
    assert.ok(pruned.some((m) => m.id === "c1"), "signed anchor rescued across seq interval");
    assert.ok(pruned.some((m) => m.id === "r1"), "anchor result rescued");
    assertEveryModelToolTurnSigned(pruned);
  });

  it("prune rescues signed anchor result when only anchor result was hidden (prevents stripOrphanedToolCalls stranding)", () => {
    const u0 = user("u0");
    const c1 = signedCall("c1", "call_1", "run_command", "SIG_ONLY_R1_HIDDEN");
    const c2 = unsignedCall("c2", "call_2", "read_file");
    const r1 = toolResult("r1", "call_1", "run_command");
    const r2 = toolResult("r2", "call_2", "read_file");
    const msgs = [u0, c1, c2, r1, r2];

    const state: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({
          blockId: "b1",
          directMessageIds: ["r1"],
          effectiveMessageIds: ["r1"],
        }),
      ],
    };

    const pruned = prune(msgs, state);
    assert.ok(pruned.some((m) => m.id === "c1"), "signed anchor must not be dropped by stripOrphanedToolCalls");
    assert.ok(pruned.some((m) => m.id === "r1"), "signed anchor result must be rescued");
    assertEveryModelToolTurnSigned(pruned);
  });

  it("prune does NOT over-withdraw when entire parallel turn is covered or on #564 reverse split", () => {
    const u0 = user("u0");
    const c1 = signedCall("c1", "call_1", "run_command", "SIG_1");
    const c2 = unsignedCall("c2", "call_2", "read_file");
    const r1 = toolResult("r1", "call_1", "run_command");
    const r2 = toolResult("r2", "call_2", "read_file");
    const u1 = user("u1");
    const msgs = [u0, c1, c2, r1, r2, u1];

    // Whole turn covered -> stays folded.
    const stateWhole: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({
          directMessageIds: ["c1", "c2", "r1", "r2"],
          effectiveMessageIds: ["c1", "c2", "r1", "r2"],
        }),
      ],
    };
    const prunedWhole = prune(msgs, stateWhole);
    assert.ok(!prunedWhole.some((m) => m.id === "c1" || m.id === "c2"));

    // #564 reverse split: unsigned c2+r2 covered, signed c1+r1 visible -> stays folded.
    const stateReverse: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({
          directMessageIds: ["c2", "r2"],
          effectiveMessageIds: ["c2", "r2"],
        }),
      ],
    };
    const prunedReverse = prune(msgs, stateReverse);
    assert.ok(prunedReverse.some((m) => m.id === "c1"));
    assert.ok(!prunedReverse.some((m) => m.id === "c2"));
    assertEveryModelToolTurnSigned(prunedReverse);
  });

  it("end-to-end Google wire round-trip: parallel calls + protected-zone compress + reload actually triggers #7913 turn withdrawal and never emits unsigned functionCall", () => {
    const core = createCore();
    // preserveRecentMessages: 1 protects only the trailing sibling pair (call_d + result_d),
    // leaving Turn 2's signed lead (call_c + result_c) unprotected so compressing m00002..m00008
    // genuinely hits the #7913 split boundary!
    const config = defaultConfig(150000, {
      preserveRecentMessages: 1,
      preserveRecentTokens: 50,
      compress: { minCompressRange: 50, minSummaryLength: 10, maxSummaryLength: 20000 },
    });

    const rawBody = {
      contents: [
        { role: "user", parts: [{ text: "initial task " + "x".repeat(300) }] },
        {
          role: "model",
          parts: [
            {
              functionCall: { name: "run_command", args: { cmd: "step1" }, id: "call_a" },
              thoughtSignature: "SIG_TURN_1",
            },
            {
              functionCall: { name: "read_file", args: { path: "a.txt" }, id: "call_b" },
            },
          ],
        },
        {
          role: "user",
          parts: [
            { functionResponse: { name: "run_command", id: "call_a", response: { output: "ok1 " + "y".repeat(300) } } },
            { functionResponse: { name: "read_file", id: "call_b", response: { output: "ok2 " + "z".repeat(300) } } },
          ],
        },
        {
          role: "model",
          parts: [
            {
              functionCall: { name: "run_command", args: { cmd: "step2" }, id: "call_c" },
              thoughtSignature: "SIG_TURN_2",
            },
            {
              functionCall: { name: "read_file", args: { path: "b.txt" }, id: "call_d" },
            },
          ],
        },
        {
          role: "user",
          parts: [
            { functionResponse: { name: "run_command", id: "call_c", response: { output: "ok3 " + "w".repeat(300) } } },
            { functionResponse: { name: "read_file", id: "call_d", response: { output: "ok4 " + "v".repeat(300) } } },
          ],
        },
      ],
    };

    const { msgs } = googleToCore(rawBody);
    const turn1 = core.processTurn({
      messages: msgs,
      state: createInitialState(),
      config,
      tokenCount: 10000,
      renderTags: "text-only",
    });

    // Compress range covering turn 1 + the first half of turn 2 (straddling protected boundary).
    const refs = turn1.state.messageRefs.byRaw;
    const startRef = refs[msgs[1]!.id]!;
    const endRef = refs[msgs[msgs.length - 2]!.id]!;
    const applied = core.applyCompression({
      state: turn1.state,
      messages: msgs,
      config,
      ranges: [{ startRef, endRef, summary: "Summary of turn 1: ran step1 and read a.txt cleanly." }],
    });
    assert.equal(applied.result.errors.length, 0, `Unexpected compress errors: ${applied.result.errors.join("; ")}`);
    assert.equal(applied.result.blocksCreated, 1, "Turn 1 must actually fold into a block");
    assert.ok(
      applied.result.warnings.some((w) => /Withdrawn.*turn/i.test(w)),
      `Must genuinely trigger #7913 turn-integrity withdrawal (got warnings: ${JSON.stringify(applied.result.warnings)})`,
    );

    // Simulate reload/restart: serialize and deserialize state, then run processTurn again.
    const reloadedState = JSON.parse(JSON.stringify(applied.state)) as CompressionState;
    const turn2 = core.processTurn({
      messages: msgs,
      state: reloadedState,
      config,
      tokenCount: 5000,
      renderTags: "text-only",
    });

    // Verify Turn 1 actually folded while Turn 2's signed anchor stayed visible.
    assert.ok(!turn2.messages.some((m) => m.id === msgs[1]!.id), "Turn 1 signed call must be folded");
    assert.ok(turn2.messages.some((m) => m.id === msgs[5]!.id), "Turn 2 signed anchor must survive intact");
    assert.ok(turn2.messages.some((m) => m.id === msgs[6]!.id), "Turn 2 unsigned sibling stays visible");
    assertEveryModelToolTurnSigned(turn2.messages);
  });

  it("prune handles duplicate toolCallIds directionally (#3046) without missed rescue or healthy-session false withdrawal", () => {
    // Mode 1: Turn 1 [c1(x), r1(x)] folded; Turn 2 [c2_signed(x), c3(y), r2(x), r3(y)] split with [c2, r2] hidden.
    // Must withdraw r2 (NOT r1) so stripOrphanedToolCalls keeps c2_signed!
    const u0 = user("u0");
    const c1 = signedCall("c1", "dup:0", "run_command", "SIG_T1");
    const r1 = toolResult("r1", "dup:0", "run_command");
    const c2 = signedCall("c2", "dup:0", "run_command", "SIG_T2");
    const c3 = unsignedCall("c3", "uniq:1", "read_file");
    const r2 = toolResult("r2", "dup:0", "run_command");
    const r3 = toolResult("r3", "uniq:1", "read_file");
    const msgs = [u0, c1, r1, c2, c3, r2, r3];

    const stateSplit: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({ blockId: "b1", directMessageIds: ["c1", "r1"], effectiveMessageIds: ["c1", "r1"] }),
        activeBlock({ blockId: "b2", directMessageIds: ["c2", "r2"], effectiveMessageIds: ["c2", "r2"] }),
      ],
    };
    const prunedSplit = prune(msgs, stateSplit);
    assert.ok(!prunedSplit.some((m) => m.id === "c1" || m.id === "r1"), "Turn 1 stays folded");
    assert.ok(prunedSplit.some((m) => m.id === "c2"), "Turn 2 signed anchor rescued");
    assert.ok(prunedSplit.some((m) => m.id === "r2"), "Turn 2 paired result r2 rescued");
    assertEveryModelToolTurnSigned(prunedSplit);

    // Mode 2: Turn 1 visible; Turn 2 only r2 hidden -> must rescue r2 (not be fooled by earlier visible r1).
    const stateResultOnly: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({ blockId: "b1", directMessageIds: ["r2"], effectiveMessageIds: ["r2"] }),
      ],
    };
    const prunedResOnly = prune(msgs, stateResultOnly);
    assert.ok(prunedResOnly.some((m) => m.id === "c2"), "c2 kept when only r2 was hidden");
    assert.ok(prunedResOnly.some((m) => m.id === "r2"), "r2 rescued");
    assertEveryModelToolTurnSigned(prunedResOnly);

    // Mode 3: Healthy session — Turn 0 visible, Turn 1 cleanly folded, Turn 2 completely visible.
    // Must NOT falsely withdraw folded r1!
    const c0 = signedCall("c0", "dup:0", "run_command", "SIG_T0");
    const r0 = toolResult("r0", "dup:0", "run_command");
    const healthyMsgs = [u0, c0, r0, c1, r1, c2, c3, r2, r3];
    const stateHealthy: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({ blockId: "b1", directMessageIds: ["c1", "r1"], effectiveMessageIds: ["c1", "r1"] }),
      ],
    };
    const prunedHealthy = prune(healthyMsgs, stateHealthy);
    assert.ok(!prunedHealthy.some((m) => m.id === "c1" || m.id === "r1"), "Healthy folded Turn 1 must never leak r1");
    assertEveryModelToolTurnSigned(prunedHealthy);
  });

  it("prune rescues signed reasoning anchor when intervening hidden call has no wireIndex (prevents stripOrphanedReasoning drop)", () => {
    const u0 = user("u0");
    // No wireIndex on any message (persisted/reconstructed snapshot shape).
    const r0: BiliMessage = {
      id: "reason0",
      role: "assistant",
      contentType: "reasoning",
      text: "thinking before parallel calls",
      googleThoughtSignature: "SIG_REASON_ANCHOR",
      rawGoogleParts: [{ text: "thinking before parallel calls", thought: true, thoughtSignature: "SIG_REASON_ANCHOR" }],
    };
    const c1 = unsignedCall("c1", "call_1", "run_command");
    const c2 = unsignedCall("c2", "call_2", "read_file");
    const r1 = toolResult("r1", "call_1", "run_command");
    const r2 = toolResult("r2", "call_2", "read_file");
    const msgs = [u0, r0, c1, c2, r1, r2];

    // c1+r1 hidden between non-hidden r0 and visible c2 -> without rescue, stripOrphanedReasoning drops r0!
    const state: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({ blockId: "b1", directMessageIds: ["c1", "r1"], effectiveMessageIds: ["c1", "r1"] }),
      ],
    };
    const pruned = prune(msgs, state);
    assert.ok(pruned.some((m) => m.id === "reason0"), "signed reasoning anchor must survive stripOrphanedReasoning");
    assert.ok(pruned.some((m) => m.id === "c1"), "intervening c1 rescued to preserve reasoning adjacency");
    assertEveryModelToolTurnSigned(pruned);

    // Only r1 hidden (c1 not hidden): without isCallSurviving check in firstSurvivingCompanion,
    // stripOrphanedToolCalls would drop c1 and then stripOrphanedReasoning would drop r0!
    const stateR1Only: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({ blockId: "b1", directMessageIds: ["r1"], effectiveMessageIds: ["r1"] }),
      ],
    };
    const prunedR1Only = prune(msgs, stateR1Only);
    assert.ok(prunedR1Only.some((m) => m.id === "reason0"), "signed reasoning anchor survives when only r1 was hidden");
    assert.ok(prunedR1Only.some((m) => m.id === "c1") && prunedR1Only.some((m) => m.id === "r1"), "c1+r1 rescued intact");
    assertEveryModelToolTurnSigned(prunedR1Only);
  });

  it("hideConsumedCompressCalls keeps rawGoogleParts-only signature anchor and handles preceding hidden compress call", () => {
    const state: CompressionState = {
      ...createInitialState(),
      blocks: [
        activeBlock({ blockId: "b1", compressCallId: "cc_1", active: false, startRef: "m1", endRef: "m2" }),
        activeBlock({ blockId: "b2", compressCallId: "cc_2", active: false, startRef: "m3", endRef: "m4" }),
      ],
    };

    const cc1: BiliMessage = {
      id: "mc1",
      role: "assistant",
      contentType: "tool-call",
      toolName: "compress",
      toolCallId: "cc_1",
      text: JSON.stringify({ content: [{ startId: "m1", endId: "m2", summary: "s1" }] }),
      rawGoogleParts: [{ functionCall: { name: "compress", args: {}, id: "cc_1" } }],
    };
    // Signed ONLY via rawGoogleParts (no googleThoughtSignature sidecar)
    const cc2 = signedCall("mc2", "cc_2", "compress", "RAW_ONLY_SIG", true);
    cc2.text = JSON.stringify({ content: [{ startId: "m3", endId: "m4", summary: "s2" }] });
    const work = unsignedCall("mc3", "wk_1", "read_file");
    const r1 = toolResult("mr1", "cc_1", "compress");
    const r2 = toolResult("mr2", "cc_2", "compress");
    const r3 = toolResult("mr3", "wk_1", "read_file");

    const out = hideConsumedCompressCalls(state, [user("u0"), cc1, cc2, work, r1, r2, r3]);
    assert.ok(!out.messages.some((m) => m.id === "mc1"), "unsigned leading hidden compress call hides");
    assert.ok(out.messages.some((m) => m.id === "mc2"), "rawGoogleParts-signed compress call kept as anchor");
    assert.ok(out.messages.some((m) => m.id === "mc3"), "surviving work call stays visible");
    assertEveryModelToolTurnSigned(out.messages);

    // When ALL calls in the burst are hidden (no surviving sibling), both hide cleanly.
    const outAllHidden = hideConsumedCompressCalls(state, [user("u0"), cc2, cc1, r2, r1]);
    assert.ok(!outAllHidden.messages.some((m) => m.id === "mc1" || m.id === "mc2"));
  });

  it("hideAbsorbedMessages never drops a signed lead call while an unsigned sibling survives", () => {
    const u0 = user("u0");
    const c1 = signedCall("c1", "call_1", "run_command", "SIG_ABSORB");
    const c2 = unsignedCall("c2", "call_2", "read_file");
    const r1 = toolResult("r1", "call_1", "run_command");
    const r2 = toolResult("r2", "call_2", "read_file");
    const state: CompressionState = {
      ...createInitialState(),
      absorbed: [
        {
          toolCallId: "call_1",
          callMessageId: "c1",
          resultMessageId: "r1",
          summary: "absorbed",
          tokensReclaimed: 5000,
          createdAt: 1000,
        },
      ],
    };
    const out = hideAbsorbedMessages([u0, c1, c2, r1, r2], state);
    assert.ok(out.some((m) => m.id === "c1"), "signed lead call preserved when sibling survives");
    assert.ok(out.some((m) => m.id === "r1"), "signed lead result preserved");
    assertEveryModelToolTurnSigned(out);

    // Negative control: absorbing the entire turn (both calls+results) hides cleanly.
    const stateAll: CompressionState = {
      ...createInitialState(),
      absorbed: [
        { toolCallId: "call_1", callMessageId: "c1", resultMessageId: "r1", summary: "a1", tokensReclaimed: 5000, createdAt: 1000 },
        { toolCallId: "call_2", callMessageId: "c2", resultMessageId: "r2", summary: "a2", tokensReclaimed: 5000, createdAt: 1000 },
      ],
    };
    const outAll = hideAbsorbedMessages([u0, c1, c2, r1, r2], stateAll);
    assert.ok(!outAll.some((m) => m.id === "c1" || m.id === "c2"), "all-absorbed turn hides cleanly");
  });

  it("truncateLargeToolOutputs skips Gemini-signed assistant text while truncating unsigned assistant text (KDD#10)", () => {
    const u0 = user("u0");
    const signedText: BiliMessage = {
      id: "asst_signed",
      role: "assistant",
      contentType: "text",
      text: "A".repeat(20000),
      rawGoogleParts: [{ text: "A".repeat(20000), thoughtSignature: "SIG_TEXT_RAW_ONLY" }],
    };
    const unsignedText: BiliMessage = {
      id: "asst_unsigned",
      role: "assistant",
      contentType: "text",
      text: "B".repeat(20000),
    };
    const uTail = user("uTail");
    const config = defaultConfig(10000, {
      preserveRecentMessages: 1,
      preserveRecentTokens: 10,
      truncate: { enabled: true, threshold: 0.5, minOutputTokens: 100, keepPrefixChars: 100, keepSuffixChars: 100 },
    });
    const res = truncateLargeToolOutputs(
      [u0, signedText, unsignedText, uTail],
      9800,
      config,
      (t) => Math.ceil(t.length / 4),
      { includeTextMessages: true, protectRecentMessages: 1, minOutputTokens: 100, keepPrefixChars: 100, keepSuffixChars: 100 },
    );
    const outSigned = res.messages.find((m) => m.id === "asst_signed") as BiliMessage | undefined;
    const outUnsigned = res.messages.find((m) => m.id === "asst_unsigned") as BiliMessage | undefined;
    assert.ok(outSigned && outUnsigned);
    assert.equal(outSigned.text.length, 20000, "signed assistant text must never be mutated/truncated");
    assert.ok(outUnsigned.text.length < 20000, "unsigned assistant text still truncates (non-vacuous)");
  });
});
