import type { CoreMessage } from "./types.js";

function isAssistantAct(msg: CoreMessage): boolean {
  return (
    msg.role === "assistant" &&
    (msg.contentType === "text" || msg.contentType === "tool-call")
  );
}

/** Wire-sidecar fields carrying a Gemini thought signature outside
 *  msg.contentType (the `googleThoughtSignature` sidecar, or a
 *  rawGoogleParts part with a non-empty `thoughtSignature`). Typed
 *  structurally rather than as BiliMessage because core modules must not
 *  import from src/wire/. */
interface GoogleSignatureSidecar {
  googleThoughtSignature?: string;
  rawGoogleParts?: unknown[];
}

function asObj(v: unknown): Record<string, unknown> | undefined {
  return typeof v === "object" && v !== null
    ? (v as Record<string, unknown>)
    : undefined;
}

/** True when a core message carries a Gemini thought signature (via the
 *  `googleThoughtSignature` sidecar or any `rawGoogleParts[].thoughtSignature`).
 *  Gemini attaches the turn's signature to ONE part of a parallel-functionCall
 *  burst (the first functionCall, or a preceding assistant text/opaque part);
 *  unsigned sibling calls are only replayable while that signed anchor stays
 *  visible — folding or hiding the anchor while a sibling call survives 400s
 *  the rebuilt request (#7913), so the anchor rides the integrity gate like a
 *  reasoning run. */
export function hasGoogleThoughtSignature(msg: CoreMessage): boolean {
  const m = msg as CoreMessage & GoogleSignatureSidecar;
  if (
    typeof m.googleThoughtSignature === "string" &&
    m.googleThoughtSignature.length > 0
  ) {
    return true;
  }
  if (Array.isArray(m.rawGoogleParts)) {
    for (const p of m.rawGoogleParts) {
      const part = asObj(p);
      if (
        part &&
        typeof part.thoughtSignature === "string" &&
        part.thoughtSignature.length > 0
      ) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Atomic turn groups for compression integrity (#684).
 *
 * A turn is a reasoning run, the assistant text/tool-call burst that follows
 * it, and every tool-result paired (by toolCallId) to the burst's calls.
 * Strict-echo thinking providers (DeepSeek: "The `reasoning_content` in the
 * thinking mode must be passed back to the API") reject a rebuilt request
 * whose assistant tool-call turn survives without its reasoning, and every
 * OpenAI-wire provider rejects a result whose call is gone. Turns are
 * therefore atomic for folding: all members fold together, or none do.
 *
 * Grouping is adjacency-based, mirroring {@link adjustBoundariesForReasoningPairs}:
 * a reasoning run pairs with the assistant burst immediately following it.
 * Bursts without a preceding reasoning run still group with their sibling
 * calls and results. Messages belonging to no turn (user messages, system,
 * orphan reasoning, summaries) get no group — they carry no pairing
 * constraint. Groups are disjoint.
 *
 * @returns disjoint member-id arrays; a message appears in at most one group.
 */
export function computeTurnGroups(messages: CoreMessage[]): string[][] {
  const resultIdByCallId = new Map<string, string>();
  for (const msg of messages) {
    if (
      msg.contentType === "tool-result" &&
      typeof msg.toolCallId === "string" &&
      msg.id
    ) {
      if (!resultIdByCallId.has(msg.toolCallId))
        resultIdByCallId.set(msg.toolCallId, msg.id);
    }
  }

  const grouped = new Set<string>();
  const groups: string[][] = [];
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]!;
    if (!msg.id || grouped.has(msg.id)) continue;
    if (!(msg.contentType === "reasoning" || isAssistantAct(msg))) continue;

    let reasoningStart = i;
    if (msg.contentType === "reasoning") {
      while (
        reasoningStart > 0 &&
        messages[reasoningStart - 1]!.contentType === "reasoning"
      ) {
        reasoningStart--;
      }
    } else {
      let s = i;
      while (s > 0 && isAssistantAct(messages[s - 1]!)) s--;
      reasoningStart = s;
      while (
        reasoningStart > 0 &&
        messages[reasoningStart - 1]!.contentType === "reasoning"
      ) {
        reasoningStart--;
      }
    }
    const burstStart = (() => {
      let s = reasoningStart;
      while (s < messages.length && messages[s]!.contentType === "reasoning")
        s++;
      return s;
    })();
    if (
      burstStart >= messages.length ||
      !isAssistantAct(messages[burstStart]!)
    ) {
      // Orphan reasoning run (no companion burst): no pairing constraint.
      continue;
    }
    let burstEnd = burstStart;
    while (
      burstEnd + 1 < messages.length &&
      isAssistantAct(messages[burstEnd + 1]!)
    ) {
      burstEnd++;
    }

    const members = new Set<string>();
    for (let k = reasoningStart; k <= burstEnd; k++) {
      const m = messages[k]!;
      if (!m.id) continue;
      members.add(m.id);
      if (
        m.role === "assistant" &&
        m.contentType === "tool-call" &&
        typeof m.toolCallId === "string"
      ) {
        const rid = resultIdByCallId.get(m.toolCallId);
        if (rid) members.add(rid);
      }
    }
    for (const id of members) grouped.add(id);
    groups.push([...members]);
  }
  return groups;
}

/** Which folded ids the rebuild cannot keep folded, and how many turns and
 *  call/result pairs that covers. */
export interface IntegrityWithdrawals {
  withdrawn: Set<string>;
  splitTurnCount: number;
  splitPairCount: number;
}

/** Precomputed per-MESSAGE inputs of {@link computeIntegrityWithdrawals} (#5337
 *  option A): everything that depends only on `messages`, not on `foldedIds`,
 *  is an O(n) pass repeated for every screened unit — hoisting it to one
 *  build-per-turn cuts the dominant term of the O(n²) recommend screening.
 *  Build via {@link buildIntegrityPre}; omit the parameter to compute inline
 *  (single-call paths keep the legacy behavior). */
export interface IntegrityPre {
  /** Ids that must not fold while a tool-call of the same turn stays
   *  visible: the turn's reasoning run(s), plus any assistant core carrying
   *  a Gemini thought signature — the signed anchor of a
   *  parallel-functionCall burst (#7913). */
  reasoningIds: Set<string>;
  callIds: Set<string>;
  /** The tool-call messages themselves (id present) — the fixed-point pair
   *  loop iterates these instead of re-scanning ALL messages per pass. */
  callMessages: CoreMessage[];
  callIdByMessageId: Map<string, string>;
  resultIdByCallId: Map<string, string>;
  groups: string[][];
}

/** One-pass build of {@link IntegrityPre} for a message array. */
export function buildIntegrityPre(messages: CoreMessage[]): IntegrityPre {
  const reasoningIds = new Set<string>();
  const callIds = new Set<string>();
  const callMessages: CoreMessage[] = [];
  const callIdByMessageId = new Map<string, string>();
  const resultIdByCallId = new Map<string, string>();
  for (const m of messages) {
    if (!m.id) continue;
    if (m.contentType === "reasoning") reasoningIds.add(m.id);
    else if (m.role === "assistant" && hasGoogleThoughtSignature(m))
      reasoningIds.add(m.id);
    if (m.role === "assistant" && m.contentType === "tool-call") {
      callIds.add(m.id);
      callMessages.push(m);
      if (typeof m.toolCallId === "string") {
        callIdByMessageId.set(m.id, m.toolCallId);
      }
    }
    if (m.contentType === "tool-result" && typeof m.toolCallId === "string") {
      if (!resultIdByCallId.has(m.toolCallId)) {
        resultIdByCallId.set(m.toolCallId, m.id);
      }
    }
  }
  return {
    reasoningIds,
    callIds,
    callMessages,
    callIdByMessageId,
    resultIdByCallId,
    groups: computeTurnGroups(messages),
  };
}

/**
 * Fold-integrity gate (#684): given the ids a fold removes from the visible
 * stream, return the ids that must stay visible instead.
 *
 *   - INV1 — a kept assistant tool-call must keep its reasoning run — and,
 *     on the Gemini wire, the turn's thought-signature anchor (the one
 *     signed part of a parallel-functionCall burst, #7913), so a turn whose
 *     anchor folds while a call of the same turn stays visible is withdrawn
 *     wholesale (all members stay visible).
 *   - INV2 — a tool-call and its tool-result are one exchange: a pair the fold
 *     would split is withdrawn together.
 *
 * The two invariants feed each other. Withdrawing a call for INV2 leaves a turn
 * whose reasoning still folds while its call now stays visible — exactly the
 * INV1 split — and withdrawing a turn for INV1 can strand a result whose call
 * survived outside the turn. One pass in a fixed order misses both, so the gate
 * repeats until nothing changes; a turn or pair is acted on once and reported
 * once.
 *
 * The reverse direction stays allowed (#564): reasoning and text may stay
 * visible while the call and its result fold, since that leaves a valid stream.
 *
 * Coverage is not "kept". An id in `invisibleIds` is already hidden by an
 * active block: it neither counts as folding nor as kept-visible. A covered
 * tool-call therefore cannot strand its turn's reasoning — without this, a
 * #564 reverse split (call+result inside an existing block, reasoning+text
 * visible) withdraws the stranded pair wholesale FOREVER: they leave no gap a
 * range can span, so every later fold reclaims only everything else and the
 * residue grows monotonically until nothing left is big enough to fold
 * (billion-context#5531). Omit the parameter for the legacy model where
 * everything not folded reads as visible.
 */
export function computeIntegrityWithdrawals(
  messages: CoreMessage[],
  foldedIds: ReadonlySet<string>,
  pre?: IntegrityPre,
  invisibleIds?: ReadonlySet<string>,
): IntegrityWithdrawals {
  const remaining = new Set(foldedIds);
  const withdrawn = new Set<string>();
  const handledTurns = new Set<number>();
  const handledPairs = new Set<string>();

  const built = pre ?? buildIntegrityPre(messages);
  const reasoningIds = built.reasoningIds;
  const callIds = built.callIds;
  const callIdByMessageId = built.callIdByMessageId;
  const resultIdByCallId = built.resultIdByCallId;
  const groups = built.groups;
  let changed = true;
  while (changed) {
    changed = false;

    for (let g = 0; g < groups.length; g++) {
      if (handledTurns.has(g)) continue;
      const group = groups[g]!;
      const foldHasReasoning = group.some(
        (id) => remaining.has(id) && reasoningIds.has(id),
      );
      if (!foldHasReasoning) continue;
      const keptHasCall = group.some(
        (id) =>
          !remaining.has(id) &&
          callIds.has(id) &&
          !invisibleIds?.has(id),
      );
      if (!keptHasCall) continue;
      handledTurns.add(g);
      for (const id of group) {
        remaining.delete(id);
        withdrawn.add(id);
      }
      changed = true;
    }

    for (const m of built.callMessages) {
      const callId = callIdByMessageId.get(m.id);
      if (callId === undefined || handledPairs.has(callId)) continue;
      const resultId = resultIdByCallId.get(callId);
      if (resultId === undefined) continue;
      if (remaining.has(m.id) === remaining.has(resultId)) continue;
      handledPairs.add(callId);
      remaining.delete(m.id);
      remaining.delete(resultId);
      withdrawn.add(m.id);
      withdrawn.add(resultId);
      changed = true;
    }
  }

  return {
    withdrawn,
    splitTurnCount: handledTurns.size,
    splitPairCount: handledPairs.size,
  };
}

/**
 * Render-time defense-in-depth for Gemini thought-signature anchors in `prune()`.
 *
 * Pre-existing persisted blocks (e.g. folded before #7913 was fixed, or split
 * across a restart/seq-interval boundary) may hide:
 *   1. a turn's signed anchor while leaving an unsigned sibling tool-call visible,
 *   2. a signed tool-call anchor's paired tool-result (causing stripOrphanedToolCalls
 *      to drop the signed anchor while a sibling call stays visible), or
 *   3. an intervening non-reasoning message between a non-hidden signed reasoning
 *      anchor and its first surviving companion when wireIndex is absent (causing
 *      stripOrphanedReasoning to drop the signed reasoning anchor).
 *
 * Returning the indices of those split turns' members lets `prune()` exempt them
 * from hiding so the entire turn stays intact (anchor + sibling calls + paired
 * results) instead of emitting an unsigned `functionCall` that Gemini rejects
 * with HTTP 400.
 *
 * Uses directional tool-call/result pairing (#3046: a call at index `c` pairs
 * with results after `c` before any later call reusing the same `toolCallId`)
 * so duplicate `toolCallId`s across turns never mis-pair or leak folded rows.
 *
 * Fast-paths to an empty set whenever no assistant message carries a Gemini
 * thought signature, keeping non-Gemini views and healthy sessions byte-identical.
 */
export function computeGoogleSignatureWithdrawals(
  messages: CoreMessage[],
  hiddenIndices: ReadonlySet<number>,
  isCompressTool: (toolName: string) => boolean = (name) => name === "compress",
): Set<number> {
  if (hiddenIndices.size === 0) return new Set();

  const sigAnchorIndices = new Set<number>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (m.role === "assistant" && hasGoogleThoughtSignature(m)) {
      sigAnchorIndices.add(i);
    }
  }
  if (sigAnchorIndices.size === 0) return new Set();

  // #3046 directional pairing: map each tool-call index -> paired tool-result
  // indices strictly after it (before any subsequent tool-call reusing the same
  // toolCallId).
  const resultsByCallIndex = new Map<number, number[]>();
  const latestCallByToolCallId = new Map<string, number>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (
      m.role === "assistant" &&
      m.contentType === "tool-call" &&
      typeof m.toolCallId === "string"
    ) {
      latestCallByToolCallId.set(m.toolCallId, i);
      resultsByCallIndex.set(i, []);
    } else if (
      m.contentType === "tool-result" &&
      typeof m.toolCallId === "string"
    ) {
      const callIdx = latestCallByToolCallId.get(m.toolCallId);
      if (callIdx !== undefined) {
        resultsByCallIndex.get(callIdx)!.push(i);
      }
    }
  }

  // Build index-based turn groups mirroring computeTurnGroups adjacency.
  type IndexTurnGroup = {
    assistantIndices: number[];
    callIndices: number[];
    anchorIndices: number[];
    allIndices: number[];
  };
  const visited = new Set<number>();
  const groups: IndexTurnGroup[] = [];
  for (let i = 0; i < messages.length; i++) {
    if (visited.has(i)) continue;
    const msg = messages[i]!;
    if (!(msg.contentType === "reasoning" || isAssistantAct(msg))) continue;

    let reasoningStart = i;
    if (msg.contentType === "reasoning") {
      while (
        reasoningStart > 0 &&
        messages[reasoningStart - 1]!.contentType === "reasoning"
      ) {
        reasoningStart--;
      }
    } else {
      let s = i;
      while (s > 0 && isAssistantAct(messages[s - 1]!)) s--;
      reasoningStart = s;
      while (
        reasoningStart > 0 &&
        messages[reasoningStart - 1]!.contentType === "reasoning"
      ) {
        reasoningStart--;
      }
    }
    let burstStart = reasoningStart;
    while (
      burstStart < messages.length &&
      messages[burstStart]!.contentType === "reasoning"
    ) {
      burstStart++;
    }
    if (burstStart >= messages.length || !isAssistantAct(messages[burstStart]!)) {
      continue;
    }
    let burstEnd = burstStart;
    while (
      burstEnd + 1 < messages.length &&
      isAssistantAct(messages[burstEnd + 1]!)
    ) {
      burstEnd++;
    }

    const assistantIndices: number[] = [];
    const callIndices: number[] = [];
    const anchorIndices: number[] = [];
    const memberSet = new Set<number>();
    for (let k = reasoningStart; k <= burstEnd; k++) {
      const m = messages[k]!;
      assistantIndices.push(k);
      memberSet.add(k);
      if (sigAnchorIndices.has(k)) anchorIndices.push(k);
      if (m.role === "assistant" && m.contentType === "tool-call") {
        callIndices.push(k);
        const rIdxs = resultsByCallIndex.get(k);
        if (rIdxs) {
          for (const rIdx of rIdxs) memberSet.add(rIdx);
        }
      }
    }
    for (const idx of memberSet) visited.add(idx);
    if (anchorIndices.length > 0 && callIndices.length > 0) {
      groups.push({
        assistantIndices,
        callIndices,
        anchorIndices,
        allIndices: [...memberSet],
      });
    }
  }

  const wireIndexOf = (m: CoreMessage): number | undefined =>
    (m as { wireIndex?: number }).wireIndex;

  // Mirrors hasPrePruneReasoningGap in prune.ts: true when stripOrphanedReasoning
  // would drop the reasoning core at `ri` given first surviving companion `ci`.
  const reasoningGapDropsAnchor = (ri: number, ci: number): boolean => {
    const rWire = wireIndexOf(messages[ri]!);
    const cWire = wireIndexOf(messages[ci]!);
    const sameWire =
      rWire !== undefined && cWire !== undefined && rWire === cWire;
    for (let p = ri + 1; p < ci; p++) {
      const mid = messages[p]!;
      if (mid.contentType === "reasoning") {
        const mWire = wireIndexOf(mid);
        if (sameWire && mWire !== undefined && mWire !== rWire) return true;
        continue;
      }
      if (sameWire && mid.role === "assistant" && wireIndexOf(mid) === rWire) {
        continue;
      }
      return true;
    }
    return false;
  };

  // Also track all tool-result indices by toolCallId so isCallSurviving mirrors
  // stripOrphanedToolCalls (#3046 any-later-result precedence) exactly.
  const allResultsByToolCallId = new Map<string, number[]>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (m.contentType === "tool-result" && typeof m.toolCallId === "string") {
      let list = allResultsByToolCallId.get(m.toolCallId);
      if (!list) {
        list = [];
        allResultsByToolCallId.set(m.toolCallId, list);
      }
      list.push(i);
    }
  }

  const remaining = new Set(hiddenIndices);
  const withdrawn = new Set<number>();
  const handledTurns = new Set<number>();

  // Mirrors stripOrphanedToolCalls in prune.ts: a non-hidden tool-call at `ci`
  // survives iff it is a compress call, lacks a toolCallId, or has at least one
  // non-hidden tool-result with the same toolCallId strictly after `ci`.
  const isCallSurviving = (ci: number): boolean => {
    if (remaining.has(ci)) return false;
    const call = messages[ci]!;
    if (typeof call.toolName === "string" && isCompressTool(call.toolName)) {
      return true;
    }
    if (typeof call.toolCallId !== "string") return true;
    const laterResults = allResultsByToolCallId.get(call.toolCallId);
    if (!laterResults) return false;
    return laterResults.some((rIdx) => rIdx > ci && !remaining.has(rIdx));
  };

  let changed = true;
  while (changed) {
    changed = false;
    for (let g = 0; g < groups.length; g++) {
      if (handledTurns.has(g)) continue;
      const group = groups[g]!;

      // Does this turn have at least one tool-call that would survive prune?
      const hasSurvivingCall = group.callIndices.some(isCallSurviving);
      if (!hasSurvivingCall) continue;

      // First surviving non-reasoning assistant companion (accounting for
      // stripOrphanedToolCalls so a soon-to-be-stripped call never masks a
      // reasoning gap into stripOrphanedReasoning).
      const firstSurvivingCompanion = group.assistantIndices.find((ai) => {
        if (remaining.has(ai)) return false;
        const m = messages[ai]!;
        if (!isAssistantAct(m)) return false;
        return m.contentType === "tool-call" ? isCallSurviving(ai) : true;
      });

      // Would ANY signed anchor of this turn be lost — hidden directly,
      // stripped by stripOrphanedToolCalls because all its paired results are
      // hidden, or stripped by stripOrphanedReasoning because an intervening
      // hidden/stripped message creates a gap without matching wireIndex?
      const anchorLost = group.anchorIndices.some((ai) => {
        if (remaining.has(ai)) return true;
        const anchor = messages[ai]!;
        if (anchor.contentType === "tool-call") {
          if (typeof anchor.toolCallId !== "string") return false;
          const rIdxs = resultsByCallIndex.get(ai) ?? [];
          return rIdxs.length > 0 && rIdxs.every((rIdx) => remaining.has(rIdx));
        }
        if (anchor.contentType === "reasoning") {
          if (firstSurvivingCompanion === undefined) return true;
          return reasoningGapDropsAnchor(ai, firstSurvivingCompanion);
        }
        return false;
      });
      if (!anchorLost) continue;

      handledTurns.add(g);
      for (const idx of group.allIndices) {
        if (remaining.delete(idx)) {
          withdrawn.add(idx);
        }
      }
      changed = true;
    }
  }

  return withdrawn;
}
