import type { CoreMessage } from "acp-kernel";
import { coreToGoogle, normalizeGoogleUserPartOrder, type BiliMessage, type GoogleContent, type GooglePart } from "acp-kernel/wire";
import { getStore } from "../persist.js";
import type { Session } from "../session.js";

type GoogleWireInjectionKind = "nudge" | "sysNotes";

export interface GoogleWireInjectionEntry {
    /** Stable CoreMessage.id of the trailing message in the user run when created. */
    anchorId: string;
    /** Injection category. */
    kind: GoogleWireInjectionKind;
    /** Exact wire text replayed verbatim on subsequent turns. */
    text: string;
    /** Monotonic commit sequence for deterministic ordering and concurrency-safe pruning. */
    committedSeq: number;
    /**
     * For kind === "nudge": session.state.nextRunId when this nudge was injected.
     * Any real compress or in-place refold increments nextRunId; once it advances,
     * older nudges continue replaying for prefix-cache fidelity without suppressing
     * a new low-water routine T1 nudge.
     */
    foldEpoch?: number;
}

export interface GoogleWireInjectionState {
    /** Monotonic generation counter; incremented on compaction / rebase reset, never resets to 0. */
    epoch: number;
    /** Monotonic commit sequence high-water mark; never resets to 0. */
    nextSeq: number;
    /** Live entries sorted strictly ascending by committedSeq; length <= MAX_GOOGLE_WIRE_INJECTIONS. */
    entries: GoogleWireInjectionEntry[];
}

export interface GoogleWirePendingInjection {
    anchorId: string;
    kind: GoogleWireInjectionKind;
    text: string;
    foldEpoch?: number;
}

export interface GoogleWireEphemeralTailItem {
    kind: GoogleWireInjectionKind;
    text: string;
}

interface GoogleWireCommitResult {
    committed: boolean;
    droppedPending: GoogleWireEphemeralTailItem[];
}

export interface GoogleWireCommitPlan {
    /** Snapshot of state.epoch taken after post-compaction hooks; commit aborts on mismatch. */
    baseEpoch: number;
    /** Snapshot of state.nextSeq taken after post-compaction hooks; pruning only touches seq <= baseSeq. */
    baseSeq: number;
    /** Set of live CoreMessage.ids present in this turn's finalCores. */
    liveCoreIds: Set<string>;
    /** Optional wireIndex order map for live user CoreMessage.ids (mirrors replay monotonicity). */
    liveCoreWireIndex?: ReadonlyMap<string, number>;
    /** Active sysNotes returned by reconcileSystemAnchor this turn (multiset-preserving). */
    activeSysNotes: readonly string[];
    /** New injections added this turn, awaiting upstream 2xx commit. */
    pending: GoogleWirePendingInjection[];
}

interface GoogleContentAnchor {
    wireIndex: number;
    role: "user" | "model";
    coreIds: string[];
    tailCoreId: string;
}

export interface GoogleReplayedInjectionProvenance {
    /** 0-based index into the outbound Google contents[] array. */
    wireIndex: number;
    /** Exact replayed text. */
    text: string;
    kind: GoogleWireInjectionKind;
    /** For kind === "nudge": foldEpoch of the committed entry when replayed. */
    foldEpoch?: number;
}

const GOOGLE_WIRE_INJECTIONS_EXT_KEY = "google:wire_injections";
export const MAX_GOOGLE_WIRE_INJECTIONS = 32;
const MAX_ENTRY_TEXT_CHARS = 16384;

function emptyState(): GoogleWireInjectionState {
    return { epoch: 0, nextSeq: 0, entries: [] };
}

function parseEntry(raw: unknown): GoogleWireInjectionEntry | null {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const obj = raw as Record<string, unknown>;
    const anchorId = typeof obj.anchorId === "string" && obj.anchorId.length > 0 ? obj.anchorId : null;
    const kind: GoogleWireInjectionKind | null =
        obj.kind === "nudge" || obj.kind === "sysNotes" ? obj.kind : null;
    const text = typeof obj.text === "string" && obj.text.length > 0 && obj.text.length <= MAX_ENTRY_TEXT_CHARS
        ? obj.text
        : null;
    const committedSeq =
        typeof obj.committedSeq === "number" && Number.isInteger(obj.committedSeq) && obj.committedSeq > 0
            ? obj.committedSeq
            : null;
    if (!anchorId || !kind || !text || committedSeq === null) return null;
    const foldEpoch =
        typeof obj.foldEpoch === "number" && Number.isInteger(obj.foldEpoch) && obj.foldEpoch >= 0
            ? obj.foldEpoch
            : undefined;
    return foldEpoch !== undefined
        ? { anchorId, kind, text, committedSeq, foldEpoch }
        : { anchorId, kind, text, committedSeq };
}

function parsePersistedState(raw: unknown): GoogleWireInjectionState {
    let parsed: unknown = raw;
    if (typeof parsed === "string") {
        try {
            parsed = JSON.parse(parsed);
        } catch {
            return emptyState();
        }
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return emptyState();
    const obj = parsed as Record<string, unknown>;
    const epoch =
        typeof obj.epoch === "number" && Number.isInteger(obj.epoch) && obj.epoch >= 0
            ? obj.epoch
            : 0;
    let nextSeq =
        typeof obj.nextSeq === "number" && Number.isInteger(obj.nextSeq) && obj.nextSeq >= 0
            ? obj.nextSeq
            : 0;
    const rawEntries = Array.isArray(obj.entries) ? obj.entries : [];
    const entries: GoogleWireInjectionEntry[] = [];
    for (const item of rawEntries) {
        const valid = parseEntry(item);
        if (!valid) continue;
        entries.push(valid);
        if (valid.committedSeq > nextSeq) nextSeq = valid.committedSeq;
    }
    entries.sort((a, b) => a.committedSeq - b.committedSeq);
    if (entries.length > MAX_GOOGLE_WIRE_INJECTIONS) {
        entries.length = MAX_GOOGLE_WIRE_INJECTIONS;
    }
    return { epoch, nextSeq, entries };
}

function persistState(session: Session, state: GoogleWireInjectionState): void {
    try {
        const store = getStore();
        if (!store || (typeof store.replicasAvailable === "function" && !store.replicasAvailable())) return;
        store.setSessionExt(session.id, GOOGLE_WIRE_INJECTIONS_EXT_KEY, state);
    } catch {
        // Best-effort persistence: in-memory transient ledger stays authoritative for this process.
    }
}

export function readGoogleWireInjections(session: Session): GoogleWireInjectionState {
    const cached = session.transient?.googleWireInjections;
    if (cached) return cached;
    let loaded = emptyState();
    try {
        const store = getStore();
        if (store && (typeof store.replicasAvailable !== "function" || store.replicasAvailable())) {
            const raw = store.getSessionExt(session.id, GOOGLE_WIRE_INJECTIONS_EXT_KEY);
            if (raw !== undefined && raw !== null) {
                loaded = parsePersistedState(raw);
            }
        }
    } catch {
        loaded = emptyState();
    }
    (session.transient ??= {}).googleWireInjections = loaded;
    return loaded;
}

export function snapshotGoogleWireInjections(session: Session): readonly GoogleWireInjectionEntry[] {
    const cur = readGoogleWireInjections(session);
    return cur.entries.map((e) => ({ ...e }));
}

export function resetGoogleWireInjections(session: Session): GoogleWireInjectionState {
    const cur = readGoogleWireInjections(session);
    const nextState: GoogleWireInjectionState = {
        epoch: cur.epoch + 1,
        nextSeq: cur.nextSeq,
        entries: [],
    };
    (session.transient ??= {}).googleWireInjections = nextState;
    persistState(session, nextState);
    return nextState;
}

function entriesEqual(a: readonly GoogleWireInjectionEntry[], b: readonly GoogleWireInjectionEntry[]): boolean {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        const x = a[i]!;
        const y = b[i]!;
        if (
            x.anchorId !== y.anchorId ||
            x.kind !== y.kind ||
            x.text !== y.text ||
            x.committedSeq !== y.committedSeq ||
            x.foldEpoch !== y.foldEpoch
        ) {
            return false;
        }
    }
    return true;
}

export function commitGoogleWireInjections(
    session: Session,
    plan: GoogleWireCommitPlan,
    log?: (level: string, msg: string) => void,
): GoogleWireCommitResult {
    const cur = readGoogleWireInjections(session);
    if (cur.epoch !== plan.baseEpoch) return { committed: false, droppedPending: [] };

    const activeSys = plan.activeSysNotes.filter((t) => Boolean(t));
    const sortedCur = cur.entries.slice().sort((a, b) => a.committedSeq - b.committedSeq);
    const nextEntries: GoogleWireInjectionEntry[] = [];
    let sysCursor = 0;
    let sysPrefixBroken = false;
    let concurrentSysConflict = false;
    let lastSysWireIndex = -1;

    for (const e of sortedCur) {
        if (e.committedSeq > plan.baseSeq) {
            nextEntries.push(e);
            if (e.kind === "sysNotes") {
                const wi = plan.liveCoreWireIndex?.get(e.anchorId);
                const orderOk = !plan.liveCoreWireIndex || (wi !== undefined && wi >= lastSysWireIndex);
                if (!sysPrefixBroken && sysCursor < activeSys.length && e.text === activeSys[sysCursor] && orderOk) {
                    sysCursor += 1;
                    if (wi !== undefined) lastSysWireIndex = wi;
                } else {
                    sysPrefixBroken = true;
                    concurrentSysConflict = true;
                }
            }
            continue;
        }
        if (!plan.liveCoreIds.has(e.anchorId)) {
            if (e.kind === "sysNotes") {
                // Earlier sysNote anchor was folded/dropped; prune any later
                // sysNotes too so incremental diffs are never replayed out of
                // order, and let plan.pending re-anchor the ordered suffix.
                sysPrefixBroken = true;
            }
            continue;
        }
        if (e.kind === "sysNotes") {
            const wi = plan.liveCoreWireIndex?.get(e.anchorId);
            const orderOk = !plan.liveCoreWireIndex || (wi !== undefined && wi >= lastSysWireIndex);
            if (sysPrefixBroken || sysCursor >= activeSys.length || e.text !== activeSys[sysCursor] || !orderOk) {
                sysPrefixBroken = true;
                continue;
            }
            sysCursor += 1;
            if (wi !== undefined) lastSysWireIndex = wi;
        }
        nextEntries.push(e);
    }

    let nextSeq = cur.nextSeq;
    let overflowWarned = false;
    let pendingSysCursor = sysCursor;
    let sysCommitHalted = concurrentSysConflict;
    const droppedPending: GoogleWireEphemeralTailItem[] = [];

    for (const p of plan.pending) {
        if (!p.anchorId || !p.text) continue;
        if (p.kind === "sysNotes") {
            // Only accept pending sysNotes that extend the canonical activeSys
            // prefix in order; entries already covered by a concurrent commit
            // are skipped idempotently (not dropped).
            if (pendingSysCursor >= activeSys.length || p.text !== activeSys[pendingSysCursor]) {
                continue;
            }
            pendingSysCursor += 1;
            if (sysCommitHalted) {
                // An earlier sysNote in this batch was rejected (cap/oversize);
                // keep the remaining suffix out of the ledger too so the ledger
                // stays a contiguous prefix of activeSys, and hand the whole
                // suffix back to Round-2 ephemeral tail.
                droppedPending.push({ kind: "sysNotes", text: p.text });
                continue;
            }
            const pwi = plan.liveCoreWireIndex?.get(p.anchorId);
            if (plan.liveCoreWireIndex && (pwi === undefined || pwi < lastSysWireIndex)) {
                sysCommitHalted = true;
                droppedPending.push({ kind: "sysNotes", text: p.text });
                continue;
            }
            if (p.text.length > MAX_ENTRY_TEXT_CHARS) {
                log?.(
                    "warn",
                    `[${session.id}] [google-wire-injections] skipping sysNotes anchor (${p.text.length} chars > ${MAX_ENTRY_TEXT_CHARS} cap)`,
                );
                sysCommitHalted = true;
                droppedPending.push({ kind: "sysNotes", text: p.text });
                continue;
            }
            if (nextEntries.length >= MAX_GOOGLE_WIRE_INJECTIONS) {
                if (!overflowWarned) {
                    overflowWarned = true;
                    log?.(
                        "warn",
                        `[${session.id}] [google-wire-injections] ledger reached cap (${MAX_GOOGLE_WIRE_INJECTIONS}); refusing new anchor to preserve live prefix cache`,
                    );
                }
                sysCommitHalted = true;
                droppedPending.push({ kind: "sysNotes", text: p.text });
                continue;
            }
            nextSeq += 1;
            nextEntries.push({ anchorId: p.anchorId, kind: "sysNotes", text: p.text, committedSeq: nextSeq });
            if (pwi !== undefined) lastSysWireIndex = pwi;
            continue;
        }

        // kind === "nudge"
        const dup = nextEntries.some(
            (e) => e.anchorId === p.anchorId && e.kind === p.kind && e.text === p.text,
        );
        if (dup) continue;
        if (droppedPending.length > 0) {
            // An earlier pending injection on the same tail (e.g. an oversize or
            // conflict-halted sysNote) was routed to droppedPending. Keep this
            // trailing nudge in droppedPending too so Round-2 ephemeralTail
            // reproduces the exact Round-1 [sysNote, nudge] wire order.
            droppedPending.push({ kind: p.kind, text: p.text });
            continue;
        }
        if (p.text.length > MAX_ENTRY_TEXT_CHARS) {
            log?.(
                "warn",
                `[${session.id}] [google-wire-injections] skipping ${p.kind} anchor (${p.text.length} chars > ${MAX_ENTRY_TEXT_CHARS} cap)`,
            );
            droppedPending.push({ kind: p.kind, text: p.text });
            continue;
        }
        if (nextEntries.length >= MAX_GOOGLE_WIRE_INJECTIONS) {
            if (!overflowWarned) {
                overflowWarned = true;
                log?.(
                    "warn",
                    `[${session.id}] [google-wire-injections] ledger reached cap (${MAX_GOOGLE_WIRE_INJECTIONS}); refusing new anchor to preserve live prefix cache`,
                );
            }
            droppedPending.push({ kind: p.kind, text: p.text });
            continue;
        }
        nextSeq += 1;
        nextEntries.push(
            p.foldEpoch !== undefined
                ? { anchorId: p.anchorId, kind: p.kind, text: p.text, committedSeq: nextSeq, foldEpoch: p.foldEpoch }
                : { anchorId: p.anchorId, kind: p.kind, text: p.text, committedSeq: nextSeq },
        );
    }

    if (nextSeq === cur.nextSeq && entriesEqual(cur.entries, nextEntries)) {
        return { committed: false, droppedPending };
    }

    const nextState: GoogleWireInjectionState = {
        epoch: cur.epoch,
        nextSeq,
        entries: nextEntries,
    };
    (session.transient ??= {}).googleWireInjections = nextState;
    persistState(session, nextState);
    return { committed: true, droppedPending };
}

/**
 * Build Google wire contents alongside per-content CoreMessage anchor metadata.
 * Segments `finalCores` by `m.role === "assistant"` vs non-assistant, mirroring
 * `kernel/src/wire/google.ts` coreToGoogle grouping identically (zero cross-segment
 * state), so each non-empty segment yields the exact same GoogleContent as calling
 * `coreToGoogle(finalCores, { model })` in one shot.
 */
export function buildGoogleContentsWithAnchors(
    finalCores: readonly CoreMessage[],
    model?: string,
): { contents: GoogleContent[]; anchors: GoogleContentAnchor[] } {
    const contents: GoogleContent[] = [];
    const anchors: GoogleContentAnchor[] = [];
    let i = 0;
    while (i < finalCores.length) {
        const isAssistant = finalCores[i]!.role === "assistant";
        let j = i + 1;
        while (j < finalCores.length && (finalCores[j]!.role === "assistant") === isAssistant) {
            j += 1;
        }
        const slice = finalCores.slice(i, j) as BiliMessage[];
        const emitted = coreToGoogle(slice, { model });
        if (emitted.length > 0) {
            const coreIds = slice.map((m) => m.id);
            const tailCoreId = coreIds[coreIds.length - 1]!;
            for (const c of emitted) {
                const role: "user" | "model" = c.role === "model" ? "model" : "user";
                anchors.push({
                    wireIndex: contents.length,
                    role,
                    coreIds,
                    tailCoreId,
                });
                contents.push(c);
            }
        }
        i = j;
    }
    return { contents, anchors };
}

/**
 * Immutably append a text part onto a specific user GoogleContent at `wireIndex`,
 * preserving #3159 (text before functionResponse on Vertex) and #5390 (Claude-on-Google
 * functionResponse before text) via `normalizeGoogleUserPartOrder`.
 */
const CLAUDE_WIRE_MODEL = /claude/i;

function insertGoogleTextPart(parts: readonly GooglePart[], text: string, model?: string): GooglePart[] {
    if (typeof model === "string" && CLAUDE_WIRE_MODEL.test(model)) {
        return [...parts, { text }];
    }
    // Place the new text immediately before the first functionResponse so Vertex #3159
    // is satisfied WITHOUT forcing normalizeGoogleUserPartOrder to globally re-partition
    // already-ordered mixed media/text parts (e.g. [textA, inlineData, textB, functionResponse]).
    const firstFr = parts.findIndex((p) => p.functionResponse !== undefined);
    const placed = firstFr === -1
        ? [...parts, { text }]
        : [...parts.slice(0, firstFr), { text }, ...parts.slice(firstFr)];
    return normalizeGoogleUserPartOrder(placed, { model });
}

export function appendGoogleTextAtIndex(
    contents: readonly GoogleContent[],
    wireIndex: number,
    text: string,
    model?: string,
): GoogleContent[] {
    const target = contents[wireIndex];
    if (!target || (target.role ?? "user") === "model") {
        throw new Error(`[google-wire-injections] cannot append text at non-user wireIndex=${wireIndex}`);
    }
    const parts = Array.isArray(target.parts) ? target.parts : [];
    const updated: GoogleContent = {
        ...target,
        parts: insertGoogleTextPart(parts, text, model),
    };
    const out = contents.slice();
    out[wireIndex] = updated;
    return out;
}

/**
 * Immutably append a text part to the trailing user GoogleContent, or push a
 * new user content when the array is empty or ends on a model turn (S3).
 */
export function appendGoogleTextToContents(
    contents: readonly GoogleContent[],
    text: string,
    model?: string,
): GoogleContent[] {
    const lastIdx = contents.length - 1;
    if (lastIdx >= 0 && (contents[lastIdx]!.role ?? "user") !== "model") {
        return appendGoogleTextAtIndex(contents, lastIdx, text, model);
    }
    return [...contents, { role: "user", parts: [{ text }] }];
}

function isPlainTextGooglePart(p: GooglePart): p is GooglePart & { text: string } {
    return (
        typeof p.text === "string" &&
        p.functionResponse === undefined &&
        p.functionCall === undefined &&
        p.inlineData === undefined &&
        p.fileData === undefined &&
        !p.thought &&
        typeof (p as { thoughtSignature?: unknown }).thoughtSignature !== "string"
    );
}

/**
 * Safely concatenate `baseContents` and `loopContents` while enforcing Gemini's
 * strict role-alternation invariant: if the boundary roles match, their parts
 * are merged (preserving existing mixed-part order on Vertex #3159 via
 * `insertGoogleTextPart` for plain-text loop parts before normalizing).
 */
export function concatGoogleContentsSafely(
    baseContents: readonly GoogleContent[],
    loopContents: readonly GoogleContent[],
    model?: string,
): GoogleContent[] {
    if (loopContents.length === 0) return baseContents.slice();
    if (baseContents.length === 0) return loopContents.slice();
    const lastBase = baseContents[baseContents.length - 1]!;
    const firstLoop = loopContents[0]!;
    const baseRole = (lastBase.role ?? "user") === "model" ? "model" : "user";
    const loopRole = (firstLoop.role ?? "user") === "model" ? "model" : "user";
    if (baseRole !== loopRole) {
        return [...baseContents, ...loopContents];
    }
    const baseParts = Array.isArray(lastBase.parts) ? lastBase.parts : [];
    const loopParts = Array.isArray(firstLoop.parts) ? firstLoop.parts : [];
    let mergedParts: GooglePart[];
    if (baseRole !== "user") {
        mergedParts = [...baseParts, ...loopParts];
    } else if (typeof model === "string" && CLAUDE_WIRE_MODEL.test(model)) {
        mergedParts = [...baseParts, ...loopParts];
    } else {
        let curParts = baseParts.slice();
        const nonPlainParts: GooglePart[] = [];
        for (const lp of loopParts) {
            if (isPlainTextGooglePart(lp)) {
                curParts = insertGoogleTextPart(curParts, lp.text, model);
            } else {
                nonPlainParts.push(lp);
            }
        }
        mergedParts = nonPlainParts.length > 0
            ? normalizeGoogleUserPartOrder([...curParts, ...nonPlainParts], { model })
            : curParts;
    }
    return [
        ...baseContents.slice(0, -1),
        { ...lastBase, parts: mergedParts },
        ...loopContents.slice(1),
    ];
}

/**
 * Replay live anchored Google wire injections onto `contents` in ascending
 * `committedSeq` order. Only targets `role === "user"` anchors; missing or
 * folded anchors are skipped silently. `sysNotes` replay strictly matches a
 * contiguous prefix of `opts.activeSysNotes` so folding an earlier diff anchor
 * never causes later incremental diffs to be applied out of order.
 */
export function replayGoogleWireInjections(
    contents: readonly GoogleContent[],
    anchors: readonly GoogleContentAnchor[],
    entries: readonly GoogleWireInjectionEntry[],
    opts: { model?: string; activeSysNotes: readonly string[] },
): { contents: GoogleContent[]; replayed: GoogleReplayedInjectionProvenance[]; replayedSysNoteCount: number } {
    if (entries.length === 0 || anchors.length === 0) {
        return { contents: contents.slice(), replayed: [], replayedSysNoteCount: 0 };
    }
    const coreIdToWireIndex = new Map<string, number>();
    for (const anchor of anchors) {
        if (anchor.role !== "user") continue;
        for (const id of anchor.coreIds) {
            coreIdToWireIndex.set(id, anchor.wireIndex);
        }
    }
    if (coreIdToWireIndex.size === 0) {
        return { contents: contents.slice(), replayed: [], replayedSysNoteCount: 0 };
    }

    const activeSys = opts.activeSysNotes.filter((t) => Boolean(t));
    let sysCursor = 0;
    let sysReplayHalted = false;
    let lastSysWireIndex = -1;
    const sorted = entries.slice().sort((a, b) => a.committedSeq - b.committedSeq);
    let out = contents.slice();
    const replayed: GoogleReplayedInjectionProvenance[] = [];
    for (const entry of sorted) {
        if (entry.kind === "sysNotes") {
            if (sysReplayHalted || sysCursor >= activeSys.length || entry.text !== activeSys[sysCursor]) {
                sysReplayHalted = true;
                continue;
            }
            const wireIndex = coreIdToWireIndex.get(entry.anchorId);
            const target = wireIndex !== undefined ? out[wireIndex] : undefined;
            if (wireIndex === undefined || !target || (target.role ?? "user") === "model" || wireIndex < lastSysWireIndex) {
                sysReplayHalted = true;
                continue;
            }
            out = appendGoogleTextAtIndex(out, wireIndex, entry.text, opts.model);
            replayed.push({ wireIndex, text: entry.text, kind: entry.kind });
            lastSysWireIndex = wireIndex;
            sysCursor += 1;
            continue;
        }
        const wireIndex = coreIdToWireIndex.get(entry.anchorId);
        if (wireIndex === undefined) continue;
        const target = out[wireIndex];
        if (!target || (target.role ?? "user") === "model") continue;
        out = appendGoogleTextAtIndex(out, wireIndex, entry.text, opts.model);
        replayed.push(
            entry.foldEpoch !== undefined
                ? { wireIndex, text: entry.text, kind: entry.kind, foldEpoch: entry.foldEpoch }
                : { wireIndex, text: entry.text, kind: entry.kind },
        );
    }
    return { contents: out, replayed, replayedSysNoteCount: sysCursor };
}
