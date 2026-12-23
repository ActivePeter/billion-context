// Google SSE semantic degradation breaker (v4 unified, bounded).
//
// Gemini occasionally misses its native turn stop and falls into a degenerate
// loop: leading newline snowball -> EOS failure -> repeated forged closing
// tags (SYSTEM_MESSAGE / acp) -> token burn. This module watches the visible
// text channel for that shape BEFORE the turn-bleed breaker and the tag-echo
// filter see it. It only observes: on a trip it returns the safe prefix that
// preceded the degenerate tail and stops; callers abort the upstream stream and
// end the turn cleanly with STOP.
//
// Repair rules (outside CommonMark code fences ``` / ~~~):
//  - consecutive-newlines: >= 15 consecutive \r?\n line breaks
//  - forged-system-message: >= 2 occurrences of the SYSTEM_MESSAGE closing tag
//  - forged-acp-close: outside fences/backticks, a closing acp tag is
//    classified by a zero-hold passive open-tag observer: a paired echo
//    (open tag seen, not stale/fenced) is allowed 1..5 times so the downstream
//    tag-echo filter strips it, and trips at >= 6 (paired spam safety net);
//    an orphan closing tag (no pending open) trips at >= 2.
// Tag occurrences inside inline backticks are ignored; the inline tracker
// handles multi-backtick spans and resets on a single newline, bare \r, or
// after 200 inline chars so an unclosed backtick cannot blind the detector.
// Unsigned and signed visible parts share ONE visible state machine; signed
// observation is strictly read-only (KDD #10 / #1960 never mutates or holds
// signed bytes).
//
// Source XML literals use hex escapes (AGENTS.md KDD #2).

type GoogleDegradationReason =
    | "consecutive-newlines"
    | "forged-system-message"
    | "forged-acp-close";

interface GoogleDegradationHit {
    tripped: boolean;
    reason?: GoogleDegradationReason;
    detail?: string;
}

interface GoogleDegradationFeedResult extends GoogleDegradationHit {
    emit: string;
}

interface GoogleDegradationBreaker {
    feed(chunk: string): GoogleDegradationFeedResult;
    observeSignedVisible(chunk: string): GoogleDegradationHit;
    observeThinking(chunk: string): GoogleDegradationHit;
    flushThinking(): GoogleDegradationHit;
    drainSafeHeld(): string;
    flush(): string;
}

const SYS_CLOSE = "\x3c/SYSTEM_MESSAGE\x3e";
const SYS_CLOSE_LC = SYS_CLOSE.toLowerCase();
const ACP_CLOSE = "\x3c/acp\x3e";
const ACP_CLOSE_LC = ACP_CLOSE.toLowerCase();
const NEWLINE_TRIP_CONSECUTIVE = 15;
const THINKING_NEWLINE_TRIP = 15;
const THINKING_STANDALONE_TRIP = 3;
const INLINE_CHAR_LIMIT = 200;
const MAX_FENCE_HEAD_CHARS = 128;
const MAX_LINE_SCAN_CHARS = 64;
const ORPHAN_ACP_TRIP_COUNT = 2;
const PAIRED_ACP_TRIP_COUNT = 6;
const OPEN_ACP_MAX_ATTRS = 256;
const OPEN_ACP_MAX_AGE = 512;

type FenceHead =
    | { kind: "wait" }
    | { kind: "none" }
    | { kind: "fence"; char: string; len: number };

/** Classify a line start outside a fence: could it open a CommonMark fence?
 *  Returns "wait" when the chunk ends before the decision is decidable (the
 *  trailing part of an incomplete fence delimiter line is held). */
function classifyFenceHead(s: string, i: number, final: boolean): FenceHead {
    let j = i;
    let spaces = 0;
    while (j < s.length && s[j] === " ") {
        spaces++;
        if (spaces > 3) return { kind: "none" };
        j++;
    }
    if (j >= s.length) return final ? { kind: "none" } : { kind: "wait" };
    const c = s[j]!;
    if (c !== "`" && c !== "~") return { kind: "none" };
    let k = j;
    while (k < s.length && s[k] === c) k++;
    const run = k - j;
    if (!final && k >= s.length) return { kind: "wait" };
    if (run < 3) return { kind: "none" };
    if (c === "~") return { kind: "fence", char: c, len: run };
    // CommonMark: a backtick fence's info string may not contain a backtick.
    // Scan to the end of the line; hold while the decision is still open.
    let m = k;
    while (m < s.length) {
        const ch = s[m]!;
        if (ch === "`") return { kind: "none" };
        if (ch === "\n") return { kind: "fence", char: c, len: run };
        m++;
    }
    if (!final) return { kind: "wait" };
    return { kind: "fence", char: c, len: run };
}

function isClosingFenceLine(line: string, char: string, len: number): boolean {
    let i = 0;
    while (i < line.length && line[i] === " ") {
        i++;
        if (i > 3) return false;
    }
    let j = i;
    while (j < line.length && line[j] === char) j++;
    if (j - i < len) return false;
    for (let k = j; k < line.length; k++) {
        if (line[k] !== " " && line[k] !== "\t") return false;
    }
    return true;
}

type Src = "u" | "s";
type FenceHeadPhase = "idle" | "spaces" | "delim" | "info" | "overflow";
interface FenceHeadItem {
    ch: string;
    src: Src;
    emitted: boolean;
}
type AcpOpenState = "idle" | "lt" | "name" | "afterName" | "attrs";

/** Shared visible-text state machine used by BOTH unsigned feed() (which
 *  emits safe bytes and holds bounded ambiguous suffixes) and
 *  observeSignedVisible() (strictly read-only state advance, zero hold, zero
 *  emission of signed bytes). One shared fence/inline/backtick/counter state
 *  prevents cross-part reordering and cross-part fence mis-detection. */
function createVisibleMachine(): {
    feed(chunk: string): GoogleDegradationFeedResult;
    observeSignedVisible(chunk: string): GoogleDegradationHit;
    drainSafeHeld(): string;
    flush(): string;
} {
    // Output plumbing: bytes released while a signed call is active cannot be
    // returned by it, so they wait in lateEmit for the next unsigned entry.
    let outBuf = "";
    let lateEmit = "";
    let callSink: "out" | "late" = "out";
    const emit = (s: string): void => {
        if (s.length === 0) return;
        if (callSink === "out") outBuf += s;
        else lateEmit += s;
    };

    // Shared visible / signed state.
    let inFence = false;
    let fenceChar = "";
    let fenceLen = 0;
    let fenceLineBuf = "";
    let fenceLineOverflow = false;
    let atLineStart = true;
    let inlineTickCount = 0;
    let inlineChars = 0;
    let tickRunCount = 0;
    let nlCount = 0;
    let nlHeld = "";
    let crHeld: "" | { src: Src; emit: boolean } = "";
    let sysCount = 0;
    let orphanAcpCount = 0;
    let pairedAcpCount = 0;
    let openAcpPending = false;
    let openAcpAge = 0;
    let dfaState: AcpOpenState = "idle";
    let dfaNameIdx = 0;
    let dfaAttrLen = 0;
    let dfaPrevSlash = false;
    let tagBuf = "";
    let tagPending = "";
    let tripped = false;
    let reason: GoogleDegradationReason | undefined;
    let detail: string | undefined;

    // Bounded fence-head buffer (max MAX_FENCE_HEAD_CHARS chars before
    // overflow releases immediately).
    let fhPhase: FenceHeadPhase = "idle";
    let fhChar = "";
    let fhRun = 0;
    let fhCharCount = 0;
    let fhItems: FenceHeadItem[] = [];
    let fhOverflowInDelim = false;

    let replaying = false;

    const hitOf = (): GoogleDegradationHit => ({
        tripped,
        ...(reason ? { reason } : {}),
        ...(detail ? { detail } : {}),
    });

    const clearHeldOnTrip = (): void => {
        nlHeld = "";
        nlCount = 0;
        tagBuf = "";
        tagPending = "";
        crHeld = "";
        fhItems = [];
        fhReset();
    };

    const fhReset = (): void => {
        fhPhase = "idle";
        fhChar = "";
        fhRun = 0;
        fhCharCount = 0;
        fhItems = [];
        fhOverflowInDelim = false;
    };

    const fhEmitUnemitted = (): void => {
        for (const it of fhItems) {
            if (!it.emitted) {
                if (it.src === "u") emit(it.ch);
                it.emitted = true;
            }
        }
    };

    const flushTagPrefix = (): void => {
        if (tagPending.length > 0) emit(tagPending);
        tagPending = "";
        tagBuf = "";
    };

    const flushHeldNewlines = (): void => {
        if (nlHeld.length > 0) {
            emit(nlHeld);
            nlHeld = "";
        }
        nlCount = 0;
    };

    const makeItem = (ch: string, src: Src, canEmit: boolean): FenceHeadItem => ({
        ch,
        src,
        emitted: !(src === "u" && canEmit),
    });

    const replayFenceItem = (it: FenceHeadItem): void => {
        replaying = true;
        try {
            stepChar(it.ch, it.src, it.src === "u" && !it.emitted);
        } finally {
            replaying = false;
        }
    };

    /** Zero-hold passive open-tag DFA matching the acp open tag shape
     *  (\x3cacp + optional whitespace attribute run up to 256 chars + \x3e).
     *  Never alters or holds emitted bytes. */
    const noteVisible = (ch: string): void => {
        const lower = ch.toLowerCase();
        switch (dfaState) {
            case "idle":
                if (ch === "<") dfaState = "lt";
                return;
            case "lt":
                if (lower === "a") {
                    dfaState = "name";
                    dfaNameIdx = 1;
                    return;
                }
                if (ch === "<") return;
                dfaState = "idle";
                return;
            case "name": {
                const want = dfaNameIdx === 1 ? "c" : "p";
                if (lower === want) {
                    if (dfaNameIdx === 2) dfaState = "afterName";
                    else dfaNameIdx = 2;
                    return;
                }
                if (ch === "<") {
                    dfaState = "lt";
                    return;
                }
                dfaState = "idle";
                return;
            }
            case "afterName":
                if (ch === ">") {
                    openAcpPending = true;
                    openAcpAge = 0;
                    dfaState = "idle";
                    return;
                }
                if (ch === " " || ch === "\t" || ch === "\f" || ch === "\v") {
                    dfaState = "attrs";
                    dfaAttrLen = 0;
                    dfaPrevSlash = false;
                    return;
                }
                if (ch === "<") {
                    dfaState = "lt";
                    return;
                }
                dfaState = "idle";
                return;
            case "attrs":
                if (ch === ">") {
                    if (!dfaPrevSlash) {
                        openAcpPending = true;
                        openAcpAge = 0;
                    }
                    dfaPrevSlash = false;
                    dfaState = "idle";
                    return;
                }
                if (ch === "<") {
                    // A new "<" inside an attribute run starts a fresh
                    // candidate tag instead of swallowing its ">" (which
                    // would misclassify a follow-up closing tag as paired).
                    dfaState = "lt";
                    dfaPrevSlash = false;
                    return;
                }
                if (ch === "\r" || ch === "\n") {
                    dfaState = "idle";
                    dfaPrevSlash = false;
                    return;
                }
                dfaAttrLen++;
                if (dfaAttrLen > OPEN_ACP_MAX_ATTRS) {
                    dfaState = "idle";
                    dfaPrevSlash = false;
                } else {
                    dfaPrevSlash = ch === "/";
                }
                return;
        }
    };

    const enterFenceFromHead = (): void => {
        inFence = true;
        fenceChar = fhChar;
        fenceLen = fhRun;
        fenceLineBuf = "";
        fenceLineOverflow = false;
        atLineStart = true;
        inlineTickCount = 0;
        inlineChars = 0;
        tickRunCount = 0;
        dfaState = "idle";
        openAcpPending = false;
        openAcpAge = 0;
        fhReset();
    };

    const fhOpenFenceAtNewline = (src: Src, canEmit: boolean): void => {
        if (nlHeld.length > 0) {
            emit(nlHeld);
            nlHeld = "";
        }
        nlCount = 0;
        fhEmitUnemitted();
        if (src === "u" && canEmit) emit("\n");
        enterFenceFromHead();
    };

    const fhStartOverflow = (ch: string, src: Src, canEmit: boolean, fromDelim: boolean): void => {
        // Zero streaming starvation: release held bytes immediately and keep
        // tracking the line read-only until the newline.
        if (nlHeld.length > 0) {
            emit(nlHeld);
            nlHeld = "";
        }
        nlCount = 0;
        const items = fhItems;
        fhItems = [];
        fhPhase = "overflow";
        fhOverflowInDelim = fromDelim;
        if (fromDelim) {
            for (const it of items) {
                if (!it.emitted && it.src === "u") emit(it.ch);
            }
            if (src === "u" && canEmit) emit(ch);
            return;
        }
        // Emit leading spaces and the opening fence delimiter verbatim, then
        // scan every buffered info-string char through processTaggedChar so
        // forged closing tags hidden inside the first 128 chars cannot bypass
        // detection (only emitting chars not already released by drainSafeHeld).
        let passedSpaces = false;
        let delimLeft = fhRun;
        for (const it of items) {
            if (!passedSpaces && it.ch === " ") {
                if (!it.emitted && it.src === "u") emit(it.ch);
                continue;
            }
            passedSpaces = true;
            if (delimLeft > 0) {
                delimLeft--;
                if (!it.emitted && it.src === "u") emit(it.ch);
                continue;
            }
            processTaggedChar(it.ch, it.src, !it.emitted);
            if (tripped) return;
        }
        // The char that triggers overflow is an info-string char: route it
        // through the visible tag path so a closing tag starting right at
        // the boundary is still observed.
        processTaggedChar(ch, src, canEmit);
    };

    const resolveTickRun = (): void => {
        if (tickRunCount === 0) return;
        const n = tickRunCount;
        tickRunCount = 0;
        if (inlineTickCount === 0) {
            inlineTickCount = n;
            inlineChars = 0;
            dfaState = "idle";
        } else if (n === inlineTickCount) {
            inlineTickCount = 0;
            inlineChars = 0;
        } else {
            inlineChars += n;
            if (inlineChars > INLINE_CHAR_LIMIT) {
                inlineTickCount = 0;
                inlineChars = 0;
            }
        }
    };

    const completeClosingTag = (kind: "sys" | "acp"): void => {
        const pendingBytes = tagPending;
        tagBuf = "";
        tagPending = "";
        if (kind === "sys") {
            sysCount++;
            if (sysCount >= 2) {
                tripped = true;
                reason = "forged-system-message";
                detail = `2nd ${SYS_CLOSE} outside code fences/backticks`;
                clearHeldOnTrip();
                return;
            }
            emit(pendingBytes);
            return;
        }
        if (openAcpPending) {
            openAcpPending = false;
            openAcpAge = 0;
            pairedAcpCount++;
            if (pairedAcpCount >= PAIRED_ACP_TRIP_COUNT) {
                tripped = true;
                reason = "forged-acp-close";
                detail = `${pairedAcpCount}th paired ${ACP_CLOSE} outside code fences/backticks`;
                clearHeldOnTrip();
                return;
            }
            emit(pendingBytes);
            return;
        }
        orphanAcpCount++;
        if (orphanAcpCount >= ORPHAN_ACP_TRIP_COUNT) {
            tripped = true;
            reason = "forged-acp-close";
            detail = `${orphanAcpCount}th orphan ${ACP_CLOSE} outside code fences/backticks`;
            clearHeldOnTrip();
            return;
        }
        emit(pendingBytes);
    };

    const handleNewline = (
        src: Src,
        canEmit: boolean,
        cr: { src: Src; emit: boolean } | null,
    ): void => {
        inlineTickCount = 0;
        inlineChars = 0;
        tickRunCount = 0;
        dfaState = "idle";
        dfaPrevSlash = false;
        nlCount++;
        if (cr && cr.src === "u" && cr.emit && src === "u" && canEmit) {
            nlHeld += "\r\n";
        } else {
            if (cr && cr.src === "u" && cr.emit) nlHeld += "\r";
            if (src === "u" && canEmit) nlHeld += "\n";
        }
        atLineStart = true;
        if (nlCount >= NEWLINE_TRIP_CONSECUTIVE) {
            tripped = true;
            reason = "consecutive-newlines";
            detail = `${nlCount} consecutive newlines outside code fences`;
            clearHeldOnTrip();
        }
    };

    /** Visible-char tag path shared by normal stepChar() and the bounded
     *  fence-head overflow path: passive open-tag observation + closing-tag
     *  matching, emitting each non-tag byte exactly once. */
    const processTaggedChar = (ch: string, src: Src, canEmit: boolean): void => {
        noteVisible(ch);
        if (tagBuf.length > 0) {
            const cand = (tagBuf + ch).toLowerCase();
            if (SYS_CLOSE_LC.startsWith(cand) || ACP_CLOSE_LC.startsWith(cand)) {
                tagBuf += ch;
                if (src === "u" && canEmit) tagPending += ch;
                if (cand === SYS_CLOSE_LC) completeClosingTag("sys");
                else if (cand === ACP_CLOSE_LC) completeClosingTag("acp");
                return;
            }
            flushTagPrefix();
        }
        if (ch === "<") {
            tagBuf = "<";
            if (src === "u" && canEmit) tagPending = "<";
            return;
        }
        if (src === "u" && canEmit) emit(ch);
    };

    const stepFenceHead = (ch: string, src: Src, canEmit: boolean): void => {
        if (fhPhase === "overflow") {
            if (ch === "\n") {
                flushTagPrefix();
                if (src === "u" && canEmit) emit("\n");
                nlHeld = "";
                nlCount = 0;
                enterFenceFromHead();
                return;
            }
            if (fhOverflowInDelim) {
                if (ch === fhChar) {
                    fhRun++;
                    if (src === "u" && canEmit) emit(ch);
                    return;
                }
                fhOverflowInDelim = false;
            }
            if (fhChar === "`" && ch === "`") {
                // A backtick once the delimiter run has ended disproves the
                // backtick fence. Emit it through the normal visible tag path
                // (do NOT open an inline code span that would blind the rest
                // of the malformed fence-head line) and let the remaining
                // chars flow through stepChar().
                fhReset();
                atLineStart = false;
                processTaggedChar(ch, src, canEmit);
                return;
            }
            // Long info string still streaming: keep tag detection alive so a
            // no-newline line cannot blind the forged-closing-tag rules.
            processTaggedChar(ch, src, canEmit);
            return;
        }
        if (fhPhase === "spaces") {
            if (ch === " ") {
                fhCharCount++;
                if (fhCharCount > 3) {
                    const items = fhItems;
                    fhReset();
                    atLineStart = false;
                    for (const it of items) replayFenceItem(it);
                    const cur = makeItem(ch, src, canEmit);
                    replayFenceItem(cur);
                    return;
                }
                fhItems.push(makeItem(ch, src, canEmit));
                return;
            }
            if ((ch === "`" || ch === "~") && fhCharCount <= 3) {
                fhChar = ch;
                fhRun = 1;
                fhCharCount++;
                fhItems.push(makeItem(ch, src, canEmit));
                fhPhase = "delim";
                return;
            }
            const items = fhItems;
            fhReset();
            atLineStart = false;
            for (const it of items) replayFenceItem(it);
            stepChar(ch, src, canEmit);
            return;
        }
        if (fhPhase === "delim") {
            if (ch === fhChar) {
                fhRun++;
                fhCharCount++;
                if (fhCharCount > MAX_FENCE_HEAD_CHARS) {
                    fhStartOverflow(ch, src, canEmit, true);
                    return;
                }
                fhItems.push(makeItem(ch, src, canEmit));
                return;
            }
            if (fhRun < 3) {
                const items = fhItems;
                fhReset();
                atLineStart = false;
                for (const it of items) replayFenceItem(it);
                stepChar(ch, src, canEmit);
                return;
            }
            if (ch === "\n") {
                fhOpenFenceAtNewline(src, canEmit);
                return;
            }
            fhPhase = "info";
            fhCharCount++;
            if (fhCharCount > MAX_FENCE_HEAD_CHARS) {
                fhStartOverflow(ch, src, canEmit, false);
                return;
            }
            fhItems.push(makeItem(ch, src, canEmit));
            return;
        }
        // fhPhase === "info"
        if (ch === "\n") {
            fhOpenFenceAtNewline(src, canEmit);
            return;
        }
        if (fhChar === "`" && ch === "`") {
            const items = fhItems;
            fhReset();
            atLineStart = false;
            for (const it of items) replayFenceItem(it);
            stepChar(ch, src, canEmit);
            return;
        }
        fhCharCount++;
        if (fhCharCount > MAX_FENCE_HEAD_CHARS) {
            fhStartOverflow(ch, src, canEmit, false);
            return;
        }
        fhItems.push(makeItem(ch, src, canEmit));
    };

    const stepChar = (ch: string, src: Src, canEmit: boolean): void => {
        if (tripped) return;

        // 1. Inside code fence: stream raw; only track the closing fence line
        //    (bounded at MAX_LINE_SCAN_CHARS).
        if (inFence) {
            if (ch === "\n") {
                const lineNoNl = fenceLineBuf.endsWith("\r") ? fenceLineBuf.slice(0, -1) : fenceLineBuf;
                const closing = !fenceLineOverflow && isClosingFenceLine(lineNoNl, fenceChar, fenceLen);
                if (src === "u" && canEmit) emit("\n");
                fenceLineBuf = "";
                fenceLineOverflow = false;
                if (closing) {
                    inFence = false;
                    fenceChar = "";
                    fenceLen = 0;
                    atLineStart = true;
                    nlHeld = "";
                    nlCount = 0;
                    inlineTickCount = 0;
                    inlineChars = 0;
                    tickRunCount = 0;
                    dfaState = "idle";
                }
                return;
            }
            if (src === "u" && canEmit) emit(ch);
            if (fenceLineBuf.length < MAX_LINE_SCAN_CHARS) fenceLineBuf += ch;
            else fenceLineOverflow = true;
            return;
        }

        // 2. Age tracking for a pending open acp tag (reset past 512 chars).
        if (!replaying && openAcpPending) {
            openAcpAge++;
            if (openAcpAge > OPEN_ACP_MAX_AGE) {
                openAcpPending = false;
                openAcpAge = 0;
                dfaState = "idle";
            }
        }

        // 3. Line-start fence-head classification (bounded hold).
        if (fhPhase !== "idle") {
            stepFenceHead(ch, src, canEmit);
            return;
        }
        if (atLineStart && !replaying) {
            if (ch === " ") {
                fhPhase = "spaces";
                fhChar = "";
                fhRun = 0;
                fhCharCount = 1;
                fhItems = [makeItem(ch, src, canEmit)];
                fhOverflowInDelim = false;
                return;
            }
            if (ch === "`" || ch === "~") {
                fhPhase = "delim";
                fhChar = ch;
                fhRun = 1;
                fhCharCount = 1;
                fhItems = [makeItem(ch, src, canEmit)];
                fhOverflowInDelim = false;
                return;
            }
        }

        // 4. Pending trailing CR resolution + newline handling.
        if (crHeld !== "") {
            if (ch === "\n") {
                const cr = crHeld;
                crHeld = "";
                flushTagPrefix();
                handleNewline(src, canEmit, cr);
                return;
            }
            const cr = crHeld;
            crHeld = "";
            flushHeldNewlines();
            if (cr.src === "u" && cr.emit) emit("\r");
            atLineStart = false;
            inlineTickCount = 0;
            inlineChars = 0;
            tickRunCount = 0;
            dfaState = "idle";
        }
        if (ch === "\r") {
            flushTagPrefix();
            crHeld = { src, emit: src === "u" && canEmit };
            return;
        }
        if (ch === "\n") {
            flushTagPrefix();
            handleNewline(src, canEmit, null);
            return;
        }

        // 5. Non-newline visible char: release any held newline run ahead.
        flushHeldNewlines();
        atLineStart = false;

        // 6. Backtick runs (open/close inline code spans; 3+ backticks are
        //    still a run — fence detection only applies at line start).
        if (ch === "`") {
            flushTagPrefix();
            dfaState = "idle";
            tickRunCount++;
            if (src === "u" && canEmit) emit(ch);
            return;
        }
        resolveTickRun();
        if (inlineTickCount > 0) {
            if (inlineChars + 1 > INLINE_CHAR_LIMIT) {
                inlineTickCount = 0;
                inlineChars = 0;
                // fall through: reprocess ch outside the inline span
            } else {
                inlineChars += 1;
                if (src === "u" && canEmit) emit(ch);
                return;
            }
        }

        // 7. Outside fences and inline backticks: passive open-tag observer +
        //    closing-tag matcher.
        processTaggedChar(ch, src, canEmit);
    };

    return {
        feed(chunk: string): GoogleDegradationFeedResult {
            if (tripped) return { emit: "", ...hitOf() };
            outBuf = lateEmit;
            lateEmit = "";
            callSink = "out";
            for (const ch of chunk) {
                stepChar(ch, "u", true);
                if (tripped) break;
            }
            const emitOut = outBuf;
            outBuf = "";
            return { emit: emitOut, ...hitOf() };
        },
        observeSignedVisible(chunk: string): GoogleDegradationHit {
            if (tripped) return hitOf();
            callSink = "late";
            for (const ch of chunk) {
                stepChar(ch, "s", false);
                if (tripped) break;
            }
            callSink = "out";
            return hitOf();
        },
        drainSafeHeld(): string {
            if (tripped) return "";
            outBuf = lateEmit;
            lateEmit = "";
            callSink = "out";
            // Release currently held safe unsigned bytes WITHOUT resetting
            // nlCount / inFence / inline state / counters / openAcpPending /
            // atLineStart (continuity across part boundaries).
            if (nlHeld.length > 0) {
                emit(nlHeld);
                nlHeld = "";
            }
            if (crHeld !== "") {
                const cr = crHeld;
                crHeld = "";
                nlCount = 0;
                if (cr.src === "u" && cr.emit) emit("\r");
                atLineStart = false;
                inlineTickCount = 0;
                inlineChars = 0;
                tickRunCount = 0;
                dfaState = "idle";
                dfaPrevSlash = false;
            }
            // Deliberately keep `tagPending` (<= 17 bytes, strictly `<`-prefixed
            // candidate for a forged closing tag) held across part boundaries:
            // releasing it early while keeping `tagBuf` would leak a partial
            // forged closing tag (e.g. `</SYSTEM_`) to the client if the closing
            // half arrives after a thought/signed part and trips. It releases
            // cleanly on mismatch or flush().
            if (fhPhase !== "idle" && fhPhase !== "overflow") {
                for (const it of fhItems) {
                    if (!it.emitted) {
                        if (it.src === "u") emit(it.ch);
                        it.emitted = true;
                    }
                }
            }
            const emitOut = outBuf;
            outBuf = "";
            return emitOut;
        },
        flush(): string {
            if (tripped) return "";
            outBuf = lateEmit;
            lateEmit = "";
            callSink = "out";
            if (crHeld !== "") {
                const cr = crHeld;
                crHeld = "";
                flushHeldNewlines();
                if (cr.src === "u" && cr.emit) emit("\r");
                atLineStart = false;
                inlineTickCount = 0;
                inlineChars = 0;
                tickRunCount = 0;
                dfaState = "idle";
                dfaPrevSlash = false;
            }
            flushTagPrefix();
            if (nlHeld.length > 0) {
                emit(nlHeld);
                nlHeld = "";
            }
            nlCount = 0;
            if (fhPhase !== "idle") {
                if (fhPhase !== "overflow") fhEmitUnemitted();
                fhReset();
            }
            inlineTickCount = 0;
            inlineChars = 0;
            tickRunCount = 0;
            const emitOut = outBuf;
            outBuf = "";
            return emitOut;
        },
    };
}

/** Conservative thinking-channel detector: >=15 consecutive newlines outside
 *  fences, or >=3 standalone SYSTEM_MESSAGE closing-tag lines. Read-only.
 *  Line buffer is bounded at MAX_LINE_SCAN_CHARS; flush() finalizes an
 *  unterminated trailing line (so a 3rd standalone tag without \n trips). */
function createThinkingScanner(): {
    feed(chunk: string): GoogleDegradationHit;
    flush(): GoogleDegradationHit;
} {
    let pending = "";
    let lineBuf = "";
    let lineOverflow = false;
    let lineOverflowSawTick = false;
    let inFence = false;
    let fenceChar = "";
    let fenceLen = 0;
    let nlCount = 0;
    let standaloneCount = 0;
    let tripped = false;
    let reason: GoogleDegradationReason | undefined;
    let detail: string | undefined;

    const hitOf = (): GoogleDegradationHit => ({
        tripped,
        ...(reason ? { reason } : {}),
        ...(detail ? { detail } : {}),
    });

    const appendLine = (ch: string): void => {
        if (lineBuf.length < MAX_LINE_SCAN_CHARS) lineBuf += ch;
        else {
            lineOverflow = true;
            if (ch === "`") lineOverflowSawTick = true;
        }
    };

    const finishLine = (line: string, fromLineStart: boolean): boolean => {
        if (!fromLineStart) return false;
        if (inFence) {
            const closing = !lineOverflow && isClosingFenceLine(line, fenceChar, fenceLen);
            if (closing) {
                inFence = false;
                fenceChar = "";
                fenceLen = 0;
            }
            nlCount = 0;
            return true;
        }
        const head = classifyFenceHead(line, 0, true);
        if (head.kind === "fence" && !(head.char === "`" && lineOverflowSawTick)) {
            inFence = true;
            fenceChar = head.char;
            fenceLen = head.len;
            nlCount = 0;
            return true;
        }
        if (!lineOverflow && /^[ \t]*\x3c\/SYSTEM_MESSAGE\x3e[ \t]*$/i.test(line)) {
            standaloneCount++;
            if (standaloneCount >= THINKING_STANDALONE_TRIP) {
                tripped = true;
                reason = "forged-system-message";
                detail = `${standaloneCount} standalone ${SYS_CLOSE} lines in thinking`;
                return true;
            }
        }
        return false;
    };

    const pump = (final: boolean): GoogleDegradationHit => {
        const s = pending;
        let i = 0;
        while (i < s.length) {
            if (tripped) break;
            const ch = s[i]!;
            if (ch === "\r") {
                if (i + 1 >= s.length && !final) break;
                if (s[i + 1] === "\n") {
                    const line = lineBuf;
                    lineBuf = "";
                    const fenceLine = finishLine(line, true);
                    lineOverflow = false;
                    lineOverflowSawTick = false;
                    i += 2;
                    if (tripped) break;
                    if (!inFence && !fenceLine) {
                        nlCount++;
                        if (nlCount >= THINKING_NEWLINE_TRIP) {
                            tripped = true;
                            reason = "consecutive-newlines";
                            detail = `${nlCount} consecutive newlines outside code fences in thinking`;
                            break;
                        }
                    } else {
                        nlCount = 0;
                    }
                    continue;
                }
                appendLine(ch);
                if (!inFence) nlCount = 0;
                i++;
                continue;
            }
            if (ch === "\n") {
                const line = lineBuf;
                lineBuf = "";
                const fenceLine = finishLine(line, true);
                lineOverflow = false;
                lineOverflowSawTick = false;
                i++;
                if (tripped) break;
                if (!inFence && !fenceLine) {
                    nlCount++;
                    if (nlCount >= THINKING_NEWLINE_TRIP) {
                        tripped = true;
                        reason = "consecutive-newlines";
                        detail = `${nlCount} consecutive newlines outside code fences in thinking`;
                        break;
                    }
                } else {
                    nlCount = 0;
                }
                continue;
            }
            appendLine(ch);
            if (!inFence) nlCount = 0;
            i++;
        }
        if (tripped) {
            pending = "";
            lineBuf = "";
            lineOverflow = false;
            lineOverflowSawTick = false;
            return hitOf();
        }
        pending = s.slice(i);
        if (final) {
            if (lineBuf.length > 0 || lineOverflow) {
                finishLine(inFence ? lineBuf : lineBuf.replace(/\r$/, ""), true);
            }
            pending = "";
            lineBuf = "";
            lineOverflow = false;
            lineOverflowSawTick = false;
            if (tripped) return hitOf();
        }
        return { tripped: false };
    };

    return {
        feed(chunk: string): GoogleDegradationHit {
            if (tripped) return hitOf();
            pending += chunk;
            return pump(false);
        },
        flush(): GoogleDegradationHit {
            if (tripped) return hitOf();
            return pump(true);
        },
    };
}

export function createGoogleDegradationBreaker(): GoogleDegradationBreaker {
    const visible = createVisibleMachine();
    const thinking = createThinkingScanner();
    let tripped = false;
    let reason: GoogleDegradationReason | undefined;
    let detail: string | undefined;

    const hitOf = (): GoogleDegradationHit => ({
        tripped,
        ...(reason ? { reason } : {}),
        ...(detail ? { detail } : {}),
    });

    const record = (hit: GoogleDegradationHit): GoogleDegradationHit => {
        if (hit.tripped) {
            tripped = true;
            reason = hit.reason;
            detail = hit.detail;
        }
        return hit;
    };

    return {
        feed(chunk: string): GoogleDegradationFeedResult {
            if (tripped) return { emit: "", ...hitOf() };
            const res = visible.feed(chunk);
            if (res.tripped) {
                tripped = true;
                reason = res.reason;
                detail = res.detail;
            }
            return res;
        },
        observeSignedVisible(chunk: string): GoogleDegradationHit {
            if (tripped) return hitOf();
            return record(visible.observeSignedVisible(chunk));
        },
        observeThinking(chunk: string): GoogleDegradationHit {
            if (tripped) return hitOf();
            return record(thinking.feed(chunk));
        },
        flushThinking(): GoogleDegradationHit {
            if (tripped) return hitOf();
            return record(thinking.flush());
        },
        drainSafeHeld(): string {
            if (tripped) return "";
            return visible.drainSafeHeld();
        },
        flush(): string {
            if (tripped) return "";
            return visible.flush();
        },
    };
}
