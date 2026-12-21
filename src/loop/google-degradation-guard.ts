// Google SSE semantic degradation breaker.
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
//  - forged-acp-close: >= 2 occurrences of the acp closing tag
// Tag occurrences inside inline backticks are ignored; the inline tracker
// handles multi-backtick spans and resets on a single newline or after 200
// inline chars so an unclosed backtick cannot blind the detector.
//
// Source XML literals use hex escapes (AGENTS.md KDD #2).

export type GoogleDegradationReason =
    | "consecutive-newlines"
    | "forged-system-message"
    | "forged-acp-close";

export interface GoogleDegradationHit {
    tripped: boolean;
    reason?: GoogleDegradationReason;
    detail?: string;
}

export interface GoogleDegradationFeedResult extends GoogleDegradationHit {
    emit: string;
}

export interface GoogleDegradationBreaker {
    feed(chunk: string): GoogleDegradationFeedResult;
    observeSignedVisible(chunk: string): GoogleDegradationHit;
    observeThinking(chunk: string): GoogleDegradationHit;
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

/** Incremental visible-text detector. Emits the safe bytes seen so far and
 *  holds bounded ambiguous suffixes (partial closing-tag prefix, incomplete
 *  fence delimiter line, active <15 newline run, trailing \r, backtick run). */
function createVisibleScanner(): {
    feed(chunk: string): GoogleDegradationFeedResult;
    flush(): string;
} {
    let pending = "";
    let nlRun = "";
    let nlCount = 0;
    let inlineTickCount = 0;
    let inlineChars = 0;
    let atLineStart = true;
    let inFence = false;
    let fenceJustOpened = false;
    let fenceChar = "";
    let fenceLen = 0;
    let fenceLine = "";
    let sysCount = 0;
    let acpCount = 0;
    let tripped = false;
    let reason: GoogleDegradationReason | undefined;
    let detail: string | undefined;

    const pump = (final: boolean): GoogleDegradationFeedResult => {
        let out = "";
        const s = pending;
        let i = 0;
        while (i < s.length) {
            if (tripped) break;
            if (inFence) {
                const ch = s[i]!;
                if (fenceJustOpened) {
                    out += ch;
                    i++;
                    if (ch === "\n") {
                        fenceJustOpened = false;
                        fenceLine = "";
                    }
                    continue;
                }
                if (ch === "\n") {
                    const lineNoNl = fenceLine.endsWith("\r") ? fenceLine.slice(0, -1) : fenceLine;
                    const closing = isClosingFenceLine(lineNoNl, fenceChar, fenceLen);
                    out += ch;
                    i++;
                    fenceLine = "";
                    if (closing) {
                        inFence = false;
                        fenceChar = "";
                        fenceLen = 0;
                        atLineStart = true;
                        nlRun = "";
                        nlCount = 0;
                        inlineTickCount = 0;
                        inlineChars = 0;
                    }
                    continue;
                }
                fenceLine += ch;
                out += ch;
                i++;
                continue;
            }
            if (atLineStart) {
                const head = classifyFenceHead(s, i, final);
                if (head.kind === "wait") break;
                if (head.kind === "fence") {
                    if (nlRun.length > 0) {
                        out += nlRun;
                        nlRun = "";
                        nlCount = 0;
                    }
                    inFence = true;
                    fenceJustOpened = true;
                    fenceChar = head.char;
                    fenceLen = head.len;
                    fenceLine = "";
                    atLineStart = false;
                    inlineTickCount = 0;
                    inlineChars = 0;
                    continue;
                }
            }
            const ch = s[i]!;
            if (ch === "\n") {
                nlRun += "\n";
                nlCount++;
                inlineTickCount = 0;
                inlineChars = 0;
                atLineStart = true;
                i++;
                if (nlCount >= NEWLINE_TRIP_CONSECUTIVE) {
                    tripped = true;
                    reason = "consecutive-newlines";
                    detail = `${nlCount} consecutive newlines outside code fences`;
                    nlRun = "";
                    nlCount = 0;
                    break;
                }
                continue;
            }
            if (ch === "\r") {
                if (i + 1 >= s.length) {
                    if (!final) break;
                    if (nlRun.length > 0) {
                        out += nlRun;
                        nlRun = "";
                        nlCount = 0;
                    }
                    atLineStart = false;
                    inlineTickCount = 0;
                    inlineChars = 0;
                    out += "\r";
                    i++;
                    continue;
                }
                if (s[i + 1] === "\n") {
                    nlRun += "\r\n";
                    nlCount++;
                    inlineTickCount = 0;
                    inlineChars = 0;
                    atLineStart = true;
                    i += 2;
                    if (nlCount >= NEWLINE_TRIP_CONSECUTIVE) {
                        tripped = true;
                        reason = "consecutive-newlines";
                        detail = `${nlCount} consecutive newlines outside code fences`;
                        nlRun = "";
                        nlCount = 0;
                        break;
                    }
                    continue;
                }
            }
            if (nlRun.length > 0) {
                out += nlRun;
                nlRun = "";
                nlCount = 0;
            }
            atLineStart = false;
            const c = s[i]!;
            if (inlineTickCount > 0) {
                if (c === "`") {
                    let k = i;
                    while (k < s.length && s[k] === "`") k++;
                    if (k >= s.length && !final) break;
                    const n = k - i;
                    out += s.slice(i, k);
                    if (n === inlineTickCount) {
                        inlineTickCount = 0;
                        inlineChars = 0;
                    } else {
                        inlineChars += n;
                        if (inlineChars > INLINE_CHAR_LIMIT) {
                            inlineTickCount = 0;
                            inlineChars = 0;
                        }
                    }
                    i = k;
                    continue;
                }
                if (inlineChars + 1 > INLINE_CHAR_LIMIT) {
                    inlineTickCount = 0;
                    inlineChars = 0;
                    continue;
                }
                inlineChars += 1;
                out += c;
                i++;
                continue;
            }
            if (c === "`") {
                let k = i;
                while (k < s.length && s[k] === "`") k++;
                if (k >= s.length && !final) break;
                const n = k - i;
                out += s.slice(i, k);
                inlineTickCount = n;
                inlineChars = 0;
                i = k;
                continue;
            }
            if (c === "<") {
                const rest = s.slice(i);
                if (rest.length >= SYS_CLOSE_LC.length && rest.slice(0, SYS_CLOSE_LC.length).toLowerCase() === SYS_CLOSE_LC) {
                    sysCount++;
                    if (sysCount >= 2) {
                        tripped = true;
                        reason = "forged-system-message";
                        detail = `2nd ${SYS_CLOSE} outside code fences/backticks`;
                        break;
                    }
                    out += rest.slice(0, SYS_CLOSE_LC.length);
                    i += SYS_CLOSE_LC.length;
                    continue;
                }
                if (rest.length >= ACP_CLOSE_LC.length && rest.slice(0, ACP_CLOSE_LC.length).toLowerCase() === ACP_CLOSE_LC) {
                    acpCount++;
                    if (acpCount >= 2) {
                        tripped = true;
                        reason = "forged-acp-close";
                        detail = `2nd ${ACP_CLOSE} outside code fences/backticks`;
                        break;
                    }
                    out += rest.slice(0, ACP_CLOSE_LC.length);
                    i += ACP_CLOSE_LC.length;
                    continue;
                }
                if (!final) {
                    const low = rest.toLowerCase();
                    const couldComplete =
                        (low.length < SYS_CLOSE_LC.length && SYS_CLOSE_LC.startsWith(low)) ||
                        (low.length < ACP_CLOSE_LC.length && ACP_CLOSE_LC.startsWith(low));
                    if (couldComplete) break;
                }
                out += c;
                i++;
                continue;
            }
            out += c;
            i++;
        }
        if (tripped) {
            pending = "";
            nlRun = "";
            nlCount = 0;
            return { emit: out, tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
        }
        pending = s.slice(i);
        if (final) {
            if (nlRun.length > 0) {
                out += nlRun;
                nlRun = "";
                nlCount = 0;
            }
            pending = "";
        }
        return { emit: out, tripped: false };
    };

    return {
        feed(chunk: string): GoogleDegradationFeedResult {
            if (tripped) {
                return { emit: "", tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
            }
            pending += chunk;
            return pump(false);
        },
        flush(): string {
            if (tripped) return "";
            const res = pump(true);
            return res.emit;
        },
    };
}

/** Conservative thinking-channel detector: >=15 consecutive newlines outside
 *  fences, or >=3 standalone SYSTEM_MESSAGE closing-tag lines. Read-only. */
function createThinkingScanner(): { feed(chunk: string): GoogleDegradationHit } {
    let pending = "";
    let lineBuf = "";
    let inFence = false;
    let fenceChar = "";
    let fenceLen = 0;
    let nlCount = 0;
    let standaloneCount = 0;
    let tripped = false;
    let reason: GoogleDegradationReason | undefined;
    let detail: string | undefined;

    const finishLine = (line: string, fromLineStart: boolean): boolean => {
        if (!fromLineStart) return false;
        if (inFence) {
            const closing = isClosingFenceLine(line, fenceChar, fenceLen);
            if (closing) {
                inFence = false;
                fenceChar = "";
                fenceLen = 0;
            }
            nlCount = 0;
            return true;
        }
        const head = classifyFenceHead(line, 0, true);
        if (head.kind === "fence") {
            inFence = true;
            fenceChar = head.char;
            fenceLen = head.len;
            nlCount = 0;
            return true;
        }
        if (/^[ \t]*\x3c\/SYSTEM_MESSAGE\x3e[ \t]*$/i.test(line)) {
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
                lineBuf += ch;
                if (!inFence) nlCount = 0;
                i++;
                continue;
            }
            if (ch === "\n") {
                const line = lineBuf;
                lineBuf = "";
                const fenceLine = finishLine(line, true);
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
            lineBuf += ch;
            if (!inFence) nlCount = 0;
            i++;
        }
        if (tripped) {
            pending = "";
            lineBuf = "";
            return { tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
        }
        pending = s.slice(i);
        if (final) {
            if (lineBuf.length > 0) {
                finishLine(inFence ? lineBuf : lineBuf.replace(/\r$/, ""), true);
            }
            pending = "";
            lineBuf = "";
            if (tripped) {
                return { tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
            }
        }
        return { tripped: false };
    };

    return {
        feed(chunk: string): GoogleDegradationHit {
            if (tripped) {
                return { tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
            }
            pending += chunk;
            return pump(false);
        },
    };
}

export function createGoogleDegradationBreaker(): GoogleDegradationBreaker {
    const visible = createVisibleScanner();
    const signed = createVisibleScanner();
    const thinking = createThinkingScanner();
    let tripped = false;
    let reason: GoogleDegradationReason | undefined;
    let detail: string | undefined;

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
            if (tripped) {
                return { emit: "", tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
            }
            const res = visible.feed(chunk);
            if (res.tripped) {
                tripped = true;
                reason = res.reason;
                detail = res.detail;
            }
            return res;
        },
        observeSignedVisible(chunk: string): GoogleDegradationHit {
            if (tripped) {
                return { tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
            }
            return record(signed.feed(chunk));
        },
        observeThinking(chunk: string): GoogleDegradationHit {
            if (tripped) {
                return { tripped: true, ...(reason ? { reason } : {}), ...(detail ? { detail } : {}) };
            }
            return record(thinking.feed(chunk));
        },
        flush(): string {
            if (tripped) return "";
            return visible.flush();
        },
    };
}
