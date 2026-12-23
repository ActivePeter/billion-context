// Chunk-boundary determinism fuzz for the tag-echo filter (#3198 round 2).
//
// The owner's ask: PROVE the tag in/out pipeline changes nothing across the
// filter — the streaming state machine (createTagEchoFilter) must produce
// byte-identical output for the SAME logical model output regardless of how
// the network splits it into chunks. SSE deltas arrive in tokenizer-sized
// fragments that vary between requests; if the filter's release/drop decisions
// depended on chunk boundaries, the same generation would persist differently
// on a retry, and the resent history would drift (a cache seam at exactly the
// message that changed).
//
// Method: a corpus of documented imitation shapes (each cited to the issue
// that added it) is fed through the REAL filter in many chunkings — one big
// push, fixed sizes 1/2/3/5/8/13/21/34, and 40 seeded random splittings — and
// every run's concatenated push+flush output must be byte-identical to the
// whole-buffer run. A second, informational check compares the streaming
// result with the whole-text stripper (stripAcpTags) to surface any
// streaming-vs-settled disagreement.
import test from "node:test";
import assert from "node:assert/strict";
import { createTagEchoFilter, createMarkerLineFilter, stripAcpTags, createBiliArtifactFilter } from "../src/loop/tag-echo-filter.ts";

function mulberry32(seed: number): () => number {
    let a = seed >>> 0;
    return () => {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** Split `input` into chunks of a seeded random shape (sizes 1..40). */
function randomSplits(input: string, seed: number): number[] {
    const rnd = mulberry32(seed);
    const splits: number[] = [];
    let left = input.length;
    while (left > 0) {
        const n = Math.min(left, 1 + Math.floor(rnd() * 40));
        splits.push(n);
        left -= n;
    }
    return splits;
}

/** Feed `input` through a fresh filter in the given chunk sizes + flush. */
function runStream(input: string, splits: number[]): string {
    const f = createTagEchoFilter();
    let out = "";
    let pos = 0;
    for (const len of splits) {
        out += f.push(input.slice(pos, pos + len));
        pos += len;
    }
    if (pos < input.length) out += f.push(input.slice(pos));
    out += f.flush();
    return out;
}

// Corpus. \x3c/\x3e per repo convention (KDD #2). Each entry cites the shape's
// provenance issue from src/loop/tag-echo-filter.ts.
const CORPUS: Array<{ name: string; text: string }> = [
    { name: "plain pair #206", text: "Answer: the file list follows.\n\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\nend of answer." },
    { name: "bare pair #1881", text: "Answer.\n\x3cacp\x3em00123\x3c/acp\x3e tail." },
    { name: "typo close #673", text: "Answer.\n\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acip\x3e tail." },
    { name: "case drift #1731", text: "Answer.\n\x3cACP tokens=\"2\" type=\"text\"\x3em00123\x3c/ACP\x3e tail." },
    { name: "self close #2348", text: "Answer.\n\x3cacp tokens=\"2\" type=\"text\"/\x3e tail." },
    { name: "bare self close #2348", text: "Answer.\n\x3cacp/\x3e tail." },
    { name: "mangled open", text: "Answer.\n\x3cacp=1\x3e tail." },
    { name: "degen close #2190", text: "Answer.\n\x3cacp tokens=\"2\"\x3em1234\x3c/div\x3e tail." },
    { name: "refs run pair #2023", text: "Answer.\n\x3cacp tokens=\"2\" type=\"text\"\x3em00123 – m00130, m00131\x3c/acp\x3e tail." },
    { name: "prose wearing pair #1720", text: "see \x3cacp tokens=\"2\" type=\"text\"\x3ethe module notes\x3c/acp\x3e for details." },
    { name: "bare ref citation", text: "as recorded in m00123 the build stayed green." },
    { name: "orphan ref close #2023", text: "Answer. m00123 m00124\x3c/acp\x3e tail." },
    { name: "orphan ref run word-glued head #4179", text: "textm00123\u2013m00124\x3c/acp\x3e tail." },
    { name: "wrapped odd quotes", text: "Answer.\n\x3cacp tokens=\"1\" text=\"text\x3cparameter=ref\x3em00608\x3c/parameter\x3e\x3c/function\x3e tail." },
    { name: "broken attrs run-in", text: "Answer.\n\x3cacp tokens=\"1\" \x3ctool\u003e call \x3c/tool\u003e then \x3c/acp\x3e tail prose." },
    { name: "marker line #717", text: "Answer.\n📦 [ACP] Compressed m00120–m0300 → 1 block(s), ~12K tokens saved.\ntail." },
    { name: "marker line CJK", text: "见[ACP]标记的含义 stays prose.\ntail." },
    { name: "refs-only swallow past cap #644", text: "Answer.\n\x3cacp tokens=\"9\" type=\"text\"\x3em00001 m00002 m00003 m00004 m00005 m00006 m00007 m00008 m00009 m00010 m00011 m00012 m00013 m00014 m00015 m00016 m00017 m00018 m00019 m00020 m00021 m00022\x3c/acp\x3e tail." },
    { name: "mixed payload past cap", text: "Answer.\n\x3cacp tokens=\"9\" type=\"text\"\x3e" + "the quick brown fox jumps over the lazy dog ".repeat(6) + "\x3c/acp\x3e tail." },
    { name: "trunc open at EOF", text: "Answer.\n\x3cacp tokens=\"2\" type=\"text\"" },
    { name: "trunc close at EOF", text: "Answer.\n\x3c/ac" },
    { name: "trunc ref close #2348v4", text: "Answer.\nm00123\x3c/ap" },
    { name: "dead ref close #2862", text: "Answer.\n\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e then m00124\x3c/warn prose continues here." },
    { name: "two pairs adjacent", text: "A \x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e B \x3cacp tokens=\"3\" type=\"text\"\x3em00124\x3c/acp\x3e C." },
    { name: "two bare opens adjacent #4163", text: "Answer.\n\x3cacp\x3e\x3cacp\x3etext tail." },
    { name: "bare open prose bare open #4163", text: "Answer.\n\x3cacp\x3emid prose\x3cacp\x3etext tail." },
    { name: "three bare opens #4163", text: "Answer.\n\x3cacp\x3e\x3cacp\x3e\x3cacp\x3etext tail." },
    { name: "bare open wrapping bare pair #4163", text: "Answer.\n\x3cacp\x3e\x3cacp\x3em00123\x3c/acp\x3etail." },
    { name: "nested bare open in attrs payload #4169", text: "A \x3cacp tokens=\"1\" type=\"text\"\x3ejunk\x3cacp\x3etext\x3c/acp\x3eB." },
    { name: "nested bare pair in attrs payload #4169", text: "A \x3cacp tokens=\"1\" type=\"text\"\x3ex\x3cacp\x3ey\x3c/acp\x3ez\x3c/acp\x3eB." },
    { name: "nested attrs pair in attrs payload #4169", text: "A \x3cacp tokens=\"1\" type=\"text\"\x3ex\x3cacp tokens=\"2\"\x3ey\x3c/acp\x3ez\x3c/acp\x3eB." },
    { name: "trunc nested open at body end #4169", text: "A \x3cacp tokens=\"1\" type=\"text\"\x3ex\x3cacp tokens=\"2 y\x3c/acp\x3ez" },
    { name: "pair split shape mid-tag", text: "Answer. \x3cacp to\nkens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e tail." },
    { name: "plain prose control", text: "the acpi.h include and caption and app stay untouched, a<b c>d." },
    { name: "empty", text: "" },
    // #4164: dead ref-close unit settled ahead of an ambiguous tail — the
    // tail's fate (acplike tag vs prose vs EOF) decides whether the unit dies
    // or stays content, and the decision must not depend on the chunk split.
    { name: "dead unit before open #4164", text: " m1234\x3c/ap\x3cACP\x3e" },
    { name: "dead unit drift name #4164", text: " m1234\x3c/ap\x3caccessp\x3e" },
    { name: "two dead units before open #4164", text: "m1111\x3c/ap x m2222\x3c/ap\x3cacp\x3e" },
    { name: "dead unit prose follow #4164", text: " m1234\x3c/ap\x3cdiv\x3emore" },
    { name: "dead unit dangling lt #4164", text: " m1234\x3c/ap\x3c" },
    { name: "dead unit non-acplike close #4164", text: " m1234\x3c/ap\x3c/div\x3e" },
    // Fix 1A: line-start ref-only PAIRED / DEGEN_PAIR drop + one trailing
    // \r?\n (LF, CRLF, split CR/LF, extra newline preserved, mid-line kept,
    // empty body, self-close + paired, LONE_OPEN swallow, #1720 prose body).
    { name: "Fix 1A line-start pair LF", text: "\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\nHello." },
    { name: "Fix 1A line-start pair CRLF", text: "\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\r\nHello." },
    { name: "Fix 1A line-start pair extra newline", text: "\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\n\nHello." },
    { name: "Fix 1A line-start pair trailing CR", text: "\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\rHello." },
    { name: "Fix 1A line-start pair CR only EOF", text: "\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\r" },
    { name: "Fix 1A line-start pair two pairs", text: "\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\n\x3cacp tokens=\"3\" type=\"text\"\x3em00124\x3c/acp\x3e\r\nHello." },
    { name: "Fix 1A mid-line pair", text: "before \x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/acp\x3e\nafter" },
    { name: "Fix 1A empty body pair", text: "\x3cacp tokens=\"2\" type=\"text\"\x3e\x3c/acp\x3e\nHello." },
    { name: "Fix 1A self close + paired", text: "\x3cacp tokens=\"2\" type=\"text\"/\x3e\n\x3cacp tokens=\"3\" type=\"text\"\x3em00123\x3c/acp\x3e\nHello." },
    { name: "Fix 1A degen pair LF", text: "\x3cacp tokens=\"2\" type=\"text\"\x3em00123\x3c/div\x3e\nHello." },
    { name: "Fix 1A bare open degen CRLF", text: "\x3cacp\x3em00123\x3c/div\x3e\r\nHello." },
    { name: "Fix 1A wrapped prose body", text: "\x3cacp tokens=\"2\" type=\"text\"\x3e\nbody prose\n\x3c/acp\x3e\nnext." },
    // Fix 1A v4: B-C3 line-start tracking across drops and A-M1 split
    // empty-body pair (chunk-boundary determinism + batch parity).
    { name: "Fix 1A v4 B-C3 self-close then pair", text: "A\n\x3cacp tokens=\"2\" type=\"text\"/\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nHello" },
    { name: "Fix 1A v4 B-C3 orphan close then pair", text: "A\n\x3c/acp\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nHello" },
    { name: "Fix 1A v4 A-M1 empty body pair then pair", text: "\x3cacp tokens=\"2\" type=\"text\"\x3e\x3c/acp\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nhello" },
    { name: "Fix 1A v4 A-N2 whitespace body pair then pair", text: "A\n\x3cacp tokens=\"2\" type=\"text\"\x3e   \x3c/acp\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nHello" },
    // Fix 1A R1: tool-typed, odd-quote wrapped, and broken-attrs spans must
    // match batch stripPass across whole-buffer and split-chunk streaming.
    { name: "Fix 1A R1 tool-typed ref-only pair", text: "\x3cacp tokens=\"2.1K\" type=\"tool:bash\"\x3em00175\x3c/acp\x3e\nhello" },
    { name: "Fix 1A R1 tool-typed ref pair then text pair", text: "\x3cacp tokens=\"1K\" type=\"tool:bash\"\x3em00001\x3c/acp\x3e\x3cacp tokens=\"1K\" type=\"text\"\x3em00002\x3c/acp\x3e\nhello" },
    { name: "Fix 1A R1 tool-typed empty pair then text pair", text: "A\n\x3cacp tokens=\"2\" type=\"tool:bash\"\x3e\x3c/acp\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nHello" },
    { name: "Fix 1A R1 odd-quote wrapped ref-only pair", text: "\x3cacp tokens=\"1K\x3em00001\x3c/acp\x3e\nhello" },
    { name: "Fix 1A R1 broken-attrs span then text pair", text: "A\n\x3cacp tokens=\"1\" text=\"x\x3ccall/\x3e\x3c/acp\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nHello" },
];

test("tag-echo filter: chunk-boundary determinism (same input, any chunking, byte-identical output)", () => {
    const fixed = [Infinity, 1, 2, 3, 5, 8, 13, 21, 34];
    let checked = 0;
    for (const item of CORPUS) {
        const reference = runStream(item.text, [item.text.length]);
        for (const size of fixed) {
            const splits: number[] = [];
            if (size === Infinity) splits.push(item.text.length);
            else for (let left = item.text.length; left > 0; left -= size) splits.push(Math.min(size, left));
            const got = runStream(item.text, splits);
            assert.equal(got, reference, `[${item.name}] fixed chunk size ${size}: output differs from whole-buffer run`);
            checked++;
        }
        for (let seed = 0; seed < 40; seed++) {
            const got = runStream(item.text, randomSplits(item.text, seed));
            assert.equal(got, reference, `[${item.name}] random split seed ${seed}: output differs from whole-buffer run`);
            checked++;
        }
    }
    console.log(`chunking determinism: ${CORPUS.length} corpus items x ${fixed.length + 40} chunkings = ${checked} runs, all byte-identical`);
});

test("tag-echo filter: streaming result vs whole-text stripAcpTags (informational parity)", () => {
    let same = 0;
    const diffs: string[] = [];
    for (const item of CORPUS) {
        const streamed = runStream(item.text, [item.text.length]);
        const whole = stripAcpTags(item.text);
        if (streamed === whole) same++;
        else diffs.push(`${item.name}: streamed=${JSON.stringify(streamed)} whole=${JSON.stringify(whole)}`);
    }
    console.log(`streaming vs whole-text parity: ${same}/${CORPUS.length} identical`);
    for (const d of diffs) console.log(`  differs — ${d}`);
});

test("Fix 1A R1: tool-typed, wrapped, and broken-attrs spans match batch across single and split chunks", () => {
    const cases: Array<{ name: string; input: string; expected: string; splitAt: number }> = [
        {
            name: "tool-typed ref-only pair keeps newline",
            input: "\x3cacp tokens=\"2.1K\" type=\"tool:bash\"\x3em00175\x3c/acp\x3e\nhello",
            expected: "\nhello",
            splitAt: 36,
        },
        {
            name: "tool-typed ref pair preserves line start for following text pair",
            input: "\x3cacp tokens=\"1K\" type=\"tool:bash\"\x3em00001\x3c/acp\x3e\x3cacp tokens=\"1K\" type=\"text\"\x3em00002\x3c/acp\x3e\nhello",
            expected: "hello",
            splitAt: 34,
        },
        {
            name: "tool-typed empty pair preserves line start for following text pair",
            input: "A\n\x3cacp tokens=\"2\" type=\"tool:bash\"\x3e\x3c/acp\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nHello",
            expected: "A\nHello",
            splitAt: 35,
        },
        {
            name: "odd-quote wrapped ref-only pair keeps newline",
            input: "\x3cacp tokens=\"1K\x3em00001\x3c/acp\x3e\nhello",
            expected: "\nhello",
            splitAt: 16,
        },
        {
            name: "broken-attrs span preserves line start for following text pair",
            input: "A\n\x3cacp tokens=\"1\" text=\"x\x3ccall/\x3e\x3c/acp\x3e\x3cacp tokens=\"2\" type=\"text\"\x3em00001\x3c/acp\x3e\nHello",
            expected: "A\nHello",
            splitAt: 26,
        },
    ];
    for (const tc of cases) {
        assert.equal(stripAcpTags(tc.input), tc.expected, `${tc.name}: batch`);
        assert.equal(runStream(tc.input, [tc.input.length]), tc.expected, `${tc.name}: single chunk`);
        assert.equal(runStream(tc.input, [tc.splitAt, tc.input.length - tc.splitAt]), tc.expected, `${tc.name}: split chunk`);
        assert.equal(runStream(tc.input, Array.from({ length: tc.input.length }, () => 1)), tc.expected, `${tc.name}: 1-char chunks`);
    }
});

test("marker-line filter: chunk-boundary determinism", () => {
    const texts = [
        "Answer.\n📦 [ACP] Compressed m00120–m0300 → 1 block(s), ~12K tokens saved.\ntail.",
        "见[ACP]标记的含义 stays prose.\ntail.",
        "no markers here at all.",
    ];
    for (const text of texts) {
        const run = (splits: number[]): string => {
            const f = createMarkerLineFilter();
            let out = "";
            let pos = 0;
            for (const len of splits) {
                out += f.push(text.slice(pos, pos + len));
                pos += len;
            }
            if (pos < text.length) out += f.push(text.slice(pos));
            return out + f.flush();
        };
        const reference = run([text.length]);
        for (const size of [1, 2, 3, 5, 8]) {
            const splits: number[] = [];
            for (let left = text.length; left > 0; left -= size) splits.push(Math.min(size, left));
            assert.equal(run(splits), reference, `marker filter chunk size ${size} differs`);
        }
        for (let seed = 0; seed < 20; seed++) assert.equal(run(randomSplits(text, seed)), reference, `marker filter seed ${seed} differs`);
    }
});

test("bili-artifact filter: chunk-boundary determinism (chain carrier)", () => {
    const carrier = "\x3cbili-chain v=\"1\" n=\"7\" fp=\"ab12cd34\"/\x3e";
    const text = `Answer.\n${carrier}\ntail.`;
    const run = (splits: number[]): string => {
        const f = createBiliArtifactFilter();
        let out = "";
        let pos = 0;
        for (const len of splits) {
            out += f.push(text.slice(pos, pos + len));
            pos += len;
        }
        if (pos < text.length) out += f.push(text.slice(pos));
        return out + f.flush();
    };
    const reference = run([text.length]);
    for (const size of [1, 2, 3, 5, 8, 13]) {
        const splits: number[] = [];
        for (let left = text.length; left > 0; left -= size) splits.push(Math.min(size, left));
        assert.equal(run(splits), reference, `artifact filter chunk size ${size} differs`);
    }
    for (let seed = 0; seed < 20; seed++) assert.equal(run(randomSplits(text, seed)), reference, `artifact filter seed ${seed} differs`);
});
