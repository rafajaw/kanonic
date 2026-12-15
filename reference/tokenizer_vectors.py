"""Generate the K3.1 tokenizer's conformance vectors (PRIVATE: they derive from Moonshot's vocabulary, so they are
written outside this repository and read by kanonic-tokenizer's opt-in test by path).

Runs the installed `tiktoken` and `regex` packages as GENERATORS only:

    python3 -I reference/tokenizer_vectors.py --tiktoken T --config C --evidence E \
        [--text FILE ...] --out OUT [--codepoints]

Lines, all strings as UTF-8 hex:
  P <text> <piece>,<piece>,...   the split pattern's pieces (regex package, Rust-regex semantics: \\s = White_Space)
  E <text> <id> <id> ...          tiktoken's ids through tokenization_kimi.py's chunking, all specials allowed
"""
import argparse, json, random, re as stdre
import regex, tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT_PARTS = [
    r"""[\p{Han}]+""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""",
    r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
    r"""\s*[\r\n]+""",
    r"""\s+(?!\S)""",
    r"""\s+""",
]
PAT = "|".join(PAT_PARTS)

def evidence_pattern(path):
    txt = open(path, encoding="utf-8").read()
    i = txt.index('pat_str = "|".join([')
    return stdre.findall(r'r"""(.*?)"""', txt[i:txt.index("])", i)])

def split_runs(s, max_len):  # tokenization_kimi.py's _split_whitespaces_or_nonwhitespaces, re-implemented
    cur_len, cur_space, start = 0, (s[0].isspace() if s else False), 0
    for i in range(len(s)):
        now = s[i].isspace()
        if cur_space ^ now:
            cur_len, cur_space = 1, now
        else:
            cur_len += 1
            if cur_len > max_len:
                yield s[start:i]; start, cur_len = i, 1
    yield s[start:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiktoken", required=True); ap.add_argument("--config", required=True)
    ap.add_argument("--evidence", required=True); ap.add_argument("--text", action="append", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--codepoints", action="store_true")
    a = ap.parse_args()
    assert evidence_pattern(a.evidence) == PAT_PARTS, "the transcribed pattern differs from the evidence file"
    ranks = load_tiktoken_bpe(a.tiktoken); n = len(ranks)
    dec = json.load(open(a.config))["added_tokens_decoder"]
    specials = {dec[str(i)]["content"] if str(i) in dec else f"<|reserved_token_{i}|>": i for i in range(n, n + 256)}
    enc = tiktoken.Encoding(name="k31", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)
    rust_pat = regex.compile("(?V1)" + PAT.replace(r"\S", r"\P{White_Space}").replace(r"\s", r"\p{White_Space}"))
    def encode(text):
        out = []
        for i in range(0, len(text), 400_000):
            for sub in split_runs(text[i:i + 400_000], 25_000):
                out.extend(enc.encode(sub, allowed_special="all"))
        return out
    corpus = []
    if a.codepoints:
        cps = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
        for k in range(0, len(cps), 64):
            corpus.append("".join(f"x{c}y {c}{c} {c}\n" for c in cps[k:k + 64]))
    else:
        corpus += ["Hello world", "I'm here", "DON'T stop", "we'LL see", "it'ſ odd", "'s alone", "a  b", "end   ",
                   "x\r\n\r\ny", "\n\n\n", "tabs\t\tand  spaces \t\n", "中文abc中", "ひらがなカタカナ", "ﾊﾝｶｸ",
                   "été", "́start", "ǅungla", "ʰaʰb", "İstanbul", "ΑΒΓαβγ", "Привет мир",
                   "مرحبا ١٢٣٤", "１２３４５", "Ⅻ ² ½", "123456789", "a1b22c333d4444", "!!!\n", " ?!", "(x) [y] {z}",
                   "\u001c\u001d text \u001e", "nb sp", "ideo　space", "line sep", "emoji 😀👍🏽",
                   "<|im_end|>", "x<|im_user|>y<|im_assistant|>", "[EOS]z", "<|reserved_token_163700|>",
                   "<|im_end", "a" * 25_001, "a" * 20_000 + "\u001c" * 10_000, " " * 25_001 + "x", ("ab " * 9000) + "c" * 26_000, ""]
        pool = (list("abcxyzABCXYZ019'!?.,;:-_ \t\r\n") + ["ſ", "İ", "ǅ", "ʰ", "́", "中", "日", "ひ", "カ", "Ж", "ж",
                "α", "Ω", "١", "３", "Ⅻ", "²", " ", "　", " ", "\u001c", "😀", "​", "\u0085", "<|im_end|>"])
        rnd = random.Random(20261121)
        # Chunking: U+001C is Python-isspace but not White_Space, so only the right set leaves this text uncut.
        # Eight split offsets: a cut that falls on a final token boundary gives the same ids, so one offset can miss.
        for k in range(8):
            corpus.append("\u001c" * (10_000 + k) + "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(20_000)))
        corpus += ["".join(rnd.choice(pool) for _ in range(rnd.randint(1, 40))) for _ in range(20_000)]
        for f in a.text:
            corpus.append(open(f, encoding="utf-8").read())
    with open(a.out, "w") as o:
        for t in corpus:
            h = t.encode("utf-8").hex()
            if not a.codepoints or True:
                o.write("P " + h + " " + ",".join(p.encode("utf-8").hex() for p in rust_pat.findall(t)) + "\n")
            o.write("E " + h + " " + " ".join(map(str, encode(t))) + "\n")
    print(f"wrote {len(corpus)} strings to {a.out}; vocab {n} + 256 specials; regex {regex.__version__}, tiktoken {tiktoken.__version__}")

main()
