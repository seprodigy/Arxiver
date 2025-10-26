import re
import argparse
import fitz  # PyMuPDF
import pandas as pd
import yake
from pathlib import Path

# ========= 写死的黑名单文件路径（相对当前脚本目录）=========
BLACKLIST_FILE = Path(__file__).parent / "blacklist.txt"

# （可选）写死一些正则黑名单，用于更灵活的屏蔽（大小写不敏感）
BLACKLIST_REGEX_PATTERNS = [
    r"^\s*sec(tion)?\b",      # section/sections 等标题词
    r"et\s+al\.?",            # et al.
    r"\bfig(?:ure)?\s*\d+",   # figure/fig + 数字
    r"\btable\s*\d+",         # table + 数字
]

# ---------- 文本读取与清洗 ----------
def load_pdf_text(path: str) -> str:
    doc = fitz.open(path)
    blocks = []
    for page in doc:
        blocks += [b[4] for b in page.get_text("blocks")]
    text = "\n".join(t for t in blocks if t and t.strip())
    return text

def clean_text(text: str) -> str:
    text = re.sub(r'-\s*\n\s*', '', text)           # 合并连字符换行
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]

    def is_noise(p: str) -> bool:
        pl = p.lower().strip()
        if len(p.split()) < 5: return True
        if re.match(r'^(references|acknowledg(e)?ments?)\b', pl): return True
        if re.match(r'^(figure|table)\s*\d+[:.]', pl): return True
        if re.search(r'\(\d{4}\)\.?', p) and len(p) < 200: return True
        return False

    paras = [p for p in paras if not is_noise(p)]
    text = "\n\n".join(paras)
    return text

# ---------- YAKE 抽取 ----------
def extract_terms(text: str, topk=150, max_ngram=4, lang="en"):
    kw = yake.KeywordExtractor(
        lan=lang, n=max_ngram, top=topk,
        dedupLim=0.9, dedupFunc='seqm', windowsSize=1
    )
    return kw.extract_keywords(text)

# ---------- 黑名单（硬编码路径 + 正则） ----------
def load_blacklist_fixed():
    exact = set()
    if BLACKLIST_FILE.exists():
        with open(BLACKLIST_FILE, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                exact.add(s.lower())
    regex_list = [re.compile(p, re.I) for p in BLACKLIST_REGEX_PATTERNS]
    return exact, regex_list

def is_blacklisted(term: str, exact_set: set[str], regex_list: list[re.Pattern]) -> bool:
    t = term.lower()
    if t in exact_set:
        return True
    return any(rp.search(term) for rp in regex_list)

# ---------- 精确计数（整词/整短语匹配） ----------
def count_phrases(text: str, terms_scores, exact_ban: set[str], regex_ban: list[re.Pattern]):
    norm = text.lower()
    rows, seen = [], set()
    for term, score in terms_scores:
        t = term.lower().strip()
        if not t or t in seen:
            continue
        if is_blacklisted(t, exact_ban, regex_ban):
            continue
        seen.add(t)
        patt = r'(?<!\w)' + re.escape(t) + r'(?!\w)'
        cnt = len(re.findall(patt, norm))
        if cnt > 0:
            rows.append({"term": t, "count": cnt, "yake_score": score})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["count", "yake_score"], ascending=[False, True], ignore_index=True)
    return df

# ---------- 缩写 ↔ 全称 处理 ----------
def _initials(s: str) -> str:
    return "".join([w[0] for w in re.findall(r"[A-Za-z]+", s)]).upper()

def extract_abbrev_pairs(text: str):
    pairs = {}
    # full (ABBR)
    for full, abbr in re.findall(r"\b([A-Za-z][A-Za-z0-9 \-\/]{3,})\s*\(\s*([A-Za-z][A-Za-z0-9\-]{2,10})\s*\)", text):
        full_clean = full.strip()
        abbr_clean = abbr.strip().upper()
        if _initials(full_clean) == abbr_clean:
            pairs[abbr_clean.lower()] = full_clean.lower()
    # ABBR (full)
    for abbr, full in re.findall(r"\b([A-Za-z][A-Za-z0-9\-]{2,10})\s*\(\s*([A-Za-z][A-Za-z0-9 \-\/]{3,})\s*\)", text):
        full_clean = full.strip()
        abbr_clean = abbr.strip().upper()
        if _initials(full_clean) == abbr_clean:
            pairs[abbr_clean.lower()] = full_clean.lower()
    return pairs

def count_abbrev(text: str, abbr: str) -> int:
    norm = text.lower()
    patt = r'(?<!\w)' + re.escape(abbr) + r's?' + r'(?!\w)'
    return len(re.findall(patt, norm))

def merge_abbrev_counts(text: str, df_terms: pd.DataFrame, abbr2full: dict,
                        exact_ban: set[str], regex_ban: list[re.Pattern]) -> pd.DataFrame:
    if df_terms is None or df_terms.empty:
        df_terms = pd.DataFrame(columns=["term", "count", "yake_score"])
    df = df_terms.copy()
    df["term"] = df["term"].astype(str)
    term_set = set(df["term"].tolist())

    for abbr_l, full_l in abbr2full.items():
        # 黑名单命中则跳过
        if is_blacklisted(full_l, exact_ban, regex_ban) or is_blacklisted(abbr_l, exact_ban, regex_ban):
            continue

        abbr_cnt = count_abbrev(text, abbr_l)
        if abbr_cnt == 0:
            continue

        if abbr_l in term_set:
            abbr_row = df[df["term"] == abbr_l]["count"].sum()
            abbr_cnt = max(abbr_cnt, int(abbr_row))
            df = df[df["term"] != abbr_l]
            term_set.discard(abbr_l)

        if full_l in term_set:
            df.loc[df["term"] == full_l, "count"] += abbr_cnt
        else:
            df = pd.concat([df, pd.DataFrame([{"term": full_l, "count": abbr_cnt, "yake_score": 1.0}])], ignore_index=True)
            term_set.add(full_l)

    if not df.empty:
        df = df.sort_values(["count", "yake_score"], ascending=[False, True], ignore_index=True)
    return df

# ---------- 可选：仅统计给定术语表 ----------
def filter_by_lexicon(df_terms: pd.DataFrame, lexicon_path: str) -> pd.DataFrame:
    lex = []
    with open(lexicon_path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                lex.append(w.lower())
    lex_set = set(lex)
    return df_terms[df_terms["term"].isin(lex_set)].reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser(description="Count key scientific term frequencies from a single PDF (YAKE + acronym merge + hardcoded blacklist).")
    ap.add_argument("--pdf", required=True, help="路径：单篇论文 PDF")
    ap.add_argument("--out", default="term_counts.csv", help="输出 CSV 路径")
    ap.add_argument("--lang", default="en", help="YAKE 语言（英文=en，中文=zh）")
    ap.add_argument("--topk", type=int, default=200, help="抽取术语数量上限")
    ap.add_argument("--max_ngram", type=int, default=4, help="最大短语长度（词数）")
    ap.add_argument("--min_count", type=int, default=1, help="仅保留出现次数≥min_count 的术语")
    ap.add_argument("--lexicon", default=None, help="可选：术语表txt（每行一个术语），仅统计这些术语")
    ap.add_argument("--merge_abbrev", action="store_true", help="合并缩写与全称（如 reinforcement learning = rl）")
    args = ap.parse_args()

    raw = load_pdf_text(args.pdf)
    cleaned = clean_text(raw)

    # 加载硬编码黑名单
    exact_ban, regex_ban = load_blacklist_fixed()

    terms_scores = extract_terms(cleaned, topk=args.topk, max_ngram=args.max_ngram, lang=args.lang)
    df = count_phrases(cleaned.lower(), terms_scores, exact_ban, regex_ban)

    if args.merge_abbrev:
        pairs = extract_abbrev_pairs(cleaned)
        df = merge_abbrev_counts(cleaned, df, pairs, exact_ban, regex_ban)

    if df.empty:
        print("未抽取到有效术语。")
        return

    # 过滤最小计数
    df = df[df["count"] >= args.min_count].reset_index(drop=True)

    if args.lexicon:
        df = filter_by_lexicon(df, args.lexicon)

    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"✅ Done. Saved to: {args.out}")
    print(df.head(20))

if __name__ == "__main__":
    main()


