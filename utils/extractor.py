import re
import argparse
import fitz  # PyMuPDF
import pandas as pd
import yake

# ---------- 文本读取与清洗 ----------
def load_pdf_text(path: str) -> str:
    doc = fitz.open(path)
    blocks = []
    for page in doc:
        # 取块文本，尽量保留段落结构
        blocks += [b[4] for b in page.get_text("blocks")]
    text = "\n".join(t for t in blocks if t and t.strip())
    return text

def clean_text(text: str) -> str:
    # 合并连字符断行：hyphen-\nation -> hyphenation
    text = re.sub(r'-\s*\n\s*', '', text)
    # 统一换行，按空行切段
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]

    def is_noise(p: str) -> bool:
        pl = p.lower().strip()
        # 短行/图表题注/参考文献等噪声
        if len(p.split()) < 5:
            return True
        if re.match(r'^(references|acknowledg(e)?ments?)\b', pl):
            return True
        if re.match(r'^(figure|table)\s*\d+[:.]', pl):
            return True
        # 参考文献条目（年份+页码等特征，简单启发式）
        if re.search(r'\(\d{4}\)\.?', p):
            # 但不要误杀正文：仅当整段很像文献条目时
            if len(p) < 200:
                return True
        return False

    paras = [p for p in paras if not is_noise(p)]
    text = "\n\n".join(paras)
    # 统一大小写到小写，便于计数
    return text

# ---------- 术语抽取（YAKE） ----------
def extract_terms(text: str, topk=150, max_ngram=4, lang="en"):
    kw = yake.KeywordExtractor(
        lan=lang, n=max_ngram, top=topk,
        dedupLim=0.9,      # 去重阈值
        dedupFunc='seqm',  # 序列匹配去重
        windowsSize=1
    )
    # 返回 list[(term, score)]
    return kw.extract_keywords(text)

# ---------- 精确计数（整词/整短语匹配） ----------
def count_phrases(text: str, terms_scores):
    """
    text: 已清洗并转小写的全文
    terms_scores: list[(term, score)]  —— YAKE 输出
    返回 DataFrame(term, count, yake_score)
    """
    norm = text.lower()
    rows = []
    seen = set()
    for term, score in terms_scores:
        t = term.lower().strip()
        if not t or t in seen:
            continue
        seen.add(t)
        # 使用“整词边界”计数；短语中若有非字母数字字符，re.escape 保护
        patt = r'(?<!\w)' + re.escape(t) + r'(?!\w)'
        cnt = len(re.findall(patt, norm))
        if cnt > 0:
            rows.append({"term": t, "count": cnt, "yake_score": score})
    df = pd.DataFrame(rows)
    if not df.empty:
        # 按出现次数降序，同频时按 yAkE 分数升序（分数越小越重要）
        df = df.sort_values(["count", "yake_score"], ascending=[False, True], ignore_index=True)
    return df

# ---------- 可选：仅统计给定术语表（如 AI 领域术语） ----------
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
    ap = argparse.ArgumentParser(description="Count key scientific term frequencies from a single PDF.")
    ap.add_argument("--pdf", required=True, help="路径：单篇论文 PDF")
    ap.add_argument("--out", default="term_counts.csv", help="输出 CSV 路径")
    ap.add_argument("--lang", default="en", help="YAKE 语言（英文=en，中文=zh）")
    ap.add_argument("--topk", type=int, default=200, help="抽取术语数量上限")
    ap.add_argument("--max_ngram", type=int, default=4, help="最大短语长度（词数）")
    ap.add_argument("--min_count", type=int, default=1, help="仅保留出现次数≥min_count 的术语")
    ap.add_argument("--lexicon", default=None, help="可选：术语表txt（每行一个术语），仅统计这些术语")
    args = ap.parse_args()

    raw = load_pdf_text(args.pdf)
    cleaned = clean_text(raw)
    terms_scores = extract_terms(cleaned, topk=args.topk, max_ngram=args.max_ngram, lang=args.lang)
    df = count_phrases(cleaned, terms_scores)

    if df.empty:
        print("未抽取到有效术语。")
        return

    # 过滤最小计数
    df = df[df["count"] >= args.min_count].reset_index(drop=True)

    # 可选：只保留给定术语表
    if args.lexicon:
        df = filter_by_lexicon(df, args.lexicon)

    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"✅ Done. Saved to: {args.out}")
    print(df.head(20))

if __name__ == "__main__":
    main()
