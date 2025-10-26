# minimal_fetch.py
import arxiv

search = arxiv.Search(
    query='(ti:"diffusion policy" OR abs:"robot manipulation") AND (cat:cs.RO OR cat:cs.LG)',
    max_results=50,
    sort_by=arxiv.SortCriterion.SubmittedDate,
    sort_order=arxiv.SortOrder.Descending,
)

client = arxiv.Client(num_retries=3, delay_seconds=2.0)

for i, r in enumerate(client.results(search), 1):
    print(f"[{i}] {r.title}  ({r.published.date()})")
    print("   id:", r.entry_id)
    print("   pdf:", r.pdf_url, "\n")

# 下载第 1 篇到 downloads/ 目录
for r in client.results(search):
    r.download_pdf(dirpath="C:/Users/zzrws/Desktop/Arxiver/downloads")
    break
