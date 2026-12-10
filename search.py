from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from read_pdf import clean_text, split_text

# 1. 读取并切块（复用第 3 课写好的函数）
reader = PdfReader("papers/Caerus.pdf")
full_text = ""
for page in reader.pages:
    full_text += page.extract_text() + "\n"
chunks = split_text(clean_text(full_text))

# 2. 把所有块变成向量
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
chunk_vecs = model.encode(chunks)
print("已向量化", len(chunks), "块")

# 3. 用问题去搜索，取最相近的 3 块
query = "Caerus 的硬件存储开销是多少？"
query_vec = model.encode(query)
scores = model.similarity(query_vec, chunk_vecs)[0]
top = scores.topk(3)

print("\n问题：", query)
for score, idx in zip(top.values, top.indices):
    i = int(idx)
    print(f"\n【第 {i} 块，相似度 {score:.3f}】")
    print(chunks[i][:300])