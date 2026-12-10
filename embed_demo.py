from sentence_transformers import SentenceTransformer

# 加载一个支持中英文等多种语言的向量化模型（第一次运行会自动下载，约 470MB）
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

sentences = [
    "Berti requires a storage overhead of just 2.55 KB.",
    "The hardware budget of the prefetcher is small.",
    "Caerus gains a geomean speedup of 8.3%.",
    "I had noodles for lunch today.",
]
query = "这个预取器需要多少存储空间？"

# 把文字变成向量
sentence_vecs = model.encode(sentences)
query_vec = model.encode(query)

print("每句话变成了多少个数字：", len(query_vec))
print("问题向量的前 5 个数字：", query_vec[:5])

# 计算问题和每句话的相似度（越接近 1 越相似）
scores = model.similarity(query_vec, sentence_vecs)[0]

print("\n问题：", query)
for sentence, score in zip(sentences, scores):
    print(f"{score:.3f}  {sentence}")