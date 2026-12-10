import time
import chromadb
from sentence_transformers import SentenceTransformer

print("正在启动，请稍候……")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("papers")
print("启动完成！输入问题开始搜索，输入 q 退出")

while True:
    query = input("\n问题：")
    if query.strip().lower() == "q":
        break

    t0 = time.perf_counter()
    query_vec = model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=3)
    t1 = time.perf_counter()

    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        print(f"\n【{meta['source']} 第 {meta['chunk']} 块】")
        print(doc[:300])
    print(f"\n（本次搜索用时 {t1 - t0:.2f} 秒）")