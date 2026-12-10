import chromadb
from sentence_transformers import SentenceTransformer

embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("papers")

target = "Caerus.pdf-81"
questions = [
    "Pythia 的存储开销是多少？",
    "Pythia storage overhead",
    "Berti+Pythia 的硬件开销是多少？",
]

for q in questions:
    vec = embed_model.encode(q).tolist()
    # 让数据库返回全部 325 块的排名
    results = collection.query(query_embeddings=[vec], n_results=collection.count())
    ids = results["ids"][0]
    rank = ids.index(target) + 1
    print(f"\n问题：{q}")
    print(f"  第 81 块排在第 {rank} 名（共 {len(ids)} 块）")
    print(f"  前 5 名：{ids[:5]}")