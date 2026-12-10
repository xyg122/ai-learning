from pathlib import Path
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from read_pdf import clean_text, split_text

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# 打开（或新建）一个存在本地 chroma_db 文件夹里的数据库
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("papers")

# 遍历 papers 文件夹里的所有 PDF
for pdf_path in Path("papers").glob("*.pdf"):
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"
    chunks = split_text(clean_text(full_text))
    vecs = model.encode(chunks)

    collection.upsert(
        ids=[f"{pdf_path.name}-{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=vecs.tolist(),
        metadatas=[{"source": pdf_path.name, "chunk": i} for i in range(len(chunks))],
    )
    print(f"{pdf_path.name}：{len(chunks)} 块")

print("知识库总块数：", collection.count())