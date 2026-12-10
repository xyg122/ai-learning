import os
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

print("正在启动，请稍候……")
# 负责"答"的大语言模型
llm = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
# 负责"找"的 Embedding 模型和数据库
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("papers")

SYSTEM_PROMPT = """你是论文问答助手。请只根据【参考资料】回答问题，用中文作答。
要求：
1. 每个关键信息后面标注出处，格式为 [文件名 第N块]。
2. 如果参考资料里没有答案，就直接说"资料中没有找到相关信息"，不要自己编造。"""

print("启动完成！输入问题开始提问，输入 q 退出")

while True:
    question = input("\n问题：")
    if question.strip().lower() == "q":
        break

    # ① ② 检索：找最相关的 5 块
    query_vec = embed_model.encode(question).tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=5)

    # ③ 把检索到的块拼成"参考资料"
    context = ""
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context += f"[{meta['source']} 第{meta['chunk']}块]\n{doc}\n\n"

    # ④ 交给 DeepSeek 回答
        stream = llm.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【参考资料】\n{context}\n【问题】\n{question}"},
        ],
        stream=True,   # 开启流式输出
    )

    print("\n回答：", end="")
    for chunk in stream:
        piece = chunk.choices[0].delta.content
        if piece:
            print(piece, end="", flush=True)
    print()