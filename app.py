import os
import chromadb
import gradio as gr
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

llm = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
collection = chromadb.PersistentClient(path="chroma_db").get_collection("papers")

SYSTEM_PROMPT = """你是论文问答助手。请只根据【参考资料】回答问题，用中文作答。
要求：
1. 每个关键信息后面标注出处，格式为 [文件名 第N块]。
2. 如果参考资料里没有答案，就直接说"资料中没有找到相关信息"，不要自己编造。"""


def answer(question, history):
    # 检索
    query_vec = embed_model.encode(question).tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=5)

    context = ""
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context += f"[{meta['source']} 第{meta['chunk']}块]\n{doc}\n\n"

    # 生成（流式）
    stream = llm.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【参考资料】\n{context}\n【问题】\n{question}"},
        ],
        stream=True,
    )

    text = ""
    for chunk in stream:
        piece = chunk.choices[0].delta.content
        if piece:
            text += piece
            yield text


demo = gr.ChatInterface(
    fn=answer,
    title="预取论文问答助手",
    description="基于 IPCP、Caerus、PPF 三篇论文回答问题，并标注出处",
)
demo.launch()