from pypdf import PdfReader
import re

def clean_text(text):
    text = text.replace("-\n", "-")    # memory-\nintensive → memory-intensive
    text = text.replace("\n", " ")     # 排版换行变成空格，把被折断的行接回去
    text = re.sub(r"\s+", " ", text)   # 把连续的多个空白合并成一个空格
    return text

def split_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):                  # 剩下的不够一块了，收尾
            chunks.append(text[start:].strip())
            break
        cut = text.rfind(". ", start + chunk_size // 2, end)
        if cut != -1:
            end = cut + 1                     # 只在句号处切
        chunks.append(text[start:end].strip())
        start = end - overlap
        start = text.find(" ", start) + 1     # 起点往后挪到下一个空格之后，避免半个单词
    return chunks

if __name__ == "__main__":
    reader = PdfReader("papers/Caerus.pdf")   # 改成你的文件名

    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"

    print("总页数：", len(reader.pages))
    print("全文字符数：", len(full_text))
    print("粗略估算 token 数：", len(full_text) // 4)
    chunks = split_text(clean_text(full_text))
    print("\n切成了", len(chunks), "块")
    print("----- 第 3 块 -----")
    print(chunks[2])