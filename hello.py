import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # 读取 .env 文件里的内容

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {"role": "user", "content": "用一句话介绍你自己"}
    ],
)

print(response.choices[0].message.content)
print("实际调用的模型：", response.model)