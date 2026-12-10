import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# 聊天记录：用一个列表保存所有对话
messages = [
    {"role": "system", "content": "你是一位耐心的计算机体系结构助教，回答简洁。"}
]

print("开始聊天，输入 q 退出")
while True:
    user_input = input("\n你：")
    if user_input.strip().lower() == "q":
        break

    # 把你说的话加入聊天记录
    messages.append({"role": "user", "content": user_input})

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=messages,  # 每次都把完整的聊天记录发给模型
    )
    reply = response.choices[0].message.content

    # 把 AI 的回答也加入聊天记录
    messages.append({"role": "assistant", "content": reply})
    

    print("AI：", reply)
    print(f"[本轮 token：输入 {response.usage.prompt_tokens}，输出 {response.usage.completion_tokens}]")