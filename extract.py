import os
import json
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

text = "12.9号（周三）19:30在A座307开研讨会。报告人：柳霄，报告题目：SPABM: On-Chip Multicast Routing with Selective Partition-Guided Adaptive Branching"

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {"role": "system", "content": "你是信息提取助手。只输出 JSON，不要输出任何其他文字。"},
        {"role": "user", "content": f"从下面这段话中提取：时间、地点、事件、负责人、需要准备的东西。\n\n{text}"},
    ],
    response_format={"type": "json_object"},  # 要求模型必须返回 JSON
)

raw = response.choices[0].message.content
print("AI 原始输出：", raw)

data = json.loads(raw)  # 把文字转换成 Python 能直接使用的字典
print("\n程序读取到的地点：", data.get("地点"))
print(type(raw))
print(type(data))