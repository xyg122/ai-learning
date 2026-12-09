import os
import json
from datetime import date
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

today = date.today().isoformat()  # 今天的日期，比如 2026-12-09

# 固定格式：明确规定每个字段的名字和写法
system_prompt = f"""你是信息提取助手。今天是 {today}。
只输出 JSON，必须严格使用下面这些字段：
{{
  "date": "YYYY-MM-DD 格式的具体日期，根据今天的日期换算",
  "time": "HH:MM，24 小时制",
  "location": "地点",
  "event": "事件",
  "owner": "负责人，没有就填 null",
  "todo": ["需要准备的东西，没有就填空列表"]
}}"""

notices = [
    "明天下午3点在实验楼302开组会，记得带上周的实验数据，张老师主持。",
    "后天上午十点，图书馆三楼报告厅有一场 AI Agent 讲座，需要提前在小程序报名。",
    "周五晚上7点半班级聚餐，地点在学校东门的川菜馆，班长负责订位，每人带50元。",
]

for notice in notices:
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": notice},
        ],
        response_format={"type": "json_object"},
    )
    data = json.loads(response.choices[0].message.content)
    print(f"{data['date']} {data['time']} | {data['event']} @ {data['location']} | 负责人: {data['owner']} | 准备: {data['todo']}")