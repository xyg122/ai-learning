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


# 固定格式：明确规定每个字段的名字和写法
system_prompt = f"""你是信息提取助手,用中文输出
只输出 JSON，必须严格使用下面这些字段：
{{
  "problem": "研究问题，一句话",
  "method": "用了什么方法",
  "result": "主要结论或效果，有数字的话尽量保留数字",
  "keywords": "关键词，尽量用英文逗号分隔",
}}"""

notices = [
    """Most modern memory prefetchers rely on spatio-temporal
locality to predict the memory addresses likely to be accessed
by a program in the near future. Emerging workloads, however,
make increasing use of irregular data structures, and thus
exhibit a lower degree of spatial locality. This makes them less
amenable to spatio-temporal prefetchers.
In this paper, we introduce the concept of Semantic Locality,
which uses inherent program semantics to characterize access
relations. We show how, in principle, semantic locality can
capture the relationship between data elements in a manner
agnostic to the actual data layout, and we argue that semantic
locality transcends spatio-temporal concerns.
We further introduce the context-based memory prefetcher,
which approximates semantic locality using reinforcement
learning. The prefetcher identifies access patterns by apply-
ing reinforcement learning methods over machine and code
attributes, that provide hints on memory access semantics.
We test our prefetcher on a variety of benchmarks that em-
ploy both regular and irregular patterns. For the SPEC 2006
suite, it delivers speedups as high as 2.8× (20% on average)
over a baseline with no prefetching, and outperforms leading
spatio-temporal prefetchers. Finally, we show that the context-
based prefetcher makes it possible for naive, pointer-based
implementations of irregular algorithms to achieve perfor-
mance comparable to that of spatially optimized code.""" ,
    """Past research has proposed numerous hardware prefetching tech-
niques, most of which rely on exploiting one specific type of pro-
gram context information (e.g., program counter, cacheline address,
or delta between cacheline addresses) to predict future memory
accesses. These techniques either completely neglect a prefetcher’s
undesirable effects (e.g., memory bandwidth usage) on the overall
system, or incorporate system-level feedback as an afterthought to a
system-unaware prefetch algorithm. We show that prior prefetchers
often lose their performance benefit over a wide range of workloads
and system configurations due to their inherent inability to take
multiple different types of program context and system-level feed-
back information into account while prefetching. In this paper, we
make a case for designing a holistic prefetch algorithm that learns
to prefetch using multiple different types of program context and
system-level feedback information inherent to its design.
To this end, we propose Pythia, which formulates the prefetcher
as a reinforcement learning agent. For every demand request, Pythia
observes multiple different types of program context information
to make a prefetch decision. For every prefetch decision, Pythia
receives a numerical reward that evaluates prefetch quality under
the current memory bandwidth usage. Pythia uses this reward to
reinforce the correlation between program context information and
prefetch decision to generate highly accurate, timely, and system-
aware prefetch requests in the future. Our extensive evaluations
using simulation and hardware synthesis show that Pythia outper-
forms two state-of-the-art prefetchers (MLOP and Bingo) by 3.4%
and 3.8% in single-core, 7.7% and 9.6% in twelve-core, and 16.9% and
20.2% in bandwidth-constrained core configurations, while incur-
ring only 1.03% area overhead over a desktop-class processor and
no software changes in workloads. The source code of Pythia can be
freely downloaded from https://github.com/CMU-SAFARI/Pythia.""" ,
    """Abstract—Data prefetching is a technique that plays a crucial
role in modern high-performance processors by hiding long
latency memory accesses. Several state-of-the-art hardware
prefetchers exploit the concept of deltas, defined as the difference
between the cache line addresses of two demand accesses.
Existing delta prefetchers, such as best offset prefetching (BOP)
and multi-lookahead prefetching (MLOP), train and predict
future accesses based on global deltas. We observed that the
use of global deltas results in missed opportunities to anticipate
memory accesses.
In this paper, we propose Berti, a first-level data cache
prefetcher that selects the best local deltas, i.e., those that
consider only demand accesses issued by the same instruction.
Thanks to a high-confidence mechanism that precisely detects
the timely local deltas with high coverage, Berti generates
accurate prefetch requests. Then, it orchestrates the prefetch
requests to the memory hierarchy, using the selected deltas.
Our empirical results using ChampSim and SPEC CPU2017
and GAP workloads show that, with a storage overhead of just
2.55 KB, Berti improves performance by 8.5% compared to a
baseline IP-stride and 3.5% compared to IPCP, a state-of-the-
art prefetcher. Our evaluation also shows that Berti reduces
dynamic energy at the memory hierarchy by 33.6% compared
to IPCP, thanks to its high prefetch accuracy."""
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
    print(f"问题：{data['problem']} 方法： {data['method']} | 结果：{data['result']}  | 关键词: {data['keywords']}")