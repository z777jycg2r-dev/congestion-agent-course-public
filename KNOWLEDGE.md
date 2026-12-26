# 交通知识库与检索验收

## 可以怎样问

从侧栏打开「研判知识库」，或直接在聊天里问「PeMS 如何识别瓶颈」「什么是交通流量」「Graph WaveNet 和 DCRNN 有什么区别」。在问题前加「知识库：」可以显式搜索。英文可用 KB 加冒号。点击回答标题查看知识卡，再点击卡片下方来源检查原文或计算代码。

试问「洛杉矶101附近哪里比较慢」，选 101 后问「红圈是什么意思」，再补 2012-05-13。追问「刚才那里是不是出了车祸」时应引用已算出的 45.56 mph，提示没有事故标签。再问「那第二天呢」仍应查询 101。

先问“知识库里匝道控制是怎么缓解拥堵的”，再问“对比一下它和信号配时的适用条件”。前一轮来源单独存入会话，可用于第二轮比较。指标解释和重新查数分别处理。道路周环比的措施可由[图谱](engine/diagnostic_advice.py)追溯至知识卡与所需证据。错峰为项目整理的候选方案，未验证实施效果。

## 数据与来源

知识库共有 28 张中英越说明卡和 5 条治理措施。措施由现有措施工具检索。卡片是项目整理的简明摘要，部分解释同时说明本站限制。外部文献不为本站的实际观测结果背书。线上不请求外部文献网站。

- [加州政府 PeMS 技术资料](https://github.com/cagov/caldata-mdsa-caltrans-pems/tree/main/docs/data) 用于瓶颈、延误、VMT/VHT、检测器质量与插补。
- [FHWA CARMA](https://github.com/usdot-fhwa-stol/carma-platform) 用于事故消息、协同匝道汇入和场景说明，未接入实时事故流。
- [Eclipse SUMO](https://github.com/eclipse-sumo/sumo/tree/main/docs/web/docs/Simulation) 用于流量、密度和信号控制。
- [DCRNN](https://github.com/liyaguang/DCRNN)、[Graph WaveNet](https://github.com/nnzhan/Graph-WaveNet) 和 [SAITS](https://github.com/WenjieDu/SAITS) 用于方法说明。没有把模型估计当作实测值。

## 检索和生成

1. 问答入口检查是否属于知识解释。明确的历史数值请求由数据工具处理。询问是否有车祸时只能说明证据边界。
2. engine/retrieval.py 先确认明确提到的概念，未命中明确主题时才扩展同义词。SQLite FTS5 以 BM25 检索。另一条路径将查询投影至离线生成的 32 维 LSA 空间，在 28 张卡上精确计算余弦相似度。
3. 各取最多 8 项，按倒数排名融合，再按向量相似度和标题、别名的 IDF 加权覆盖率排序。分值用于相对排序，不是概率。低匹配不强行作答。trace.ranking 可查看各项信号。
4. engine/grounded.py 使用抽取式 RAG。只有多条候选且已有可用模型时调用模型选材。模型只能提交候选编号和原句，不允许自行提供链接和新数字。涉及因果和统计口径时完整展示卡片限制。模型超时、伪造引用或 JSON 错误均回退到本地资料。未配置模型时也能检索。自由生成、BGE 或 E5 神经向量模型和交叉编码器未启用。
5. engine/direct_queries.py 保留已选道路和日期。知识问答标注 query_executed=false，前轮数值标作上次查询。

## 维护

首次开发请在仓库根目录运行 `python prepare.py`。修改知识条目后按下面的顺序更新索引及随源码提供的向量。仅重建向量时需要安装 scikit-learn。

```sh
python -m pip install scikit-learn
python build_evidence.py
OPENBLAS_NUM_THREADS=1 python build_knowledge.py
cp data/topic_vectors.npz resources/topic_vectors.npz
python -m pytest -q test_knowledge.py
```

42 个中英越回归问句见 test_knowledge.py。用同一套新增资料对比，BM25 首位命中 29 个，前三命中 38 个。混合检索首位和前三均命中 42 个。问句参与过开发，结果只用于回归。真实模型调用需要另外校验。本地模型超时及错误输出测试使用模拟客户端。
