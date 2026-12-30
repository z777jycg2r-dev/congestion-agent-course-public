# 交通拥堵研判智能体 · METR-LA

从洛杉矶 207 个测点的历史速度观测中查询路况、比较日期、回看地图。支持中文、英文、越南语。数据覆盖 2012 年 3 月 1 日至 6 月 27 日，速度沿用项目的 mph 假设。原文件未标明时区和单位。本站没有实时路况。

**从这里开始**　[网页编排与工具注册](agent_web.py) · [数据与定标](engine/adapters.py) · [预测回测](engine/forecast.py) · [聊天页面](static/index.html) · [架构说明](LA_ARCHITECTURE.md) · [测试](tests/) · [多轮对话契约测试](tests/test_turn_contracts.py)

## 在本机运行

在仓库页面点击 **Code → Download ZIP**，解压后进入含有本文件的目录。需要提交改动的同学也可以用 Git 克隆仓库。以下 Bash 命令使用 Python 3.13。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python agent_web.py --data metr-la --no-llm --host 127.0.0.1 --port 8080
```

打开 [本地网站](http://127.0.0.1:8080/)。离线启动可查看地图、看板和[历史台账](http://127.0.0.1:8080/recurrence)。普通聊天需要下方的 DeepSeek 配置，否则问答接口返回 HTTP 503。首次运行时，`prepare.py` 会用仓库数据建立本地 SQLite 索引。已有索引会保留，修改观测数据或知识条目后可用 `python build_evidence.py` 重建。

## 使用 DeepSeek 测试多轮对话

按 Ctrl+C 停止离线服务。在同一个 Bash 窗口运行以下命令，按提示输入自己的密钥。调用会产生费用。请勿将密钥、诊断文件或会话数据库提交到仓库。

```bash
export LLM_PROVIDER=deepseek DEEPSEEK_MODEL=deepseek-flash
read -rsp "DeepSeek API key: " DEEPSEEK_API_KEY
echo
export DEEPSEEK_API_KEY
python agent_web.py --data metr-la --host 127.0.0.1 --port 8080
```

可以按顺序试试下面的追问。

1. “5 月最堵的三天”获取日期排名。
2. “第一和第三差多少”读取上一轮的实测结果。
3. “切换到越南语”更改浏览器的语言偏好，刷新后仍生效。
4. “用英语回答这条，哪些天更快”只临时换一次语言。下一轮恢复越南语。选择 Auto 后按提问语言回答。

### 道路拥堵研判演示

接入模型后，可以把这三句合成一条，也可以在同一对话中逐句追问。

1. 最近一周哪些道路的拥堵情况恶化最明显？
2. 主要发生在什么时段？
3. 有哪些可行的疏导措施？

继续问“改看每天 17 点到 19 点，重新排前两条路”，再问“只给第一名两条建议，先别开地图”。点开“依据与导出”可以核对时段、样本数、配对差值和措施来源。

本例比较数据末尾的两个完整七天。按最近道路名称给测点分组，以配对均速下降作为拥堵变化线索。问 W1/W0 指数时，使用全部 207 个测点、119 天的有效五分钟速度定标。默认对比 4 月 30 日至 5 月 6 日和 5 月 7 日至 13 日的同点、同星期、同刻钟均速对应的分数。两周有足够有效配对的 202 个测点参与排名。详见[计算与决策边界](LA_ARCHITECTURE.md#道路周环比与疏导措施)。

回测档案中的梯度提升树分别预测速度和相对降速率。每个测点的参考速度取最初 60 天有效 15 分钟均速的 P85，训练与留出期分离。周度相对降速率的参考期则随选定周变化，固定在比较前的 60 天。两种参考日期在相应工具的返回值中可查。

升级时请在新目录准备数据。旧目录中的向量索引和 SQLite 库对应旧知识卡，不能覆盖新版随附的索引。

[多轮执行过程](LA_ARCHITECTURE.md#查询条件和展示范围)说明了原榜、当前选路、试算和页面跳转的区别。排查时请同时核对本轮条件、实际工具、返回数字、页面正文和最终网址。

## 修改和验证

从 `main` 新建分支，修改后提交 Pull Request。没有写入权限时可以先 Fork。旧版预测回放保存在[历史版本](https://github.com/z777jycg2r-dev/congestion-agent-course-public/tree/627e3740e24c413a082da8dc552991171327f16a)。

网页可以上传 CSV 查看本地概览，包括时间范围、记录数和平均拥堵指数。每份最多 10 MiB，数据在当前服务进程中暂存 30 分钟，重启或切换进程可能需要重新上传。完整对话、排名和地图使用默认的 METR-LA 数据。部署时可设置 `SESSION_DB` 指向可写的独立 SQLite 文件，用于保存 METR-LA 会话。多个进程需要共享同一文件系统并支持 POSIX 文件锁。

用 `python tools/codebuild_fingerprint.py .` 核对构建，完整运行目录应显示 `107 / 107`。指纹计入本机生成的 `data/evidence.sqlite` 文件。SQLite 版本或页布局不同可能得到不同指纹。核对源码版本请使用 Git 提交号，核对数据请检查来源与逐小时汇总。本版包含 31 张知识卡，其中新增 3 张项目说明卡。标准索引包含 591,192 条测点小时记录、6,519,002 个有效速度样本。

### 构建 `d8fe9fb110c7` 的测试基准

历史指数按全库有效速度的 P5 和 P95 定标，分别约为 25.625 和 68.889 mph。15 分钟分组、默认比较周、沿线配对和 P85 预测模型保持原有口径。知识库原有 28 张卡，新增项目架构、全库定标和 P85 参考期 3 张说明卡。

以下命令运行保留的历史测试。由于定标期和排名精度已变，原基准有 23 项不匹配，涉及分数、名次、缺测样本位置和指数回测误差。新基准在独立目录按原始 HDF5 复算并执行，2,189 项通过，未降低容差。两种基准的结果应分开记录。

```bash
python -m pip install pytest
python -m pytest -q
```

启动真实模型服务后，可在另一个终端激活同一虚拟环境并执行下面的命令。它会调用模型，在临时目录生成本地测试报告。

```bash
python verify_conversation.py --base http://127.0.0.1:8080 --report /tmp/traffic-conversation.json
```

数据来源及检索方法见 [KNOWLEDGE.md](KNOWLEDGE.md)。使用和再分发条件见 [LICENSE](LICENSE)，第三方依赖和数据遵循各自的许可。
