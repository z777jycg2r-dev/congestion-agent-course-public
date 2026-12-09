# 交通拥堵研判智能体

本仓库提供课程项目组同意公开的源码。使用和再分发条件见 LICENSE。包含问答、看板、地图与预测回放代码，默认演示可用程序生成的模拟数据。

## 本地运行

使用 Python 3.10 或以上版本，在项目目录运行以下命令。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python agent_web.py --data synthetic --no-llm --host 127.0.0.1 --port 8080
```

打开 http://127.0.0.1:8080/ 。通过 HTTP 调用问答的例子如下。

```sh
curl -H 'Content-Type: application/json' --data '{"q":"这份数据覆盖什么时间？","lang":"zh"}' http://127.0.0.1:8080/api/ask
```

## 接入自己的数据和模型

交通接口可以使用本地 JSON 文件或启动时从 HTTPS 接口获取的一批记录。数据中需要道路编号、道路名称、时间戳和拥堵指数，速度可选。请核对来源的时间、单位与指数定义。示例假定 JSON 数组位于 data.rows。

```sh
python agent_web.py --data json --feed https://example.org/traffic.json --city 示例城市 --records-path data.rows --field-map '{"road_id":"id","road_name":"name","timestamp":"time","congestion_index":"index","speed":"speed"}' --no-llm
```

数据源需要 Bearer 鉴权时，在服务进程环境中设置 TRAFFIC_API_TOKEN。兼容 Chat Completions 的模型通过 LLM_PROVIDER=openai-compatible、LLM_BASE_URL、LLM_MODEL、LLM_API_KEY 配置，可参考 .env.example。密钥放在托管平台的私密配置或本机 .env，真实配置文件请留在版本库外。WSGI 入口为 wsgi_app:application；模拟数据模式可设 TRAFFIC_DATA=synthetic、SJTU_LLM=0。

## 可选的历史数据

本包只包含源码。使用洛杉矶真实数据、预测精度及地图图层时，需自行取得有权使用的 METR-LA、点位、按原实验格式生成的预测结果与地图数据。可选的地图快照位置为 data/la_map_snapshot.json，结构与原 LA 地图的 DATA 对象相同。实验入口位于 experiments/speed_replay 和 experiments/day_ahead_volume，实验还使用 scikit-learn、matplotlib，流量实验另用 pandas。未提供回放文件时，界面无法展示对应的历史预测和精度。

## 上传自己的 CSV 后提问

从首页选择 UTF-8 CSV。必填表头为 road_id、road_name、timestamp、congestion_index，可选 speed 和 congestion_mileage。时间使用 ISO 8601，无时区时间按 UTC+8 解释，本版分析槽宽为 15 分钟。空白可选数值作为缺失值，清洗报告提供丢弃行的原始行号和原因。

上传成功后当前标签页自动选用这份数据。刷新可继续提问，选择“切回默认数据”可恢复原来的数据源。上传数据使用独立的确定性分析引擎；日期覆盖和可用计算取决于实际观测。无需长轮询。上传副本与问答记忆保存在服务进程内，部署时使用单 worker，重启后需重新上传。每个进程最多保留五份数据（含正在上传的预留名额），单份上限 10 MiB、十万条记录。

接口 POST /api/upload 接收 multipart 字段 file。使用响应中的 dataset_id 查询时，在 POST /api/ask 的 JSON 中传 dataset_id，在 X-Dataset-Token 请求头中传回 access_token。访问令牌只应交给数据拥有者。此版本面向可信使用者共享的单进程服务；开放注册、用户配额和跨进程存储仍需由部署方提供。
