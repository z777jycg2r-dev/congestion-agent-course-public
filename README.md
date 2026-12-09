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

## 按需预测下一时段车流量

在问答框或 `/api/ask` 的 `q` 字段输入以下任一示例。最后一行是同一观测点按时间排序、无缺口的连续五分钟车辆计数。这些数值由提问者提供，单位为辆。

```text
预测下一时刻交通量
每5分钟车流量：18,21,19,23,25

公式：mean(3)
每5分钟车流量：18,21,19,23,25

按最近两个时段的均值预测
每5分钟车流量：18,21,19,23,25

在线服务
每5分钟车流量：18,21,19,23,25
```

第一例沿用上一时段车辆数。第二例直接执行公式。第三例需要已配置的语言模型，模型只接收方法说明，生成由后端解释的算术表达式。支持 lag(n)、mean(n)、数值和四则运算。返回值包含执行路径、公式及最多最近 24 个可检验时段的滚动回测 MAE，每次回测只读取之前的观测。模型生成的方法可通过返回的公式核对。程序每次最多处理 4096 个时段，不需要安装预测库。

第四例需要部署者设置 TRAFFIC_VOLUME_SERVICE 为可信的 HTTPS POST 地址。请求体示例为 `{"counts":[18,21,19,23,25],"interval_minutes":5,"horizon":1}`，服务应返回 `{"prediction":24.0}`。只有显式选择在线服务才会向该地址发送计数；响应中的预测值须为有限非负数。在线模式未计算本地回测误差。
