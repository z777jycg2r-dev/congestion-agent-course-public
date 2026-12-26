"""Original multilingual summaries. External methods are examples, not observations."""

CAL = "https://github.com/cagov/caldata-mdsa-caltrans-pems/blob/main/docs/data/"
CARMA = "https://github.com/usdot-fhwa-stol/carma-platform/blob/develop/"
SUMO = "https://github.com/eclipse-sumo/sumo/blob/main/docs/web/docs/Simulation/"
PERF = CAL + "performance-calcs.md"
NOTES = {}


def note(key, terms, source, url, zh, en, vi):
    NOTES[key] = dict(
        terms=terms,
        href=url,
        i18n={
            lang: (title, body, source)
            for lang, (title, body) in zip(("zh", "en", "vi"), (zh, en, vi))
        },
    )


note(
    "cause",
    "为什么这么慢 跑不快 塞车 为啥堵车 拥堵成因 堵塞 缓行 车速骤降 开不动 诱因 降速 原因 变慢 堵成这样 走不动 why slow slowdown causes congestion vì sao kẹt xe nguyên nhân",
    "FHWA · CARMA research scenarios",
    CARMA + "README.md",
    (
        "为什么车速会下降",
        "速度记录只能说明车辆变慢。可能原因包括需求集中、施工占道、天气变化或事故。先比较其他日期同一时段，再核对同地点的事件、施工和气象记录。单凭速度无法确认事故。",
    ),
    (
        "Why traffic slows",
        "Demand peaks, work zones, weather and incidents are hypotheses. Compare the same hour across days and check local event logs. Speed alone cannot confirm a crash.",
    ),
    (
        "Vì sao xe đi chậm",
        "Nhu cầu cao, thi công, thời tiết và sự cố đều là giả thuyết. So sánh cùng giờ qua nhiều ngày và kiểm tra nhật ký. Tốc độ không chứng minh tai nạn.",
    ),
)

note(
    "incident",
    "怎么确认事故 车祸 撞车 追尾 交通事故 封路 异常事件 发生事故 出事故 crash detection lane closure tai nạn",
    "FHWA · CARMA traffic incident parser",
    CARMA + "traffic_incident_parser/README.md",
    (
        "如何核实事故",
        "当前速度数据没有事故标签，不能确认是否发生车祸。需核对时间、行驶方向和事件位置。FHWA 的 CARMA 示例从外部事件消息读取封闭车道的几何范围。",
    ),
    (
        "Verifying an incident",
        "These speeds have no crash labels. Match time, direction and location to event records. CARMA uses external incident messages for lane closures.",
    ),
    (
        "Xác minh sự cố",
        "Dữ liệu tốc độ không có nhãn tai nạn. Cần đối chiếu thời gian, hướng và vị trí với thông báo sự cố như cách CARMA xử lý làn đóng.",
    ),
)

note(
    "bottleneck",
    "瓶颈识别 卡脖子 堵点 瓶颈路段 bottleneck detection nút thắt",
    "Caltrans PeMS · Bottlenecks",
    CAL + "bottlenecks.md",
    (
        "瓶颈怎么判定",
        "PeMS 示例要求站距小于 3 英里、同期站间速度下降至少 20 mph、下游站速度低于 40 mph，连续 7 个五分钟时点中至少 5 个满足降速条件。单站最慢小时不足以判定瓶颈。",
    ),
    (
        "Bottleneck test",
        "PeMS uses stations under 3 miles apart, a drop of at least 20 mph and downstream speed below 40 mph, with a drop in at least 5 of 7 consecutive five-minute observations. A single slow hour is insufficient.",
    ),
    (
        "Nhận diện nút thắt",
        "PeMS dùng khoảng cách dưới 3 dặm, giảm ít nhất 20 mph, tốc độ hạ lưu dưới 40 mph và giảm trong ít nhất 5 trên 7 mẫu liên tiếp cách nhau 5 phút. Một giờ chậm chưa đủ.",
    ),
)

note(
    "delay",
    "拥堵延误 损失时间 耽误多久 多花时间 多久 算延时 delay travel time thời gian chậm trễ",
    "Caltrans PeMS · Delay",
    PERF,
    (
        "拥堵延误怎么算",
        "单车额外时间可用路段长度除以实际速度，再减去长度除以参考速度，负值取零。总延误还需要车辆数。仅凭测点速度不能给出整段道路的总延误。",
    ),
    (
        "Congestion delay",
        "Per-vehicle delay is length divided by actual speed minus length divided by reference speed, floored at zero. Total delay also needs vehicle counts.",
    ),
    (
        "Độ trễ",
        "Thời gian tăng thêm bằng chiều dài chia tốc độ thực trừ chiều dài chia tốc độ chuẩn, tối thiểu bằng 0. Tổng độ trễ cần số xe.",
    ),
)

note(
    "threshold",
    "阈值 多少算堵 多慢算堵 几迈算堵 低于多少 拥堵标准 threshold congestion ngưỡng ùn tắc",
    "Caltrans PeMS · Performance measures",
    PERF,
    (
        "多慢算拥堵",
        "延误统计要先选参考速度。PeMS 文档举例使用 35 至 60 mph 的多种阈值。本站的最慢点是相对排名，不能直接视为官方拥堵等级。",
    ),
    (
        "Congestion thresholds",
        "PeMS illustrates delay thresholds from 35 to 60 mph. The slowest point here is a relative rank, not an official congestion class.",
    ),
    (
        "Ngưỡng ùn tắc",
        "PeMS nêu các ngưỡng tính trễ từ 35 đến 60 mph. Điểm chậm nhất ở đây chỉ là xếp hạng tương đối.",
    ),
)

note(
    "vmt",
    "VMT VHT 车辆行驶里程 车小时 车辆行驶时间 车英里 vehicle miles traveled vehicle hours traveled",
    "Caltrans PeMS · VMT / VHT",
    PERF,
    (
        "VMT 和 VHT",
        "VMT 是车辆累计行驶里程，VHT 是车辆累计行驶时间。PeMS 的区域速度指标可用总 VMT 除以总 VHT。本站按有效读数计算的均速与这一指标权重不同。",
    ),
    (
        "VMT and VHT",
        "VMT totals vehicle miles and VHT totals vehicle hours. Their ratio uses different weights from this site's average of valid readings.",
    ),
    (
        "VMT và VHT",
        "VMT là tổng dặm xe đi, VHT là tổng giờ xe chạy. Tỷ số này có trọng số khác trung bình các mẫu hợp lệ.",
    ),
)

note(
    "flow",
    "流量 密度 交通流基本图 基本关系 车流量 车多 车少 车辆数 flow density volume lưu lượng mật độ",
    "SUMO · Traffic measures",
    SUMO + "Output/Lane-_or_Edge-based_Traffic_Measures.md",
    (
        "速度、流量与密度",
        "在时空范围和单位一致时，交通流量等于密度乘以空间平均速度。慢速可能伴随高密度，也可能伴随低流量。没有密度或计数就不能把一个速度换算成车数。",
    ),
    (
        "Flow and density",
        "For compatible units and scope, flow equals density times space-mean speed. Speed without density or counts cannot tell us the number of vehicles.",
    ),
    (
        "Lưu lượng và mật độ",
        "Khi cùng đơn vị và phạm vi, lưu lượng bằng mật độ nhân tốc độ trung bình không gian. Chỉ tốc độ không cho biết số xe.",
    ),
)

note(
    "health",
    "PeMS 加州 检测器故障 检测器 数据质量 坏点 传感器坏了 掉线 数据不准 detector health broken sensor chất lượng cảm biến",
    "Caltrans PeMS · Detector health",
    CAL + "detector-health.md",
    (
        "PeMS 与检测器质量",
        "加州 PeMS 会检查检测器缺报和异常读数。多个站同时缺报时还要考虑通信中断。本站可用率只反映发布文件中的有效样本比例，不能单独诊断硬件故障。",
    ),
    (
        "PeMS detector health",
        "Caltrans PeMS checks missing and bad readings. Shared outages can indicate communication problems. File coverage alone cannot diagnose a faulty detector.",
    ),
    (
        "Chất lượng cảm biến PeMS",
        "PeMS kiểm tra mẫu thiếu và sai. Nhiều trạm mất dữ liệu có thể do liên lạc. Tỷ lệ mẫu hợp lệ không xác định lỗi thiết bị.",
    ),
)

note(
    "imputation",
    "填补 补值 插值 插补 空白 断线 修补 缺失数据 缺测处理 impute missing data nội suy dữ liệu thiếu",
    "Caltrans PeMS · Imputation",
    CAL + "imputation.md",
    (
        "缺失数据要补吗",
        "PeMS 文档将观测值与回归估计值分开展示。本站单日统计只使用有限且大于零的原始读数。缺测小时保留空缺，避免把估计值当成实测。",
    ),
    (
        "Missing data",
        "PeMS separates observations and regression estimates. Daily results here use finite positive readings only and leave empty hours as gaps.",
    ),
    (
        "Dữ liệu thiếu",
        "PeMS tách quan sát và ước tính hồi quy. Thống kê ngày ở đây chỉ lấy mẫu dương hữu hạn và để trống giờ thiếu.",
    ),
)

note(
    "saits",
    "SAITS 自注意力 时间序列插补 deep imputation",
    "SAITS · Official implementation",
    "https://github.com/WenjieDu/SAITS",
    (
        "SAITS 如何插补",
        "SAITS 用自注意力估计多变量时间序列的缺失值。可以遮住一部分已知样本再验证估计误差。本站没有用该模型填补实测曲线。",
    ),
    (
        "SAITS imputation",
        "SAITS uses self-attention to estimate missing time-series values. Evaluate on masked observations. It does not fill this site's charts.",
    ),
    (
        "Nội suy SAITS",
        "SAITS dùng tự chú ý để ước tính giá trị thiếu. Đánh giá bằng cách che mẫu đã biết. Trang này không dùng SAITS để điền biểu đồ.",
    ),
)

note(
    "dcrnn",
    "DCRNN 扩散卷积 路网距离 邻接矩阵 空间依赖 diffusion convolution graph distance",
    "DCRNN · Data preparation",
    "https://github.com/liyaguang/DCRNN/blob/602afd9d767d3aa1c9b3eac51710d6aeee12c227/README.md",
    (
        "DCRNN 怎样预测",
        "DCRNN 在传感器图上传播空间信息，用循环网络处理时间变化。官方实现用路网距离构图。本站直接查询历史观测时没有运行该预测模型。",
    ),
    (
        "DCRNN forecasting",
        "DCRNN combines diffusion on a sensor graph with recurrent time modeling. The reference implementation uses road distances. Historical lookup does not run DCRNN.",
    ),
    (
        "Dự báo DCRNN",
        "DCRNN kết hợp khuếch tán trên đồ thị cảm biến với mạng hồi quy theo thời gian. Tra cứu lịch sử không chạy DCRNN.",
    ),
)

note(
    "graphwave",
    "Graph WaveNet GraphWaveNet 图波形网络 自适应邻接 膨胀卷积 adaptive adjacency dilated convolution",
    "Graph WaveNet · model.py",
    "https://github.com/nnzhan/Graph-WaveNet/blob/master/model.py",
    (
        "Graph WaveNet 与 DCRNN",
        "Graph WaveNet 用扩张时间卷积处理长序列，还能学习自适应邻接关系。DCRNN 的时间模块采用循环结构。两者的预测误差需要在相同数据切分和预测步长下比较。",
    ),
    (
        "Graph WaveNet vs DCRNN",
        "Graph WaveNet uses dilated temporal convolutions and can learn adaptive adjacency. DCRNN uses recurrence. Compare errors at matching horizons and splits.",
    ),
    (
        "Graph WaveNet và DCRNN",
        "Graph WaveNet dùng tích chập giãn và có thể học ma trận kề. DCRNN dùng cấu trúc hồi quy. Cần cùng tập kiểm tra và thời hạn dự báo.",
    ),
)

note(
    "ramp",
    "匝道汇入 合流 匝道控制 匝道限流 ramp merge metering đường dẫn nhập làn",
    "FHWA · CARMA cooperative ramp merge",
    CARMA + "README.md",
    (
        "匝道控制和协同汇入",
        "匝道控制调节车辆进入主线的节奏。CARMA 的协同汇入研究关注车辆与基础设施配合。评估时要同时检查主线速度和匝道排队，本库未记录匝道排队长度。",
    ),
    (
        "Ramp control",
        "Metering regulates entry to the mainline. CARMA studies cooperative merging. Assess mainline speed and ramp queues together. Queue lengths are unavailable here.",
    ),
    (
        "Điều khiển đường dẫn",
        "Điều tiết xe vào tuyến chính khác với phối hợp nhập làn. Cần xem cả tốc độ tuyến chính và hàng chờ, nhưng dữ liệu này thiếu độ dài hàng chờ.",
    ),
)

note(
    "timing",
    "红绿灯 绿灯时长 配时 周期 固定信号 延长绿灯 signal timing green time đèn xanh",
    "SUMO · Traffic lights",
    SUMO + "Traffic_Lights.md",
    (
        "固定配时和感应配时",
        "固定配时按预设时长切换，感应控制可根据车辆间隔在允许范围内调整绿灯。实际配时需要相位、流量和安全约束，不能从高速公路速度表直接推出。",
    ),
    (
        "Signal timing",
        "Fixed timing follows a schedule. Actuated control can adjust green time using gaps. A real plan also needs phases, volumes and safety constraints.",
    ),
    (
        "Thời gian đèn",
        "Đèn cố định theo lịch. Điều khiển cảm ứng dùng khoảng cách thời gian giữa xe để chỉnh đèn xanh. Cần pha, lưu lượng và ràng buộc an toàn.",
    ),
)

note(
    "congestion",
    "交通拥堵是什么 拥堵定义 堵车含义 什么叫堵车 道路拥挤 traffic congestion definition ùn tắc giao thông",
    "Caltrans PeMS · Speed and delay",
    PERF,
    (
        "什么是交通拥堵",
        "当交通需求接近或超过道路可提供的通行能力，车辆可能排队并损失时间。分析时应说明比较基准、路段和持续时间。一次低速读数不足以判断拥堵程度。",
    ),
    (
        "Traffic congestion",
        "Queues and delay can arise when demand approaches or exceeds capacity. State the reference speed, road and duration. One slow reading cannot establish severity.",
    ),
    (
        "Ùn tắc giao thông",
        "Khi nhu cầu gần hoặc vượt năng lực thông hành, xe có thể xếp hàng và mất thời gian. Cần nêu mốc so sánh, đoạn đường và thời lượng.",
    ),
)

note(
    "pooled",
    "加权均速 权重 日均速度 道路平均车速 整体平均 全网均速 逐小时曲线 平均数不一致 weighted daily mean pooling trung bình ngày",
    "Project · engine/speed_metrics.py",
    "/knowledge/source?id=pooled",
    (
        "日均速度和最慢点为什么不同",
        "日均速度用选定范围内的有效速度总和除以有效读数总数。逐小时曲线按小时做同样的计算。最慢点则先按传感器和小时分组，再找最低均值，所以它可能低于整条路任何一小时的均速。",
    ),
    (
        "Daily average versus slowest sensor",
        "Divide the sum of valid readings by their count for the day or each hour. The minimum sensor-hour mean can be below every pooled hourly mean.",
    ),
    (
        "Trung bình ngày và điểm chậm nhất",
        "Chia tổng tốc độ hợp lệ cho số mẫu trong ngày hoặc từng giờ. Trung bình giờ thấp nhất tại một cảm biến có thể thấp hơn mọi giá trị gộp theo giờ.",
    ),
)

note(
    "recurring",
    "经常堵 天天堵 早高峰 晚高峰 周期性 反复拥堵 常发性 偶发性 缓解 拥堵治理 重复低速 recurring peak hours giờ cao điểm",
    "Project · M01–M05",
    "/knowledge/source?id=measures",
    (
        "高峰期反复拥堵如何分析",
        "先在相同路段和时段对比多个工作日，检查缺测和持续时间。若重复出现，可评估错峰、分流或信号调整。只在某一天出现时，优先核对事故、施工或天气记录。",
    ),
    (
        "Recurring peak congestion",
        "Compare the same road and hour on multiple weekdays, checking coverage and duration. Evaluate demand shifts, diversion or signals for recurrence. Check incident logs for isolated events.",
    ),
    (
        "Ùn tắc lặp lại giờ cao điểm",
        "So sánh cùng đoạn và giờ trong nhiều ngày làm việc. Kiểm tra dữ liệu thiếu và thời lượng. Xem xét phân luồng hoặc điều chỉnh tín hiệu khi lặp lại.",
    ),
)

note(
    "pems",
    "PeMS 加州公路性能监测系统 监测站 加州交通局 Performance Measurement System Caltrans",
    "Caltrans PeMS · Detector data",
    CAL + "detector-health.md",
    (
        "PeMS 与本站数据的区别",
        "PeMS 是加州交通性能监测系统，汇集道路检测器数据，结合站点位置等信息计算交通指标。本站提供 METR-LA 历史速度记录，没有连接 PeMS 实时数据流。",
    ),
    (
        "PeMS and this dataset",
        "Caltrans PeMS combines detector readings and station information to compute performance measures. This site uses historical METR-LA speeds without a live PeMS feed.",
    ),
    (
        "PeMS và dữ liệu tại đây",
        "PeMS kết hợp dữ liệu cảm biến và thông tin trạm để tính chỉ số giao thông. Trang dùng tốc độ lịch sử METR-LA, không có luồng PeMS trực tiếp.",
    ),
)
