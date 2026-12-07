# 数据字典与训练集 EDA 观察 (Member 1)

> 2026-12-07。字段含义已对照 TLC 官方 *Data Dictionary – High Volume FHV Trip Records*(版本日期 2025-03-18,https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_hvfhs.pdf)。该字典早于 2026 数据,个别条目与数据不符(见 §4)。
> 数据:`data/processed/cleaned_sample.parquet`(299,997 行,28 列);划分:`data/splits/split_manifest.csv`。
> 所有统计只用 **train**(1–6 月,199,998 行);未使用 val/test 做任何观察。

## 1. 标识、标签与划分列

| 列 | 类型 | 说明 | 能否入模型 |
|---|---|---|---|
| `row_id` | str | `月份:原始文件行序号`,如 `2026-03:1234567`,全局唯一 | 否(只用于追踪/对齐) |
| `month` | str | 来源月份 | 否(划分依据;不建议作特征) |
| `split` | str | train / val / test | 否 |
| `y` | int | 1 = `tips>0`,0 = `tips==0`。`tips` 本身**未写入**共享文件 | 否(标签) |

## 2. 原始字段(25 列中除 `tips` 外的 24 列)

| 列 | 类型 | 含义(官方字典原意) | 训练集观察 | 建议 |
|---|---|---|---|---|
| `hvfhs_license_num` | str | TLC 牌照号。字典(截至 2019-09)映射:HV0002 Juno、HV0003 **Uber**、HV0004 Via、HV0005 **Lyft**;2026 数据中仅出现 HV0003、HV0005 | 仅 2 类;HV0003 n=144,089 正类率 18.9%;HV0005 n=55,909 正类率 21.1% | 类别编码 |
| `dispatching_base_num` | str | 派单基地编号 | 未分析基数 | 高基数,慎用 |
| `originating_base_num` | str | 发起基地编号 | **缺失 27.8%**,为全表唯一有缺失的列 | 谨慎;缺失可能有含义 |
| `request_datetime` | ts | 叫车时间 | | 构造等待时间 |
| `on_scene_datetime` | ts | 司机到达上车点的时间。**字典标注"Accessible Vehicles-only"**,但 2026 数据几乎全有值(全量仅 8–9 月共 3 行缺失),字典与数据不符,按数据使用 | 无缺失(全量中仅 8–9 月各 1–2 行缺失) | 构造等待时间 |
| `pickup_datetime` | ts | 上车时间 | | 小时/星期/周末;字典未说明时区 |
| `dropoff_datetime` | ts | 下车时间 | | 仅为预测时点"行程后"可用 |
| `PULocationID` / `DOLocationID` | int | TLC 区域 ID(1–265) | 上车 257 个区、下车 260 个区;11 个上车区样本 <30;264/265(未知/N/A)在下车中 8,815 行(4.4%),上车仅 7 行 | **类别**,不是连续量;低频合并仅用训练集频数 |
| `trip_miles` | float | 行程里程 | 中位 2.81,p99 26.3,最大 212.8 | 偏态,可取对数 |
| `trip_time` | int | 字典原文:"Total time in seconds for passenger trip."(**未说明等于 dropoff−pickup**) | 中位 953s,p99 4,227s,最大 15,214s | 见 §4:HV0005 自 2026-05-04 起与时间戳不一致 |
| `base_passenger_fare` | float | 字典:"Base passenger fare before tolls, tips, taxes, and fees."——**不含小费、税、过路费、附加费** | 中位 19.67,p99 128.8 | baseline 的 fare 定义 |
| `tolls` | float | 字典:全程过路费总额 | 89.3% 为 0 | |
| `bcf` | float | 字典:黑车基金(Black Car Fund)收费 | | 与 fare 近似成比例 |
| `sales_tax` | float | 字典:纽约州销售税 | 3.2% 为 0 | 与 fare 近似成比例 |
| `congestion_surcharge` | float | 字典:纽约州拥堵附加费 | 取值 0 或 2.75 | |
| `airport_fee` | float | 机场费 | 92.0% 为 0 | |
| `cbd_congestion_fee` | float | CBD 拥堵费 | 取值 0 或 1.50;全量 01 月起即有非零 | |
| `driver_pay` | float | 司机收入 | 中位 15.67 | 预测时点是否可用需团队确认 |
| `shared_request_flag` / `shared_match_flag` | Y/N | 是否请求/匹配拼车 | Y 正类率 10.9% / 9.7%(vs N ≈19.7%),n=3,701 / 2,100 | 可用 |
| `access_a_ride_flag` | Y/N | 是否 Access-a-Ride | Y 仅 197 行 | 小样本,慎解读 |
| `wav_request_flag` / `wav_match_flag` | Y/N | 字典:request = 乘客**是否请求**轮椅无障碍车;match = **行程是否发生在**轮椅无障碍车内 | request=Y 仅 611 行(正类率 27.7%);match=Y 有 18,851 行(9.4%)。字典说明 match 表示"车辆本身是 WAV",不要求乘客请求,所以 match 远多于 request **并非异常** | 两列含义不同,不可互相替代 |

## 3. 泄漏检查(训练集)

- 数据中**没有"总金额/合计"列**;费用列(`base_passenger_fare`、`tolls`、`bcf`、`sales_tax`、`congestion_surcharge`、`airport_fee`、`cbd_congestion_fee`)经对照官方字典:`base_passenger_fare` 明确"before tolls, tips, taxes, and fees",`driver_pay` 明确"not including tolls or tips",均**不含小费**,不构成泄漏。
- 对 `tips` 以外的全部数值字段做单变量 AUC 筛查([eda_leakage_screen.csv](../results/metrics/eda_leakage_screen.csv)):**最高仅 0.586**(`base_passenger_fare`),其后 `bcf` 0.583、`congestion_surcharge` 0.579。没有任何单字段接近完美预测,**未发现直接泄漏迹象**。
- 此筛查只能发现"单字段强预测",不能排除"多字段组合反推 tips"。目前没有发现可反推 tips 的字段组合,但未做联合检验。
- **预测时点相关的"可用性"风险(不是泄漏,是口径)**:`dropoff_datetime`、`trip_time`、`driver_pay`、`pay_to_fare` 都是行程结束后才有;按"离线分类"定位可以用,不可声称实时。
- 禁用清单(建议):`tips`;`row_id`、`month`、`split`;若改为"行程前预测"则再剔除 `dropoff_datetime`、`trip_time`、费用与 `driver_pay` 相关列。

## 4. 数据质量要点(会影响特征)

1. **`trip_time` 与时间戳之差(已定位来源,原因未解释)**:官方字典只写"Total time in seconds for passenger trip.",没有说它等于 `dropoff−pickup`,也没有提到口径变化。数据显示:不一致(|差|>60s)的行**几乎全部属于 HV0005(Lyft)**,并从 **2026-05-04** 起突然出现——此前约 0.003%,之后该公司日度约 20%(至约 5 月 18 日),约 5 月 19 日起约 10%–12% 并维持到 9 月;HV0003(Uber)全程约 0。不一致时 `trip_time` 比时间戳时长**更长**(中位约 123 秒),与"司机到场→上车"等待时间相关系数约 −0.97(差=时间戳时长−trip_time);其中约 70% 的行满足 `trip_time ≈ dropoff − on_scene`(±60s),但仅极少数在 ±10s 内,所以不是简单等式。这像是 HV0005 记录方式在该日改变,**官方字典对此没有说明,原因未证实**。训练集含 5 月 4 日前后数据,验证/测试(7–9 月)全部在变化之后,存在**公司×时间的分布偏移**。建议特征只选一种时长定义(例如由时间戳计算,或明确使用 `trip_time`)并向团队说明;可考虑向 TLC 询问。详见 notebook 第 3 节。
2. **等待时间**:`pickup−request` 有 1.3% 为负(最小 −3123s);`pickup−on_scene` 无明显负值(最小 −358s)。负等待需 Member 2 决定处理(不删除)。
3. **极端值未删除**:`trip_miles` 最大 212.8;`pay_to_fare` 最大 172;平均时速中位 11 mph、p99 36 mph、最大 67 mph(清洗后没有明显不合理时速)。
4. **`base_passenger_fare` 很低**:训练集最小 0.18、p1=5.46;已剔除 `≤0`(见清洗日志)。
5. 清洗规则前后样本数见 [cleaning_log.csv](../results/metrics/cleaning_log.csv)。

## 5. 训练集 EDA 观察(仅描述性,非因果)

- **类别比例**:正类 19.5% / 负类 80.5%,约 4:1,accuracy 会被多数类主导,与主指标选 pos_label=1 的 F1 一致。
- **月份**:1–6 月正类率 19.2%–19.8%,稳定。
- **小时**:凌晨 0–4 时最低(14.7%–16.6%),白天 9–19 时约 20%–22%。每小时 n ≥ 2,902。
- **星期**:周二至周四约 20.2%–20.6%,周日最低 18.4%。
- **公司**:HV0005 高于 HV0003(21.1% vs 18.9%),n 都 >55k。
- **拼车**:拼车请求/匹配的正类率约为非拼车的一半,但样本很小(约 2–4 千)。
- **数值**:单变量上 fare、里程、时长与正类率弱正相关(单变量 AUC 0.55–0.59)。
- 图:[eda_overview.png](../results/figures/eda_overview.png)、[eda_posrate_groups.png](../results/figures/eda_posrate_groups.png);表:`results/metrics/eda_*.csv`。

## 6. 局限(写报告时用)

- 样本为每月 33,333 条的均匀随机抽样,约占每月 0.16%;结论适用于 2026 年 1–9 月被抽中的行程,不能外推。
- "小费"仅指数据中记录的 `tips>0`,不含现金小费。
- 官方字典版本日期为 2025-03-18,早于 2026 数据;字典与数据有出入之处(`on_scene_datetime`、`airport_fee` 金额等)以数据为准。`trip_time` 的 2026-05-04 变化原因未证实。
- 区域用 ID,未接入 Taxi Zone Lookup;天气尚未决定。
