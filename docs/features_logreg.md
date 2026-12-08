# 特征工程、类别编码与逻辑回归 (Member 2)

> 2026-12-07。数据:`data/processed/cleaned_sample.parquet`;划分沿用 `data/splits/split_manifest.csv`(train 1–6 月 / val 7 月 / test 8–9 月)。
> 代码:`src/features.py`(特征与编码,Member 3 可直接复用)、`src/logreg.py`(模型)。运行:`.venv/bin/python src/logreg.py`。
> 所有编码/标准化参数只在 **train** 上拟合;超参数只用 **val** 选择;test 只用于最终报告。

## 1. 特征

| 特征 | 来源 | 处理 |
|---|---|---|
| `trip_miles` | 原始 | log1p → 标准化 |
| `duration_s` | `dropoff − pickup`(秒) | log1p → 标准化 |
| `wait_s` | `pickup − request`(秒),负值截为 0 | log1p → 标准化 |
| `base_passenger_fare` | 原始 | log1p → 标准化 |
| `pay_to_fare` | `driver_pay / base_passenger_fare` | log1p → 标准化 |
| `tolls`、`bcf`、`sales_tax`、`congestion_surcharge`、`airport_fee`、`cbd_congestion_fee` | 原始 | log1p → 标准化 |
| `shared_request_flag`、`shared_match_flag`、`access_a_ride_flag`、`wav_request_flag`、`wav_match_flag` | 原始 Y/N | Y=1,N=0 |
| `hvfhs_license_num` | 原始 | one-hot |
| `pickup_hour`(0–23)、`pickup_dow`(0–6) | `pickup_datetime` | one-hot(与正类率非单调,不作连续量) |
| `PULocationID`、`DOLocationID` | 原始 | one-hot;训练集出现 <30 次的区域合并为一个"低频"类,val/test 中未见过的区域也归入该类 |

基线特征:仅 `base_passenger_fare`、`trip_miles`(log1p → 标准化)。

## 2. 关键决定

1. **时长用时间戳计算,不用 `trip_time`**:Member 1 发现 HV0005 自 2026-05-04 起 `trip_time` 与时间戳不一致,而 val/test 全在变化之后;时间戳时长两家公司口径一致。
2. **负等待时间截为 0,不删除**:`pickup − request` 在训练集 1.3% 为负,按"立即上车"处理。
3. **对数变换**:里程、时长、车费、费用均右偏且含 0,用 log1p;所有值 ≥0(已核对无负值、无缺失)。
4. **未使用的列**:`dispatching_base_num`(高基数)、`originating_base_num`(缺失 27.8%)、`trip_time`(见上)、`driver_pay`(信息已含在 `pay_to_fare` 与车费中)、`row_id`/`month`/`split`、`tips`。
5. **天气未加入**:天气数据源尚未确定。

## 3. 逻辑回归

- `LogisticRegression`(L2,lbfgs,max_iter=2000)。
- 网格:`C ∈ {0.01, 0.1, 1, 10}` × `class_weight ∈ {None, balanced}`,在 val 上按 F1(pos_label=1,阈值 0.5)选择;选定后用 train 拟合的模型报告 val/test。
- 全部网格结果:[logreg_grid_val.csv](../results/metrics/logreg_grid_val.csv);最终结果:[logreg_metrics.csv](../results/metrics/logreg_metrics.csv)。

| 模型 | 选定参数 | split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| 基线(fare + miles) | C=0.1, balanced | val | 0.623 | 0.262 | 0.529 | 0.351 | 0.618 |
| 基线(fare + miles) | C=0.1, balanced | test | 0.614 | 0.257 | 0.557 | 0.352 | 0.622 |
| 逻辑回归(全部特征) | C=10, balanced | val | 0.595 | 0.280 | 0.698 | 0.399 | 0.682 |
| 逻辑回归(全部特征) | C=10, balanced | test | 0.597 | 0.277 | 0.704 | 0.397 | 0.686 |

## 4. 观察

- 全部特征在 test 上比基线 F1 +0.045、AUC +0.064,val 与 test 结果接近,未见明显过拟合或时间漂移。
- 不加类权重时模型几乎全预测为 0(recall ≈ 0.01,accuracy ≈ 0.807 ≈ 负类比例),accuracy 不适合作主指标;`balanced` 在两种特征集下都胜出。
- `C` 对结果影响很小(全部特征下 val AUC 0.679–0.682),说明 20 万训练样本下正则化强度不是瓶颈。
- 整体 AUC 约 0.69,信号有限;与单变量 AUC 最高 0.586 一致。

## 5. 局限

- 阈值固定 0.5,未调阈值;F1 可能还能通过在 val 上选阈值提高。
- 线性模型不含特征交互(如区域×时段),留给 Member 3 的树模型比较。
- `duration_s`、费用、`pay_to_fare` 都是行程结束后才有,模型定位为离线分类,不能声称实时预测。
