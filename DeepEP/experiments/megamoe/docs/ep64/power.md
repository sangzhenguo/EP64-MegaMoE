# EP64 主档综合版、下一步实验与性能更新

**每次先跑 `--suite power`。** 主档固定为每卡 32、64、128、256、512、1024 行。先比较同一轮的 `full` 与 `power_v1`，再对照新增的三个单项候选。特殊尾块输入保留在原来的 tails 专项，不参与主档选优。综合版仍是待验证的独立构建选项，普通构建和 full 沿用原策略。

[第二轮实测](2026-12-17-r02/README.md) · [八机环境与回归门槛](../../EP64_TEST.md) · [DeepGEMM 同输入对比](wave-pipeline.md) · [性能看板 HTML](power-view.html) · [手工导入模板](power-template.csv)

## 一、为什么选这组策略

EP64 是八台机器上的 64 张卡分担专家计算。BS 是每张卡输入的行数。第二轮 384 个专家、每个输入选 6 位专家、1 位共享专家。每轮取 64 卡最慢耗时，再计算中位数 P50 和较慢轮次的第 95 百分位 P95。

| 版本 | 做法 | 主要测试档 | 选择依据 |
|---|---|---|---|
| full | 固定对照。沿用同事版跨专家分发、计数、矩阵调度和 UDMA 远程写 | 六档 | 用同版本工具重新计时，不与历史最小值拼表 |
| power_v1 | 保留 full。在前四档把回传目标卡和行号打包进一个 32 位整数，沿用 8 个整数的记录跨度。保留原 Wave，即同时调度的计算行组数 | 32～256；512、1024 检查回退 | tag32 在前四档少用 1.38%～5.45%，尚缺专门精度检查。高两档只有约 ±0.5% 的变化 |
| power_compact | 在综合版基础上将已打包的返回地址连续存放，每条跨度从 32 字节改为 4 字节。分发写入、本地回写与远程读取使用相同跨度 | 32、64、128、256 | 减少读取一串回传地址时涉及的缓存行。保留原工作区分配，不能把跨度降低等同于显存占用或耗时降低。检查相邻核同时写入的代价 |
| power_reuse | 保留综合版小批量策略。在大批量直接复用分发时收到的来源索引，远端行省去写入和再次解码本地路由记录。本卡行按原方式回写 | 512、1024 | 减少大批量每条远端行重复的标量访问。索引按专家和来源卡排列，跨片时按该来源段的原起点定位 |
| power_batch2 | 在综合版上，仅 BS128 将回传请求合并提交门槛从 4 行降到 2 行。每批最多 16 条 | 128，另测 64、256 作不触发对照 | 均衡 384 专家、BS128 同一来源到同一专家典型为 2 行。尚无原 batch2 实测结论，先独立验证 |

新增路径要求每卡相同行数、384 专家、输入宽度 5120、中间宽度 2304、每行 6 路、1 个共享专家、32 个矩阵核与 64 个向量核、默认第二层之后加权。448 专家和原有模型继续走原策略。综合版没有启用 wave2、wave3、first_expert、early_reduce、tail192 等实验。候选仅改变表中的一项，未把多项未验证的改动直接叠加。每个开关的实际配置见 [ep64_variants.py](../../scripts/ep64_variants.py)。

### 实现边界

- [地址策略](../../csrc/kernels/mega_moe/quantized/common/ep64_pipeline.hpp)对适用形状和 BS 逐项判断。PowerTag 的最高位为编码标记，来源卡占 6 位，低 16 位存原 token×6＋路由槽。与路由权重预取解耦，未改变加权位置、矩阵精度、专家顺序或通信窗口。
- [分发端](../../csrc/kernels/mega_moe/quantized/stage/mega_moe_token_dispatch.hpp)保留输入数据和片上行号的准备。只有 power_reuse 命中大批量密集计数和 UDMA 回传时才跳过远端地址写入。小批量可能将索引内嵌到计数中，不能复用这一大批量路径。
- [回传端](../../csrc/kernels/mega_moe/quantized/mega_moe_wave_a8w4.hpp)根据同一来源段的累计起点求行序号，跨计算片时不从零重新计数。复用依赖当前分发保存来源行顺序，且原始索引区在发送完成标记之前仍有效。若引入行重排、改变轮次握手或提前复用通信窗口，应先关闭这一候选。保留原有本卡回写和结束同步。
- 主机测试不执行真实网络写入。尤其要在随机、热点、连续重复运行下检查 power_reuse 是否漏行、错行或读到旧轮次数据。

## 二、运行顺序

使用分支 `perf/ep64-wave-pipeline`。先按[手册](../../EP64_TEST.md)准备共享目录、节点清单、环境变量、依赖及可用设备。以下命令在仓库根目录的 Linux 控制机执行一次。会安装测试包，请使用独立环境。

```bash
git switch perf/ep64-wave-pipeline
git pull --ff-only origin perf/ep64-wave-pipeline
git submodule update --init --recursive
export EP64=experiments/megamoe/scripts/ep64.py
export HISTORY=experiments/megamoe/scripts/ep64_history.py

# 只查看计划，无 SSH、编译和安装
python "$EP64" --hosts-file "$HOSTS_FILE" --suite power --flash-only --plan

# 全六档，先检查精度再测性能。标准入口记录 full 与 power_v1
python "$EP64" --hosts-file "$HOSTS_FILE" --suite power --flash-only
```

保留上一条打印的 `[SUITE]` 目录。以下命令可以复用**同一次代码提交**已经构建的包。会核对文件摘要、内嵌版本名及当前提交，仍重测精度和性能。之前 6bc1325 的包用于历史对照，不能直接当成本轮提交的构建。若包已移走，省略 --reuse-suite 重新构建。

```bash
export PREV=benchmark-runs/flash_替换为上次目录
# 六档全组合，含 full 和 power_v1。缺少的版本自动构建
python "$EP64" --hosts-file "$HOSTS_FILE" --suite power_search --flash-only --reuse-suite "$PREV"
```

若机器时间有限，可用下面几条分组替代全组合。每次保留同批 full 和 power_v1，当前轮次一个目录，不合并来自不同轮次的最优值。

```bash
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,power_v1,power_compact,power_batch2 --bs 32,64,128,256 --flash-only --reuse-suite "$PREV"
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,power_v1,power_reuse --bs 512,1024 --flash-only --reuse-suite "$PREV"
python "$EP64" --hosts-file "$HOSTS_FILE" --suite power_search --routing random --bs 128,256,512,1024 --flash-only
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,power_v1,power_reuse --bs 512 --routing skewed --accuracy-only
```

热点用例对单卡内存要求高。若发生超时，先检查节点日志和空闲资源。需要复测时交换版本顺序并独立运行至少三轮。不同 BS 会新建进程，同一个缓冲区交替切换形状仍需单独验证。

**正式验收**　去掉 --flash-only 会保留原来的 6 个模型回归测试，自动补上游版本。回归测试用于判断优化是否让其他模型变慢。以完整套件的 regression.json 和 regression.csv 为准。把实际准备纳入下一版的候选加入同组。例如：

```bash
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,power_v1,power_compact --reuse-suite "$PREV"
```

## 三、每次更新成绩

1. 标准入口结束后，打开本次 `benchmark-runs/flash_*/power.md` 或 `power.json`。每轮重新生成，包含版本提交、安装包摘要、精度、与 full 输出的一致性以及本组相对 full 和 power_v1 的差值。原始 summary.csv 和回归报告仍保留。运行中断时，已完成的单次作业仍在 runs.json，缺测不会计为通过。
2. 在本地浏览器打开 [power-view.html](power-view.html)，选择一份或多份 power.json。可切换轮次、基准、P50、P95、原始耗时或微秒差值。离线读取，不上传文件。先用[第二轮示例](2026-12-17-r02/power.json)熟悉显示方式。
3. 在控制机执行历史汇总命令，得到 `benchmark-runs/power_history.md` 和 `power_history.csv`。原目录保持独立。每次加入新结果后重跑同一命令。把单轮 power.json 或历史 CSV 发来即可分析。

```bash
# 从原始文件重建某次套件的报告，按需要执行
python "$EP64" --report "$PREV"
# 汇集已有的标准套件和手工输入，不访问 NPU
python "$HISTORY"
```

只有分组日志时，可按 [power-template.csv](power-template.csv) 填同一组的 variant、bs、p50_us。时间单位为微秒，缺测留空。每组加入对应的 full 和 power_v1，缺对照就留空。建议填入 P95、精度、exact_vs_full、前后两段漂移和计时额外开销。只测性能的行写 PERF_ONLY，不能代填 PASS。可先试用提交中的历史数据。

```bash
python "$HISTORY" --import-csv experiments/megamoe/docs/ep64/2026-12-17-r02/powers.csv \
  --label r02 --revision 6bc1325 --context "E384 balanced FP8 CANN9.3.0"
# 手工更新时替换路径、轮次名和真实版本。每个文件仅含一次实际测试组
python "$HISTORY" --import-csv /path/to/powers.csv --label r03 --revision "$(git rev-parse HEAD)" \
  --context "E384 balanced FP8 CANN9.3.0"
```

手工导入按导入时间建立 manual_* 快照，保留原文件，不能据此标记正式回归通过。若导入的是旧版本，务必填写测量时的提交。上下文和版本应能追溯。请勿上传内部地址或原始凭据。手工 CSV 只能核对表内信息，无法替代 64 卡原始记录。

## 四、决定是否进入下一版

- 先核对实际触发。power_v1 前四档应有 packed_route=1，后两档为 0。power_compact 前四档 route_words=1，其余未压紧记录为 8。power_reuse 在 BS512/1024 有 reuse_indices=1，本地行仍使用原记录。power_batch2 在 BS128 应有 batch_min=2。观察 batched_rows、submissions 和 remote_rows。远端行数会与全部卡原始路由总量核对。
- 耗时变化按 100 × (候选 / 对照 − 1) 计算，负数更快。综合版与 full 比，新增单项与 power_v1 比。只在同 BS、同输入、同路由和同机器内解释。检查 P50、P95、最慢卡、整轮及各阶段指标。个别快点不能抵消其他主档的大幅回退。
- † 表示有复核项。两段关闭计时的中位数差超过 P50 的 3% 标为 OFF_DRIFT，计时开关开销绝对值超过 20% 标为 TIMER_ANOMALY。这是本轮建议的排查提示，不删除样本，不改变原有回归判定。缺精度、缺对照、缺 P95 或输出不一致也会标注。先查原始分布，确认后再重测。
- 候选要通过完整精度、无漏行死等、输出与 full 一致、原有六项回归及独立多轮复现才考虑进入下一版。新提交另加 power_v2，保留 v1 和 full 的定义。下一轮优先在矩阵输出与激活交接、路由准备和共享专家等待之间用设备时间线定位瓶颈。只有真实同输入对照才报告距离 DeepGEMM 还有多少微秒。
