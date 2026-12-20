# EP64 MegaMoE · DeepEP tag32 对照 DeepGEMM-POD

**本分支先读 [P0 逐项验证说明](docs/ep64-p0.md)。** 用 `python tools/lab.py prepare --hosts-file "$HOSTS_FILE" --variant p0_2 --plan` 预览来源卡直接寻址的独立对照。将 `p0_2` 换成 `p0_1` 到 `p0_6` 可分组验证。原 [PR135 实验](docs/pr135.md) 也保留在本分支。

目标是在相同 EP64 输入、卡位和软件环境下，缩短 **DeepEP tag32** 与 **DeepGEMM-POD** 的整算子时间差。第一轮采 BS128 和 BS512，分别观察小批量启动与大批量回传。这里的 BS 是每卡输入行数。最终复测 32、64、128、256、512、1024 六档。

|代码|固定来源|用途|
|---|---|---|
|[DeepEP](DeepEP/experiments/megamoe)|[perf/ep64-wave-pipeline · 57baf41](https://github.com/sangzhenguo/DeepEP/tree/57baf41bb5ae4a47e7a5142557dc2234e7c8cfff)|构建 `tag32`，将返回卡号与行位置编码到一个 32 位整数。本仓另加 12 类设备事件。|
|[DeepGEMM-POD](DeepGEMM-POD/)|[develop/main · d488218](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/d488218ad678a81497a6422849d03894a1886b1c)|默认历史对照，保留原生 v11 计时和低时延发送实现。|
|[DeepEP 回归输入](baselines/DeepEP-b4adf14/)|[DeepEP · b4adf14](https://github.com/sangzhenguo/DeepEP/tree/b4adf14e8e5195a57b354c177830bd8cba8c5174/experiments/megamoe)|只给 DeepEP 原有用例提供历史内核与接口，避免依赖旧仓库 Git 历史。|

新实验请从本页的 [tools/lab.py](tools/lab.py) 进入。子目录保留来源仓库的历史文档和其他实验脚本。不要用旧 full 套件、旧 wheel 或旧打点文件代替本仓的 tag32。两个源码目录按各自 [DeepEP](DeepEP/LICENSE) 和 [POD](DeepGEMM-POD/LICENSE) 及文件内第三方许可保留原始声明。

**当前状态**　已做 CPU 合成样本、原生 POD 文件导出、脚本与构建准备检查。尚未在 Ascend950DT 上编译或执行。仓库未填入任何假定的性能收益。可直接查看 [五类事件、读图与下一步实验](docs/events.md) 和 [实验记录](docs/experiments.md)。

## 1　准备共享环境

按 8 机 × 8 卡、共享 Linux 路径和共享 Python 3.12 venv 编写。沿用集群中 CANN 9.3、torch 与 torch_npu 2.10、NumPy、wheel、setuptools、tree-sitter、tree-sitter-cpp 和支持 C++20 的编译器。用独立实验 venv，构建流程会安装对应 wheel。控制机需能 SSH 到 8 台机器，GitHub 账号要能读私有仓库。机器配置与输出留在共享盘，勿提交凭据或原始数据。

```bash
set -e
git clone --branch perf/ep64-tag32-optimization https://github.com/sangzhenguo/EP64-MegaMoE.git
cd EP64-MegaMoE
export LAB="$PWD"
git submodule update --init --recursive -- DeepEP/third-party/shmem DeepEP/third-party/catlass \
  DeepEP/third-party/deep_jit DeepEP/third-party/fmt \
  DeepGEMM-POD/third-party/deep-jit DeepGEMM-POD/third-party/magic_enum

# 换成 8 台机器都可见的实际路径
export EP64_VENV=/shared/ep64-venv
export ASCEND_ENV=/usr/local/Ascend/cann/set_env.sh
export HOSTS_FILE=/shared/hosts.json
export OUT=/shared/ep64-results/round01
source "$EP64_VENV/bin/activate"
source "$ASCEND_ENV"
export PATH="$EP64_VENV/bin:$PATH"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/source.txt"
git submodule status >> "$OUT/source.txt"
```

hosts.json 采用以下结构。换成你的私网地址，首机为主节点，保持卡位顺序不变。使用 Conda 时取消 EP64_VENV，设置 CONDA_BASE 和 CONDA_ENV。默认使用当前 SSH 用户和密钥，其他身份通过 REMOTE_USER、SSH_PORT、SSH_AUTH 配置。

```json
{"hosts":["192.0.2.1","192.0.2.2","192.0.2.3","192.0.2.4","192.0.2.5","192.0.2.6","192.0.2.7","192.0.2.8"]}
```

在与目标机器兼容的编译节点执行一次 POD 构建。使用非共享环境时，每个节点安装同一份 wheel。POD 的推理头文件会在运行时编译，构建说明见[原项目](DeepGEMM-POD/docs/megamoe-pod-inference.md)。

```bash
cd "$LAB/DeepGEMM-POD"
mkdir "$OUT/pod-wheel"
DG_USE_LOCAL_VERSION=0 python setup.py bdist_wheel --dist-dir "$OUT/pod-wheel"
python -m pip install --force-reinstall --no-deps "$OUT"/pod-wheel/deep_gemm_pod-*.whl
sha256sum "$OUT"/pod-wheel/*.whl > "$OUT/pod-wheel.sha256"
cd "$LAB"
python -c 'import deep_gemm_pod as p; from deep_gemm_pod.mega import timer; print(p.__file__); assert timer.TIMER_PROTOCOL_VERSION==11'
```

## 2　控制机准备 tag32

先打印计划。去掉 `--plan` 后，启动器通过 SSH 编译、分发并验证 tag32，执行精度、路径检查及逐卡计时。准备阶段使用 MASTER_PORT 和 SHMEM_PORT，选两个空闲端口。若使用同一个共享 venv，避免同时跑其他安装任务。

```bash
cd "$LAB"
export MASTER_PORT=29654 SHMEM_PORT=26733
python tools/lab.py prepare --hosts-file "$HOSTS_FILE" --sizes 128,512 --plan
python tools/lab.py prepare --hosts-file "$HOSTS_FILE" --sizes 128,512
```

将本次打印的 `[SUITE]` 路径赋给 SUITE。准备阶段的 `timer_samples.json` 用来查每轮最后结束的卡。可选的 inspect 会输出 slow_ranks.csv。此时显示 TIMING_ONLY 属正常现象，详细流水在下一步采集。

```bash
export SUITE="$LAB/DeepEP/benchmark-runs/flash_替换为实际编号"
python tools/lab.py inspect --suite "$SUITE" --bs 128 --dir "$OUT/bs128"
```

## 3　控制机采两套流水并生成报告

**默认 `--capture detail` 用于定位瓶颈。** `run` 和手动 `pair` 均分开执行以下步骤。原来已通过本仓 tag32 精度检查且软件和机器未变的 SUITE 可以直接复用。本次只改 Python 采集与分析工具，已有匹配的两个 wheel 可沿用。

1. 用 NPU Event 在设备上记录一次调用的起止时刻，前后各 30 轮关闭内部打点，中间两段打开内部打点检查开销。此时 Profiler 未开启。设备事件的范围可能包含启动间隙，不能与旧报告 Level0 的单个 Kernel Duration 直接混算。
2. 对两套实现分别用 `Level1 + PipeUtilization` 采集硬件流水利用率。64 卡执行相同步骤，只有选中的卡启动 Profiler。预热后各采 5 次 MegaMoE，内部打点关闭。原始整套输出保存在 `ep/hardware_R/` 和 `pod/hardware_R/` 下，包括工具链导出的 kernel_details CSV 和原生时间线。R 为全局卡号。
3. 退出 Profiler 后另启一次内部计时。逐核记录计算、通信、等待及汇总。12 类新增事件来自 DeepEP 内核自己的计时缓冲区。它们和第二步的硬件计数器属于不同次执行，时间轴独立。

**只测性能用 `--capture benchmark`。** 已有 SUITE 后，这条命令不启动 Profiler、不分配设备打点缓冲区、不生成打点 JSON。只执行两段各 30 轮的关闭打点测试。结果见 `report/performance.csv` 和每卡 `timing_R.csv`。手动 `pair` 与 `report` 两步都需传相同选项。准备阶段仍保留原来的 Level0 验证流程，用于输入匹配、精度及初次选卡。无需每次重新 prepare。

```bash
python tools/lab.py run --hosts-file "$HOSTS_FILE" --suite "$SUITE" --bs 128 \
  --capture benchmark --dir "$OUT/bench128" --port 29840
```

### 采集详细信息

每次选择三个连续空闲端口。run 自动读取本次 tag32 的输入和原始卡位，分别启动两个 64 卡作业。两边的计时、预热及最终流水采集独立。所有卡参与打点，自动保存初测中最常落后的两卡、一张普通卡和 0、8 号卡的原始流水，重复卡号会合并。也可加 `--ranks 0,8,21,42` 固定选卡。每个 BS、每次重复使用新目录。

```bash
python tools/lab.py run --hosts-file "$HOSTS_FILE" --suite "$SUITE" --bs 128 \
  --dir "$OUT/bs128" --port 29810 --plan
python tools/lab.py run --hosts-file "$HOSTS_FILE" --suite "$SUITE" --bs 128 \
  --dir "$OUT/bs128" --port 29810
python tools/lab.py run --hosts-file "$HOSTS_FILE" --suite "$SUITE" --bs 512 \
  --dir "$OUT/bs512" --port 29820
```

第二轮建议换新目录和端口，加 `--order pod-first` 交换顺序。每档至少复测三组，观察差距是否同方向。若节点重启、卡位变化或装过其他 DeepEP wheel，重新执行 prepare。每个选中卡每档 DeepEP 原始计时文件约 645 MiB，另需存放 POD、输出和 profiler 文件。每档建议预留数 GB 以上共享空间。显存也需容纳计时缓冲区。

已有自定义集群调度器时，可以用 `pair` 替代 run。每台机器执行同一条命令，只改变 NODE_RANK（0 至 7）。先激活同一环境，加载 CANN 并把 `$LAB/DeepEP/third-party/shmem/install/shmem/lib` 加入 LD_LIBRARY_PATH。等所有节点返回成功，再从控制机执行 report。若只需重新解析，保留 ep、pod，将旧 report 目录归档后执行 report。

```bash
python tools/lab.py pair --suite "$SUITE" --bs 128 --dir "$OUT/manual128" --node-rank "$NODE_RANK" --port 29830
# 所有节点完成后，仅控制机
python tools/lab.py report --suite "$SUITE" --bs 128 --dir "$OUT/manual128"
```

## 4　如何读结果

先打开 `$OUT/bs128/report/SUMMARY.md`。所有时间以微秒计，差值为 tag32 减 POD。正值表示 DeepEP 慢。每轮先取 64 卡最大耗时，再从前后各 30 轮关闭打点的样本计算 P50、P95 和 P99，即第 50、95、99 百分位。中间两段打开打点，只用于检查干扰。流水图来自额外一次运行。

|文件|用途|
|---|---|
|hardware.json|在 Perfetto 点击 MegaMoE，查看该次 Kernel 的原始字段、AIC 矩阵核心和 AIV 向量核心指标。每张卡和每个实现从各自第一条 Kernel 开始对齐。|
|hardware_kernels.csv、hardware_metrics.csv|逐次原始硬件指标及各卡中位数、最小值、最大值、有效采样数。比例沿用原始单位，无标记的数值不自动乘 100。|
|device_events.csv|逐卡核对 12 类内部事件的次数、首次开始、最后结束和单条执行线的最大累计时间。未出现标为 NOT_OBSERVED，结合实际分支判断。|
|performance.csv|查看关闭打点时的性能、两段漂移与打开打点的开销。沿用前后段差超过 P50 的 3% 或打点变化超过 20% 的复查标记。|
|coverage.json、output_errors.csv|查看每卡输入匹配、接口摘要、漏点、输出差异和发送行数。POD 相对误差仅供诊断，tag32 参考精度由 prepare 负责。|
|aligned.json、alignment.csv|用本地 Perfetto 看五类事件的相邻轨道。CSV 同时列出各自的首个、中位和最后一个观测时刻。|
|overview.json、milestones.csv|按两层矩阵乘的提交时间看算子启动、衔接、第二层提交和收尾。|
|rank_R_local.json、stages.csv|逐核下钻原始事件，结合专家编号、返回卡号、等待原因和核内重叠判断。|
|../logs/|若作业中断，按节点查看错误。原始数据在 ../ep 和 ../pod 下，勿混合不同重复轮次。|

新增详细采集遇到丢 Kernel、缺少矩阵或向量流水占比、无效值时，分析进程返回非零并保留已生成的流水和报告。查看 `coverage.json` 的 `hardware_errors`、`unobserved_device_events` 和原始表头。旧的 Level0 数据仍可解析内部事件，会提示硬件覆盖不足。无法从旧文件恢复当时未采集的硬件计数器。

若状态为 PARTIAL_COVERAGE，先查缺失优先级和真实分支，不把缺失记为零。若为 INCOMPLETE，修复异常再生成报告。离线工具检查 POD 的计时协议、入口和关键头文件，不能仅凭这些自动证明所有二进制源自指定提交，请保留 wheel 哈希。单卡本地时钟没有跨卡校准。

## 5　回归与自测

候选改动在六个目标档位关闭打点复测。还要对 DeepEP 原有 EP64 兼容用例执行回归，防止一个模型加速而其他模型大幅下降。下列命令会额外构建 DeepEP 上游回归基线，不启动其他 DeepGEMM 版本。

```bash
python tools/lab.py prepare --hosts-file "$HOSTS_FILE" --sizes 32,64,128,256,512,1024 --regression
```

原有规则覆盖 3 种模型、6 个兼容组合，排除项及原因见 regression_plan.json。单项 P50 回退至少 5% 或 P95 回退至少 10% 计一次警告。两项警告或一项严重回退（10% / 20%）判失败。默认快速测试不作回归通过声明。

离线测试需要 pytest、NumPy 和 Python 3.12。只用合成数据测试代码，不产生硬件成绩。

```bash
cd "$LAB"
M=DeepEP/experiments/megamoe
PYTHONPATH="$LAB/DeepEP:$LAB/$M/python:$LAB/$M/scripts" python -m pytest -q tools \
  "$M"/tests/w4a8/test_timer.py "$M"/tests/test_ep64_*.py
```
