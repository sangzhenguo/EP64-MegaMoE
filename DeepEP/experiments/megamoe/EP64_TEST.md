# Flash MegaMoE 八机逐项验证手册

**当前首选 `--suite power`。** 默认测试每卡 32、64、128、256、512、1024 行，比较 full 与综合候选 power_v1。用 `--suite power_search` 再加入三个单项候选。见[测试方法、复用同版本安装包和更新成绩](docs/ep64/power.md)。其他输入仅作专项或回归，历史命令可按需使用。

[第二轮实验与 DeepGEMM 同输入对比](docs/ep64/wave-pipeline.md) 说明如何测试短 Wave、压缩返回地址、重新分配尾块、调整提交门槛，以及如何用原始数据计算还差多少微秒。

查看[历次实测与判断变化](docs/ep64/README.md)。完成一轮后，按[记录模板](docs/ep64/TEMPLATE.md)新增目录，保留当时的依据、未覆盖项和下一轮要解决的问题。

**正式验证用 `--suite smoke --bs 32,512` 起步。** 它比较上游和同事整版的两档 Flash 输入，并默认复测仓库已有的 6 个适用用例，检查其他模型和大批量是否变慢。先看 [性能回归判定](#15-原有用例的性能回归判定)。需要快速检查安装时加 `--flash-only`，该次没有回归结论。建议在空闲集群和独立 Conda 环境执行，脚本会在八台机器上安装测试包。

本分支 [perf/ep64-wave-pipeline](https://github.com/sangzhenguo/DeepEP/tree/perf/ep64-wave-pipeline) 测试昇腾 950 上的 MegaMoE 融合推理。一次调用完成输入分发、专家计算、结果回传和加权求和。EP64 表示模型的专家分布在 64 张卡上。每卡一个进程，进程编号称为 rank。BS 表示**每张卡**本次处理的 token 行数，一行是一个输入位置的 5120 个特征。这里没有改动独立的 ElasticBuffer 通信接口。

## 1. 准备环境

### 1.1 确认机器及目录

- 用一台 Linux 控制机启动。8 台 Linux 计算节点各有 8 张空闲卡，同一节点可兼任控制机。控制机需能通过 SSH 访问所有节点，包括主节点自身。8 个 IPv4 地址必须分别绑定到不同机器的本地网卡，顺序决定 rank 分配。
- 仓库必须在控制机和 8 台节点以**相同绝对路径**挂载的共享目录中，均可读写。构建时主节点使用独立的临时源码目录，依赖、安装包和数据文件留在共享仓库。检查主节点临时盘和共享盘空间。每个变体都保留独立安装包，性能采样原始文件也可能很大。
- 准备一致的 Python ≥ 3.11、NumPy、匹配的 Torch 和 torch_npu、至少 CANN 9.2.0、CMake、C++ 编译器、Git 和 Ascend 编译工具。主节点要能安装 [构建依赖](../../requirements-build.txt)，内网可预设 pip 镜像。需要支持 UDMA 的板卡和通信环境。UDMA 是用通信硬件把结果直接写到其他卡显存的方式。MTE 是通过芯片搬运单元读写映射地址的方式。
- **每次运行会通过 pip 强制重装该实验的 ascend-deepep 包**，运行结束保留最后一版。请用专用环境。不要同时运行其他会安装这个包的任务，也不要在运行期间切换分支。脚本只锁住当前仓库的一次多机启动。请不要把密码或真实主机清单提交进仓库。

### 1.2 在共享盘拉取分支

以下命令都从新拉取的仓库根目录执行。将共享盘路径替换成实际路径。基线需要读取历史提交，请保留完整历史。

```bash
cd /path/to/shared
git clone --branch perf/ep64-wave-pipeline https://github.com/sangzhenguo/DeepEP.git DeepEP-wave
cd DeepEP-wave
git submodule update --init --recursive
git status --short --branch
git submodule status
git cat-file -t b4adf14e8e5195a57b354c177830bd8cba8c5174
```

最后一条应输出 `commit`。子模块行首不应出现 `-`、`+` 或 `U`。无法访问公网时可在有网络的机器准备完整仓库和子模块后整体同步，保留隐藏的 Git 目录和子模块元数据。构建会使用仓库固定版本的 SHMEM 通信库与 CATLASS 矩阵计算库，并复制 DeepJIT、fmt 的头文件。现有工作区有修改时请另拉测试副本。

### 1.3 在控制机填写节点信息

下面是文档示例地址，**请替换所有 8 个地址**。主节点排在第一个，负责构建。其他节点按列表顺序分配编号。例如第二台节点管理 rank 8～15。

```bash
export HOSTS_FILE="$HOME/ep64-hosts.json"
cat > "$HOSTS_FILE" <<'JSON'
{
  "hosts": [
    "192.0.2.11", "192.0.2.12", "192.0.2.13", "192.0.2.14",
    "192.0.2.15", "192.0.2.16", "192.0.2.17", "192.0.2.18"
  ],
  "master": "192.0.2.11"
}
JSON

export CONDA_BASE=/opt/miniconda3
export CONDA_ENV=deepep-ep64-test
export ASCEND_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
export REMOTE_USER="$(id -un)"
export SSH_AUTH=key
export SSH_PORT=22
export MASTER_PORT=29654
export SHMEM_PORT=26733
export EP64=experiments/megamoe/scripts/ep64.py
```

以上环境变量用于远程登录后的环境初始化。请确认每台机器上都有 `$CONDA_BASE/etc/profile.d/conda.sh`、同名 Conda 环境和 `$ASCEND_ENV`。两个端口必须不同、未占用且节点间互通。默认采用 SSH 密钥。如果集群使用口令方式，控制机需有 sshpass，设置 `SSH_AUTH=password` 后等待交互提示，不要把密码写进命令行。

### 1.4 先检查计划，再跑两个输入规模

```bash
python "$EP64" --hosts-file "$HOSTS_FILE" --suite smoke --experts 384 --bs 32,512 --plan
python "$EP64" --hosts-file "$HOSTS_FILE" --suite smoke --experts 384 --bs 32,512
```

`--plan` 只打印每个版本的精度和性能计划，不发起 SSH，不构建，不占用卡。检查 hosts、ep64_variant、num_experts、bs_values 和 activation_clamp。第二条命令实际运行，**只在控制机执行一次**。不需要逐机启动 torchrun。若先只验证精度，在第二条命令末尾加 `--accuracy-only`。

程序按以下顺序运行。

1. 检查 8 台主机、卡数、共享代码版本、CANN 和网络接口。在主节点临时目录生成本次版本并构建 wheel，即 Python 可直接安装的二进制包。各节点串行安装同一个文件并核对构建信息。
2. 为每个 BS 在 CPU 上生成或复用完整参考输出，再启动八机核对所有 token、每专家行数、重复累加计数及有限数值。首次生成参考可能很慢。缓存位于 `benchmark-golden/`，按模型、随机种子、路由、输入、限幅和参考代码区分。
3. 精度通过后，使用同一 wheel 做性能测量。会再执行环境检查和安装，不会为同一版本重新编译。单独做一次开计时诊断以检查真实设备路径。要求全卡使用 `mte_optimized` 融合程序。是否使用 UDMA 回传由设备端另行记录。
4. 任何编译失败、超时、精度失败、缺失 rank 或路径检查失败都会停止后续运行。已完成的实验保留。应看到 `[ACCURACY OVERALL] PASS`、`[EP64]` 和 `[CSV]`。每轮结束会更新汇总表。

### 1.5 原有用例的性能回归判定

**保留优化的条件是目标场景有收益，同时原有用例没有大范围变慢。** 性能回归测试把相同输入在改动前、改动后的执行耗时逐项对比，防止小批量提速掩盖其他场景退化。每个候选版本都与同一轮实测的 `upstream` 比较。若选了 `full`，其他候选还会和它独立比较，两个对照分别判定。关闭某项优化的对照版若失败，说明这个对照版本变慢，结合基线判断是否保留原优化。

[测试入口](scripts/ep64.py) 默认自动加入一次 `upstream`。每个版本构建一次，Flash 和原有模型复用相同安装包。所有用例先跑全量精度，再测每轮 64 卡最慢值的分位数。回归测试按[仓库原始配置](python/deep_ep_experimental/megamoe/configs/)读取模型、专家数量、每卡输入行数和种子，不强制 Flash 的激活截断值。回归组固定均衡路由，沿用本次 `--input`，变体之间统一采用第 4.3 节的配对计时方法。`--routing`、`--experts`、`--bs` 和 `--trace` 只改变 Flash 组。

| 原始模型 | 输入宽度 / 中间宽度 | 共享专家 | 每卡 BS | 覆盖内容 |
|---|---|---:|---|---|
| `deepseek_v4_pro` | 7168 / 3072 | 0 | 96、4096 | 去掉共享专家后的执行路径 |
| `deepseek_v4_pro_shared1` | 7168 / 3072 | 1 | 96、4096 | 同一宽度下的共享专家路径 |
| `deepseek_v4_1` | 5120 / 2304 | 1 | 8192、12288 | 超出 Flash 小批量优化范围的大输入 |

这 6 项各有一票。即使 BS 都为 96，两个 Pro 模型也分开统计。第一次完整测试会生成大输入的 CPU 参考数据，请预留时间、设备显存和磁盘空间。每个版本增加 3 组模型共 6 次多机启动流程，每组精度和性能各一次，每次按组中 BS 逐个启动任务。若资源不足，请先看节点日志，不能因机器无法跑完而记为通过。

**未覆盖项在计划和报告中逐项列明。** `model_1` 有 352 个专家，`smoke.json` 有 8 个专家，均无法均分给 64 张卡，分别涉及 1 档和 3 档 BS。`deepseek_v4_1` 的 BS16384 仅 FP8 输入和六路 BF16 输出就需要 1,090,519,040 字节，超过[当前通信区的 1 GiB 上限](../../csrc/runtime/session.hpp)，[另一套通信后端](csrc/plan_urma.cpp) 当前仅支持 4、8、16 卡。脚本保留原始形状，不把改小的输入算成原用例通过。本检查覆盖本分支改动的量化融合推理，独立通信和训练用例有各自的测试入口。

**判定规则可调。** 仓库的[持续集成说明](../../docs/ci.md)没有给出统一性能阈值。这里先用以下实验默认值。P50 是典型耗时的中位数，P95 表示 95% 的样本耗时不超过该值，用于检查较慢轮次。百分比按 100 × (候选耗时 − 对照耗时) / 对照耗时计算，正值代表变慢。

| 结果 | 针对同一候选与同一对照，在六项中检查 |
|---|---|
| PASS | 所有用例 P50 增幅均低于 5%，且 P95 增幅均低于 10% |
| WARN | 只有一项达到 P50 增加 5% 或 P95 增加 10%，且没达到严重阈值。需要单独复测该项 |
| FAIL | 至少两项达到上述警告线，或任意一项 P50 增加至少 10% 或 P95 增加至少 20%。同一用例两项都超线只计一次 |
| INCOMPLETE | 缺少实测基线、候选、精度、原始样本，或运行中断、不满足比较条件。不能作通过结论 |

任一对照失败，套件会先写明细，最后返回非零退出码。其他用例的提速不能抵消超限。只出现 WARN 时返回零，建议复测后再决定是否合入。可以用 `--regression-limit 3` 将 P50 警告线设为 3%，相应的 P95 警告线、P50 严重线、P95 严重线分别为 6%、6%、12%。测试前确定阈值。重算报告沿用该次计划中的阈值。

```bash
# 先确认计划，包含所有纳入和排除原因，不访问设备
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,keep3 --bs 32,128 --plan

# 同时测目标场景和六项原有用例。自动加入 upstream
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,keep3 --bs 32,128

# 只复查原有用例，适合对已筛选出来的候选做正式验收
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,keep3 --regression-only
```

`--flash-only` 和 `--accuracy-only` 会明确输出 `NOT RUN`，不能用于声称其他模型性能未退化。直接使用底层 `batch_launch.py` 也不会自动汇总多个版本。正式验收应使用上面的 `ep64.py` 入口。

## 2. 实验版本怎么选

### 2.1 版本来源和 Flash 组设置

- `upstream` 将临时副本中的 MegaMoE C++ 代码与 Python 调用接口还原到 [上游 b4adf14](https://github.com/lueelu/DeepEP/commit/b4adf14e8e5195a57b354c177830bd8cba8c5174)，保留共同测试工具。该版本的 `mega_moe/quantized` 与同事实际父提交 [03a2a4c](https://github.com/lueelu/DeepEP/commit/03a2a4c0813c96230d3fc8faa6aa09f510871a18) 内容相同。两版的其他运行时与通信依赖有差异。本实验不复刻旧整仓环境。
- `full` 以本分支合入的 [同事 f27a5cc](https://github.com/baimangmang3/DeepEP/commit/f27a5cc26b6d2822e0c6aae8171ccd901327dbe8) 为参照，增加诊断字段。只在额外的开计时调用中读取诊断数据。每个实验的源文件和编译选项由 [ep64_variants.py](scripts/ep64_variants.py) 生成，用户的工作目录保持干净。
- 固定 H=5120、中间层宽度 2304，每个 token 选 6 个路由专家，另有 1 个共享专家。路由专家 8 位激活、4 位权重，共享专家 8 位激活、8 位权重。默认输入 FP8，即提前量化到 8 位浮点格式，排除外部量化时间。使用 `--input bf16` 可测 16 位浮点输入在算子内量化的情况，两类时间独立比较。
- 固定种子 1234，硬截断阈值 10，CPU 参考也采用相同限制。路由权重在第二层矩阵计算后应用。平滑限幅、提前乘权重、原生 4 位激活会改变数值，未混入本轮等精度的性能对照。
- 同一个 BS 下按一项变化比较。隔离多个相互依赖的操作时，以整套协议作为一个因素，避免收发两端采用不同格式。以下 BS 范围是实验优先级，实际分支还受形状、每位专家收到的行数和设备资源影响。

### 2.2 分发及回传

Dispatch 是把输入分发给专家。Combine 是将专家结果送回原卡。Wave 是把一批专家行组织成一组，供通信和矩阵计算交错执行。向量核负责数据搬运和激活，矩阵核负责两层乘法，分别称作 AIV 和 AIC。

| 版本 | 相对 full 改动及目的 | 推荐每卡 BS |
|---|---|---|
| `no_inline` | 1～2 个路由索引也单独发送，测试把索引塞入计数字段能省多少通信 | 32、64、128 |
| `no_dense` | 收发两端恢复按专家排列的普通计数协议，测试紧密计数表与整表校验的组合收益 | 257、512、1024 |
| `no_wave` | 小批量按单个专家划分输入，比较跨专家均分任务的效果。对应行的完成发布也随原有单专家路径变化 | 32、128、256 |
| `no_prefix` | 重新从显存读取专家计数，不使用向量核保存的累计计数来规划范围 | 32、128 |
| `no_early_issue` | 恢复在激活与回传任务初始化后才进入分发循环，比较首读时间 | 32、128、512 |
| `no_first_tile` | 取消第一批至多 256 行的单独发布，按一般 Wave 上限取数 | 512、1024 |
| `no_udma` | 保留相同的运行环境，关闭设备端按目标卡远程写，使用原 MTE 回传和配套同步。这个差值覆盖整套回传协议 | 32、128、512、1024 |
| `no_batch` | 保留 UDMA，每行单独提交。观察是否减少请求提交次数 | 256、512、1024 |
| `early_quiet` | 先确认本核发出的请求完成，再做输出。测试把发送完成确认延到输出之后的收益 | 128、512、1024 |

均衡路由下，BS32～128 的同一来源卡发给同一专家通常只有 1～2 行，达不到批量提交至少 4 行的门槛。这时 `no_batch` 可作为噪声对照。建议在 BS512 检查 `full` 的 `batching_cores` 大于零，再判断批量提交收益。

### 2.3 两层矩阵计算和共享专家

GMM1 和 GMM2 是专家的第一、第二层分组矩阵乘法。UB 是向量核保存中间数据的片上空间。每一项分别与 `full` 比较。

| 版本 | 只改变这一项 | 推荐条件 |
|---|---|---|
| `no_origins` | 恢复各层从核 0 开始分配，检查跨阶段连续分核对最后一颗核的影响。保留独立的反向分核特殊条件 | 384 专家各档、448 专家 BS128 或 1024 |
| `no_bias` | 关闭首波预留两组的偏移，所有任务游标一起复原 | 384 专家，257～512 且每波 4 组、第二层延后一波 |
| `no_reverse` | 关闭第二层反向分核，仍从零开始分配 | 448 专家，257～512 |
| `no_split` | 取消第二层特定长段的 256 行拆分，计算和回传游标一起改变 | 384 专家 BS512，或两种专家数 BS1024 |
| `act64` | 激活分块从 128 行恢复为 64 行，主机预算和内核保持一致 | 128、256、512、1024 |
| `no_reuse` | 重新准备共享专家输入，衡量直接使用已有 FP8 数据和缩放系数的收益 | FP8 输入，32、128、512 |
| `no_native_b` | 关闭共享专家第一层 FP8 权重直读，走向量核准备流程 | 32、128、512 |
| `serial_route` | 先完成路由并在本卡同步，再启动共享专家第一层。测量重叠执行与额外同步的合计差异 | 32、128、512 |
| `aiv_writeback` | 共享专家第二层恢复向量核写回及配套完成通知，比较矩阵核直接写回 | 128、512、1024 |
| `no_defer_store` | 共享激活写出后立即确认，不借用后续路由激活的完成事件 | 257～1024 且有后续激活 |
| `no_flag_group` | 共享专家进度改为从头逐条检查，去掉四条一组检查和已完成位置复用 | 384 专家，513～1024 |

### 2.4 新的候选优化

下列 7 个版本是在同事整版上**增加**优化的实验。它们都保留原权重相乘位置和模型精度，未在本分支中默认开启。首次建议先测精度，再评估是否提速。

| 版本 | 做法与观察点 |
|---|---|
| `keep2`、`keep3`、`keep_max` | 为减少每次等远端读完的时间，在发下一行前分别允许保留 2、3、最多 5 行未写回的数据，始终小于可用槽数。默认 full 为 1。优先测 32、64、128、256。 |
| `early_reduce` | 输出同步前只扫描一次。检查每个 token 所有来源卡的本轮完成标记和共享结果计数，满足条件就提前求和。用位图跳过已算行，保留最后的全体同步和轮次更新。查看 early_tokens。它依赖现有有序回传标记，不读取未完成的部分行。 |
| `first_expert` | 先单独等 0 号本地专家的 64 个本轮计数，最多分发它的前 256 行，之后正常重读整表，并跨过已发出的第一组。若该专家为空则回到原流程。它能提前搬运输入，矩阵核仍需完整计数表。测试 32、128、257、512，并检查 first_expert_rows。 |
| `cast4`、`cast8` | 转换 4 位路由权重时，分别先处理 4 或 8 个向量再集中写入 UB，保留原来的交错布局和倍率。测试 32、64、128，关注准备权重的时间和寄存器占用。 |

## 3. 可直接运行的命令

每组会分别编译其中的版本。若只能短时间使用八机，建议优先运行前三条。每条命令都是一个独立目录，比较时用该目录内的 `full`。只测某几项时使用 `--variants`，名称用英文逗号连接，不要带空格。

```bash
# 1. 上游与同事版的完整输入规模
python "$EP64" --hosts-file "$HOSTS_FILE" --suite smoke --bs 32,64,128,256,512,1024

# 2. 小批量，分开看索引压缩和读取并发
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,no_inline,keep2,keep3,keep_max --bs 32,64,128

# 3. 分开看回传方式、批量提交和提前求和
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,no_udma,no_batch,early_quiet,early_reduce --bs 128,512,1024

# 4. 首个专家预取，两种权重批量转换，提前求和
python "$EP64" --hosts-file "$HOSTS_FILE" --suite new --bs 32,128,257,512 --trace

# 5. 专家分核切换边界
python "$EP64" --hosts-file "$HOSTS_FILE" --experts 384 --variants full,no_origins,no_bias,no_split --bs 256,257,512,513,1024
python "$EP64" --hosts-file "$HOSTS_FILE" --experts 448 --variants full,no_reverse,no_split --bs 256,257,512,513,1024

# 6. 共享专家，比较 FP8 复用和其他计算路径
python "$EP64" --hosts-file "$HOSTS_FILE" --suite shared --bs 32,128,512,1024

# 7. 随机路由、极端热点、回退边界，先做精度
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,early_reduce,first_expert --routing random --bs 33,129,257,513 --accuracy-only
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,early_reduce,first_expert --routing skewed --bs 32,128 --accuracy-only
python "$EP64" --hosts-file "$HOSTS_FILE" --variants upstream,full,act64 --bs 1024,1025 --accuracy-only
```

`balanced` 按目标卡轮转，`random` 为每行随机选择不同专家，包含负的路由权重，`skewed` 让所有 token 都选最前面的 6 位专家，很多卡会没有路由任务。热点模式对接收显存和 CPU 参考计算压力较大，先从小 BS 开始。1025 只测快路径退出，不代表 1024 内的收益。

| 预设组 | 内容 |
|---|---|
| `smoke` | 上游和同事整版，默认组 |
| `small` | 小批量分发、索引、前缀复用、提前发起与三个并发深度 |
| `transport` | 回传、批量提交、完成检查、紧密计数与首块发布 |
| `compute` | 两层分核、共享输入和第一层权重、激活大小及同步 |
| `shared` | 共享专家、路由并行、第二层写回与同步 |
| `new` | 提前求和、首专家预取、4/8 向量批量转换 |
| `pipeline` | 小批量每波工作量与返回地址压缩，含 full |
| `tails` | full、原边界分段对照和末两块重新分配 |
| `submit` | full、逐条提交、提前确认及 2 行和 3 行门槛 |
| `power` | full 与 power_v1，默认六个 2 的幂次主档 |
| `power_search` | 上述两版加 power_compact、power_reuse、power_batch2 |
| `all` | 41 个版本全部跑一遍。给定专家数、BS、路由下部分条件不会触发，不能将无差异一概解释为无收益 |

只运行特定阶段时，可以使用底层脚本。下面示例用于构建或复用同一 wheel。第一次只构建部署，找到输出目录内 `artifacts.json` 的 wheel 字段。请把下一行示例路径换成实际值。

```bash
LAUNCH=experiments/megamoe/scripts/batch_launch.py
python "$LAUNCH" --hosts-file "$HOSTS_FILE" --ep64-variant full --ep64-experts 384 --bs-values 128 --prepare-only
WHEEL=/shared/path/to/dist/build-xxxx/ascend_deepep-xxxx.whl
python "$LAUNCH" --hosts-file "$HOSTS_FILE" --ep64-variant full --ep64-experts 384 --bs-values 128 --mode accuracy --no-timer --wheel "$WHEEL"
python "$LAUNCH" --hosts-file "$HOSTS_FILE" --ep64-variant full --ep64-experts 384 --bs-values 128 --mode perf --measure-timer --no-timer --wheel "$WHEEL"
```

底层命令各自生成原始目录，不自动拼成套件。复测性能前检查精度已通过，并检查两个 `artifacts.json` 中的 `wheel_sha256` 相同。上层入口默认已经完成这些步骤。不要使用 `--skip-build` 猜测当前安装包对应的变体。

## 4. 结果怎么看

### 4.1 先看完整性

`[SUITE]` 后面的路径是这一组的目录，`[OUTPUT]` 是单次精度或性能运行的目录。两者都位于仓库根目录的 `benchmark-runs/` 下。运行成功后会产生以下文件。

```text
benchmark-runs/
├── flash_日期_编号/
│   ├── runs.json                  已完成的原始运行目录名，按顺序排列
│   ├── summary.csv                总表，按 config 和 BS 区分不同场景
│   ├── regression_plan.json       预定版本、阈值、纳入用例与排除原因
│   ├── regression.csv             每项耗时、P50/P95 变化、精确输出比较及原始目录
│   └── regression.json            总判定和每个候选相对各基线的变慢项数
└── ep64_日期_编号/
    ├── launch.json                机器、输入规模和运行参数，含内部地址
    ├── ep64_build.json            源码提交、变体与实际编译参数
    ├── artifacts.json             安装包绝对路径、文件摘要和构建信息
    ├── logs/                      8 台机器各个阶段的日志
    ├── summary.txt                单次精度或性能摘要
    ├── success.json               所有指定步骤成功后才写入
    └── bs_128/
        ├── rank_0/bs_128/
        │   ├── ep64_probe.json    64 卡额外诊断调用的结果
        │   ├── accuracy.json      精度运行的 64 卡报告
        │   ├── timer_pair.json    性能运行的总统计
        │   └── timer_samples.json 当前卡每轮原始耗时
        ├── rank_1/...             其余 63 张卡的原始数据
        └── bs_128/timer/          可选的前 8 卡时间线和阶段报告
```

精度和性能的文件分布在两个不同的 `ep64_*` 目录。保留原目录名及相对位置，可在没有 NPU 的机器上重新统计。

```bash
python "$EP64" --report benchmark-runs/flash_实际日期_编号
```

重新统计逐轮读取 64 卡的原始文件，要求每卡 4 个阶段、每阶段 30 个有效样本，并与 rank 0 的汇总交叉验证。运行中断后可重新查看已完成的记录。排除故障后，用 `--variants full,失败版本` 重跑同一批 BS。不要把不完整的目录手工加进 runs.json。

### 4.2 再看精度

1. 检查 `PASS`、`FULL`、`counts=PASS`、`cumulative_counts=PASS`。沿用仓库 CPU 混合误差判定，每张卡误差超过 0.01 的元素占比不能超过 5%，最大混合误差不能超过 0.1，结果必须是有限数。
2. 汇总表中的 `exact_vs_full` 比较所有卡的完整输出摘要。True 表示把输出转换成 float32 后字节相同。False 说明输出发生变化，即使仍通过 CPU 容差也需要复查。重点比较提前求和、并发读和首专家预取。要定位具体卡，可以按 rank 比较两份 accuracy.json 的 output_sha256。
3. 同一变体性能运行必须复用精度通过的安装包。开关计时另有数值容差检查。单次精度通过无法排除偶发时序问题，建议对候选版本重复跑随机和热点路由。每个 BS 会重启进程，当前命令没有覆盖在同一缓冲区内交替执行不同 BS。

### 4.3 判断性能与优化是否触发

性能组使用关、开、开、关四个计时阶段。每个阶段预热 10 轮，采集 30 轮。每轮清理二级缓存并做设备端对齐，在该轮全部 64 张卡中取最大耗时。关闭内部打点的两组共 60 个最慢卡耗时用于性能结论。外部预量化、建链、编译和安装不计入此耗时。

| 列 | 解读 |
|---|---|
| `p50_us`、`p95_us`、`p99_us` | 单位微秒，分别是中位数和第 95、99 百分位。后两项用于观察较慢轮次，60 个样本的 P99 很容易被个别慢轮影响 |
| `delta_vs_full_us` | 当前版本 P50 减去 full P50。正值表示当前版本更慢，负值表示当前版本更快 |
| `delta_vs_full_pct` | 100 × (当前 P50 / full P50 − 1)，分母是 full。要计算同事版相对上游节约的百分比，使用 100 × (上游 P50 − full P50) / 上游 P50 |
| `first_off_15th_us`、`last_off_15th_us` | 两组关闭打点的 30 个样本分别排序，取第 15 个值。方便对照原提交的统计方法，硬件与代码仍可能不同 |
| `timer_cost_pct` | 打开设备计时对 P50 的影响。观察内部阶段时参考，最终比较用关打点数据 |
| `transport` | 来自本次额外诊断调用。full 等在 BS≤1024 预期 udma，no_udma 和 1025 预期 mte。upstream_mte 根据原版执行计划标注，原版没有额外设备标记 |
| `batching_cores` | 在任一回传段用过批量提交的通信核数，跨 64 卡相加，每卡最多 32 个。该项不等于请求数 |
| `early_tokens` | 提前求和成功的 token 数，最大为 64 × BS。只对 early_reduce 有意义 |
| `first_expert_rows` | 每张卡首位专家提前搬入的行数求和，每卡最多 256 行。只对 first_expert 有意义 |

例如 `full=150 µs`、`no_inline=158 µs`，差值为 +8 µs，说明这一轮保留索引压缩更快。若 `keep3=144 µs`，差值为 −6 µs，说明增大并发值得复测。以上是示例数据。对于取值为零的触发计数，请先换能触发它的 BS 或路由。普通脚本输出的 `mean_us` 按每轮最快卡计算，不能用来替代本表。

建议对有希望的版本交换顺序再跑，例如 `--variants full,keep3` 和 `--variants keep3,full`。至少比较三次，查看两次关打点样本是否有明显漂移，并确认 P95、数值和其他重点 BS 没有明显回退。不同开关会互相影响，单项节省的微秒数不能直接相加。

### 4.4 用时间线解释差异

`--trace` 额外输出主节点 rank 0～7 的时间线。若最慢卡在其他节点，这 8 张卡的时间线不能代表那张卡。建议先用各卡 timer_samples.json 找出慢卡，再看对应节点日志。

- 首批分发重点看 `AIV_ROUTE_MASK`、`AIV_DISPATCH_ISSUE`、`AIC_GMM1_WAIT` 和第一层第一次 `AIC_GMM1_ISSUE`。首专家预取发生在常规分发计时区间之前，结合 first_expert_rows 和第一次矩阵计算时刻解读。
- 权重转换重点看 `AIV_GMM1_PROLOGUE` 和 `AIV_GMM2_PROLOGUE`，同时检查矩阵核是否减少了等待。
- 回传重点看 `AIV_COMBINE_ISSUE`、`AIV_FINAL_CROSS_RANK_WAIT`、`AIV_UNPERMUTE` 及完整内核耗时。提前求和在最终同步之前执行，剩余求和时间缩短不等于整轮更快。AIV_COMBINE_WAIT 同时用于等待矩阵结果和发送完成，不能全部当作通信耗时。

## 5. 排障与复验

| 现象 | 检查方法 |
|---|---|
| 缺少子模块、DeepJIT 头文件或找不到上游提交 | 检查 `git submodule status`，在完整克隆中执行第 1.2 节命令。浅克隆缺历史时先取回上游 b4adf14 |
| 预检查拒绝启动 | 看 `logs/node_*_preflight.log`，确认 8 个不同系统、网卡地址、8 张空闲卡、路径、已跟踪文件和子模块状态 |
| 编译失败 | 看 `logs/node_0_prepare.log` 中第一条编译错误以及 [EP64 BUILD] 行。确保主节点临时盘可写、CANN 版本匹配、有构建依赖。大输入提示 resident UB unsupported 时先核对模型和最大容量，再比较 act64 |
| 精度不通过 | 先看失败 rank 的最大误差和专家计数。计数错误优先排查路由、轮次和首组是否重复。计数正确但输出不同，检查权重、限幅、数据顺序与写入完成时机 |
| 提示路径不符 | 1 代表 MTE，2 代表 UDMA，0 表示未读到有效标记。确认实际使用了本分支生成的包、64 张卡、每卡 32 个矩阵核、SHMEM 队列及硬件能力。仅有 MTE 时可单独比较 `upstream,no_udma`，此时没有 full 差值 |
| 个别卡等待或超时 | 记录最后成功阶段和 BS，按节点查看对应日志。用 `--timeout 1800` 等调整单阶段时限。SSH 失败或长时间卡住时先确认远端进程已退出再重试。不要同时启动多个会占用同组卡的套件 |
| 表中没有差值 | 没选 full，或 full 仍未成功完成。每个新目录独立比较，建议把 full 放进同一条命令 |

### 离线测试

在 Linux 仓库根目录使用装有 NumPy、pytest 的 Python 环境运行下列命令，可验证计划、输出汇总、计时协议、参考计算和已有启动脚本。它不会连接八机。

```bash
export PYTHONPATH="$PWD/experiments/megamoe/python:$PWD/experiments/megamoe/scripts:$PWD"
python -m pytest -q experiments/megamoe/tests/{test_ep64_suite,test_ep64_regression,test_launch,test_performance}.py \
  experiments/megamoe/tests/w4a8/{test_reference,test_golden,test_timer,test_breakdown,test_kernel_profiling}.py
```

### 结果交接

内部复盘优先保留 summary.csv、runs.json、对应变体的 ep64_build.json、summary.txt、accuracy.json、ep64_probe.json、timer_pair.json 与所有卡的 timer_samples.json。若某一项出现回退，补充该项及 full 的时间线。分享给外部人员前检查内部地址、用户名和路径等信息。

这是一条实验分支。候选内核仍需在目标机器通过编译、精度、稳定性和性能验证。完整的按行哨兵协议、双接收区、端口重排和原生 4 位激活不在这组实验中。
