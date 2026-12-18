# Flash EP64 第二轮实验设计与 DeepGEMM 对照

**先跑 full、tag32、wave2，再跑尾块和提交门槛。** 这里用小批量检查第一批结果能否更早回传，用边界输入检查小尾块是否拖慢整轮。此页记录实验设计，设备性能与精度结论待实测。沿用 DeepEP 的路由索引、分发读取、CATLASS 矩阵库、共享专家、SHMEM 远程写、输出加权和与原有接口。没有引入 DeepGEMM 内核或在 DeepEP 中调用它。DeepGEMM 只在独立作业中作为对照。

[第一轮数据](2026-12-16-r01/README.md) · [测试环境和 6 项回归规则](../../EP64_TEST.md) · [调度实现](../../csrc/kernels/mega_moe/quantized/common/ep64_pipeline.hpp) · [差距报告工具](../../scripts/ep64_gap.py)

## 1. 上一轮改变了什么

第一轮 384 个路由专家、每卡 6 位专家、每个输入选 6 位专家、1 位共享专家，均衡路由。BS 为每卡输入行数。一行称为一个 token。记录的 P50 是先取每轮 64 卡中最大的内核耗时，再对这些值取中位数，单位微秒。

| BS | 上游 DeepEP | 同事版 full | 恢复原回传的 no_udma | 下一步要解释的现象 |
|---:|---:|---:|---:|---|
| 32 | 176.434 | 139.736 | 144.575 | 关闭远程直接写后仍比上游少 31.859 微秒，优先查启动和任务交错 |
| 128 | 287.201 | 196.206 | 250.913 | 批量回传核数为零，直接回传方案仍有 54.707 微秒差异 |
| 512 | 709.981 | 439.512 | 642.064 | 2048 个核至少批量提交过一次，但需分清实际提交次数、回传等待和尾块影响 |

当前没有同机、同一输入逐卡核对过的 DeepGEMM 时间。旧的 PR 候选、不同机器及每卡输入数量有浮动的历史报告只供参考。默认以上游 DeepSeek [fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7) 为第一目标。可另外测 [d488218 优化版](https://github.com/baimangmang3/DeepGEMM-Ascend-public/tree/d488218ad678a81497a6422849d03894a1886b1c)，两组分开报告。第一轮集群使用的 90262d8 未在公开仓核实。新分支从 1627a21 建立，请在目标 CANN 和工具链上重测 full。

## 2. 八个新开关

### 2.1 让第二层更早开始

Wave 是 DeepEP 一起调度的一批专家行组，每组最多 256 行。两层矩阵计算称为 GMM1 和 GMM2。当前 Flash 小批量每波预算为 8 组。384 专家、均衡、BS≤256 时本卡通常只有 6 组，GMM2 要等本波 GMM1 的任务都发出。按每组 18 个第一层列任务计算，2 组已有 36 个任务，可覆盖 32 个矩阵核一轮。缩小 Wave 有机会让前两位专家提早进入第二层和回传，但增加在两层之间切换的次数。

```text
full     GMM1(0..5) → GMM2(0..5) → 最后回传
wave2    GMM1(0,1) → GMM2(0,1) → GMM1(2,3) → GMM2(2,3) → …
```

这是任务发出顺序示意。实际硬件可重叠。保留原本的权重准备、激活完成事件和第二层完成通知。分发、计算、激活和完成确认共同使用同一组容量。仅在指定 Flash 形状、固定输入、非计算重放、BS≤256 时改变。

| 版本 | 改动 | 观察 |
|---|---|---|
| `wave2` | 每波最多 2 个行组 | 首个 GMM2 和首个回传是否提前，最后一核是否更早结束 |
| `wave3` | 每波最多 3 个行组 | 与 wave2 对比，判断多切换一次的代价 |
| `tag32` | 将目标卡号和 token×6+槽号写到现有 32 位整数。最高位是编码标记，6 位卡号、低 16 位行号。保留 8 个整数的记录步长和默认第二层后加权 | 省掉默认路径的两次标量写以及回传端重新读字段、还原行号的工作。记录占用的空间并未缩小 |
| `wave2_tag` | 只组合 wave2 和 tag32 | 同时比较 full、wave2、tag32，检查两项是否相互抵消 |

原来的打包代码要求提前取路由权重。这里把返回地址编码与权重计算位置分开。所有回传消费者已能识别标记，包含本地回写和 MTE 搬运路径。tag32 适用于指定 Flash 形状、BS1～1024。这里的打包只影响本地记录，与 no_inline 测的跨卡计数字段不同。

### 2.2 只重排每位专家最后两个块

原有 DeepEP 以固定的 256 行为边界，257 行的专家可能留下 1 行尾块。新实验保留原有内存地址顺序、专家顺序、行组总数和分核轮转，只在本卡 BS257～1024 且某位专家实际行数超过 256、除以 256 的余数为 1～64 时处理最后两组。

| 专家实际行数 | tail_control | tail192 |
|---:|---|---|
| 256 | 256 | 256 |
| 257 | 256 + 1 | 192 + 65 |
| 320 | 256 + 64 | 192 + 128 |
| 321 | 原分块 | 原分块 |
| 513 | 256 + 256 + 1 | 256 + 192 + 65 |

`tail_control` 先把最后两组单独提交，保持原行数，用来测额外切段的成本。`tail192` 将倒数第二组的 64 行移给末组。选择 192，是为了让末组至多 128 行，适配 DeepEP 现有的 128 行激活工作区，同时保留前面已满块的边界。DeepGEMM 按 16 行小单位平衡整个专家，本试验只调整末两组。

**核间同步保证**　分发、GMM1、激活、GMM2 回放及回传使用同一物理行边界。末组起点若为 192、448 等，访问数据仍用真实行号，完成计数必须落在下一个逻辑槽。例如 257 行时，槽 0 等 192 行、槽 1 等 65 行。分发先按物理地址写数据，仅在提交完成通知时平移计数区间。只改矩阵切片或只改发送范围会出现漏行或等待错误。运行时检查挂起、重复行、专家计数和逐元素输出。这里没有改变小批量跨专家分发，故 BS256 随机路由即使专家超过 256 行也保留原路径。

### 2.3 缩短短段的提交等待

UDMA 让通信硬件直接把结果写进目标卡显存。每一行有独立写请求，多个请求可以一起提交。full 至少 4 行才批量提交，每批最多 16 行。`batch2` 和 `batch3` 只把门槛降到 2 行、3 行。所有版本保留每张目标卡的原始发送队列、完成标记和最终发送确认。

均衡 384 专家时，BS128、192、256 对应每个非空来源与专家段约 2、3、4 行。原门槛在 BS192 下没有批量机会。若提交次数明显减少但内核时延反而增加，优先保留原门槛，检查短段生成批量请求的成本。不要用提交次数替代性能结论。

## 3. 从一台控制机发起 DeepEP 测试

单独克隆本分支，按[八机准备步骤](../../EP64_TEST.md)配置共享挂载、Python 环境和 HOSTS_FILE。使用空闲的 8 机 × 8 卡和专用 Conda 环境。脚本会在全部节点安装实验包。仓库检查的是 CANN 最低版本 9.2.0，本轮建议固定与上一轮一致的 9.3.0 环境。两处主机也会包含的 Flash 判断函数改用该文件已有的 HOST_DEVICE 声明。仍需真实编译验证。

```bash
git clone -b perf/ep64-wave-pipeline https://github.com/sangzhenguo/DeepEP.git DeepEP-wave
cd DeepEP-wave
git submodule update --init --recursive
export EP64=experiments/megamoe/scripts/ep64.py
# 已按测试手册设置 HOSTS_FILE、CONDA_BASE、CONDA_ENV、ASCEND_ENV
python "$EP64" --hosts-file "$HOSTS_FILE" --flash-only --variants full,tag32,wave2 --bs 32,128 --plan
python "$EP64" --hosts-file "$HOSTS_FILE" --flash-only --variants full,tag32,wave2 --bs 32,128
```

优先用上一条完成首次筛选。以下是可分别运行的扩展实验，每次运行各自的 full，避免混用基线。耗时较长时可以先加 `--accuracy-only` 并去掉 `--flash-only`。每个版本的性能测量前已有 CPU 完整参考检查。

```bash
python "$EP64" --hosts-file "$HOSTS_FILE" --suite pipeline --bs 32,64,128,192,256,257 --flash-only --trace
python "$EP64" --hosts-file "$HOSTS_FILE" --suite tails --bs 256,257,288,320,321,512,513,576,577,1024 --flash-only
python "$EP64" --hosts-file "$HOSTS_FILE" --suite submit --bs 64,128,192,224,256,512 --flash-only
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,tag32,wave2,tail_control,tail192 --bs 128,257,512,513 --routing random --flash-only
python "$EP64" --hosts-file "$HOSTS_FILE" --experts 448 --variants full,wave2,tag32,tail192 --bs 32,128,320,512 --routing random --flash-only
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,wave2,tag32,tail192 --routing skewed --bs 32,257 --accuracy-only
```

热点路由会集中到少数卡，先确认设备内存。若生成额外时间线，首 8 卡只反映主节点。分别检查第一次路由 GMM1、GMM2、回传的开始时间和整轮结束时间。观察 64 卡中最慢卡是否更换，不要把任一阶段缩短直接当作整轮加速。

**正式验证**　筛选后去掉 `--flash-only`，将实际要保留的候选放进同一次运行。例如：

```bash
python "$EP64" --hosts-file "$HOSTS_FILE" --variants full,tag32,wave2 --bs 32,64,128,256,512,1024
```

这会自动加入上游 DeepEP 和 6 个兼容的原有用例。按默认规则，相对任一对照有两项达到 P50 +5% 或 P95 +10%，或一项达到 P50 +10% 或 P95 +20% 即失败。注意包括 BS8192 和 12288 的大输入。没有原有回归通过结果，不把候选设为默认。

## 4. 单独测原版 DeepGEMM

[ep64_gap.py](../../scripts/ep64_gap.py) 从本分支新生成的 `flash_*` 目录读取 full 的配置。它在独立进程中调用已安装的 DeepGEMM。需要有本分支生成的 DeepEP wheel 和已验证来源的 DeepGEMM 包。不会自动替换 DeepGEMM。如果两个包的二进制依赖冲突，可用另一套 Torch、torch_npu 和 CANN 版本相同的环境，并安装本分支的测试包以复用输入和计时函数。

先在控制机查看 DeepEP 输出的 `[SUITE]` 目录。每台节点必须按原 hosts 顺序使用相同的 NODE_RANK，主机为 0，其余为 1～7。设置相同的主机地址和端口。每卡进程编号与物理设备映射必须相同。DeepEP 完成并退出后，在所有 8 台机器上分别执行下面的命令。每档 BS 启动一次，只有当上一次作业完全退出后再换 BS。下面示例对应首次筛选的 32、128 两档。

```bash
# 在每台计算节点上，激活测试环境并进入相同路径的 DeepEP-wave 仓库根目录。
export SUITE=/shared/DeepEP-wave/benchmark-runs/flash_实际编号
export TARGET=/shared/measurements/stock_唯一编号
export MASTER_ADDR=192.0.2.11
export NODE_RANK=0    # 按原节点顺序分别改为 0～7
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1
export ENGINE=deep_gemm
export REV=fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
python -c 'import deep_gemm; print(deep_gemm.__file__)'
set -e
for BS in 32 128; do
  python -m torch.distributed.run --nnodes 8 --nproc-per-node 8 --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_ADDR" --master-port "$((29600 + BS))" --max-restarts 0 \
    experiments/megamoe/scripts/ep64_gap.py collect --suite "$SUITE" --target "$TARGET" \
    --bs "$BS" --engine "$ENGINE" --revision "$REV"
done
```

请把示例地址、目录、版本改为实值，使用没有被占用的端口。不允许复用已有的单卡输出目录。若要对照优化版，另建 TARGET，使用已安装的 `deep_gemm_pod`，设置 `ENGINE=deep_gemm_pod` 和实际对应的 `REV`。版本号由操作者声明，脚本额外核对各卡 Python 入口文件摘要，不能据此自动证明二进制来自哪个提交。

采集后只在控制机做比较。对完整目录，省略 `--bs` 会逐档检查对应的 DeepGEMM 文件。只采集了部分 BS 时，明确指定单个 `--bs`。

```bash
python experiments/megamoe/scripts/ep64_gap.py compare --suite "$SUITE" --target "$TARGET"
python experiments/megamoe/scripts/ep64_gap.py compare --suite "$SUITE" --target "$TARGET" --bs 128
```

比较前，脚本重新检查 DeepEP 原始精度与性能记录。若该组启用了原有用例回归且失败，先查看 regression.csv。旧分支缺少 match.json，无法用于本次匹配。不能把以前某个提交的 P50 填进缺失的参考数据。

### 什么可以直接比较

- 仅限每卡等长、提前量化的 FP8 Flash 输入、共享专家 8 位、硬截断 10。以同一套生成函数重建所有卡的输入、缩放、路由编号、权重和两层原始专家参数，按字节核对摘要。提供给 DeepGEMM 时把每两个缩放字节按原顺序视作一个 16 位整数。调用低时延路径，关闭额外的归一化，不把量化、初始化、首次编译和权重格式转换计入耗时。
- 逐卡核对 Torch、torch_npu、CANN 编译版本信息、节点启动标识摘要、设备可见顺序与本地编号。节点重启后需要重新建立配对数据。结合实际设备频率、功耗模式、后台负载与通信拓扑复查，脚本不能锁定这些运行条件。
- 两边使用相同的同步、清二级缓存、两次集合通信对齐及 NPU profiler 读取逻辑。各阶段 10 轮预热、30 轮采样。DeepEP 是关、开、开、关；原版 DeepGEMM 没有内核计时参数，四段全部关闭内部计时。两边**只取第一、四段**。逐轮先取 64 卡最大值，再计算 60 个值的中位数 P50 和较慢轮次的第 95、99 百分位。两个中间阶段不同，注意热状态漂移。
- DeepGEMM 侧检查输出有限和本卡专家接收数。DeepEP 使用自身的 CPU 全量参考。两边应用路由权重的时机与量化舍入可能不同，这份差距表是对同一原始负载的性能比较，不证明模型数值等价。

## 5. 结果判读

在 SUITE 内查看 `summary.csv` 和 `gap_deep_gemm.csv`。优化版对应 `gap_deep_gemm_pod.csv`。比较单个输入规模时文件名带 `_bs128` 等后缀。只筛选 config 为 flash 且有性能数据的行。下列单位均为微秒，百分比列除外。

| 字段 | 如何使用 |
|---|---|
| wave_groups / packed_route | 每波允许的行组数、地址压缩路径是否选中。用于排除“测了开关却没有生效” |
| remote_rows / batched_rows / submissions | 额外诊断调用的跨卡数据行数、其中进入批量的行数、按每批最多 16 行统计的数据提交次数。不包含结束标记，也不代表物理报文数 |
| tail_experts | 所有卡满足最后两组重切条件的本地专家数量。只对两个 tail 版本有意义。均衡 384 专家、BS257 时预期为 384，BS256、321、512 时为 0 |
| exact_vs_full | 本版本与 full 的 DeepEP 输出摘要是否完全相同。这里的实验未改变数学定义，若为 False，即使通过 CPU 容差也暂停推荐并查实际输出 |
| off_drift_us / dg_off_drift_us | 第四段中位数减第一段中位数，分别对应 DeepEP 和 DeepGEMM。漂移与收益同量级时，交换顺序复测 |
| gap_us / gap_pct | 候选 P50 减 DeepGEMM P50，再按 DeepGEMM P50 算百分比。正值代表还慢，负值代表本轮更快 |
| saved_vs_full_us | full P50 减候选 P50，正值代表较同事版节省的时间 |
| closed_pct | 已追回的时间占原差距的比例，即 100 × (full − 候选) / (full − DeepGEMM)。若 full 已经持平或更快则留空。原差距接近波动时不要用这一比例下结论 |
| p95_gap_us | 比较较慢轮次。不能只看中位数而忽略尾部退化 |

例子仅为说明公式。若 full 为 140、候选为 110、实测目标为 100，候选节省 30，还差 10，追回了 75%。正式判断至少做三轮独立对照并交换启动顺序。先比较每轮同输入的差值，再比较这些差值的中位数。保留完整原始目录，按[历次记录模板](TEMPLATE.md)新增实测记录。

## 6. 离线和真机验收边界

```bash
# 仓库根目录，C++17 编译器即可执行调度一致性检查
set -e
OUT=$(mktemp -d)
for OPT in FULL TAIL_FIRST=256 TAIL_FIRST=192 WAVE_GROUPS=2 WAVE_GROUPS=3 BATCH_MIN=2 BATCH_MIN=3; do
  c++ -std=c++17 "-DEP64_$OPT" experiments/megamoe/tests/ep64_wave_policy.cpp -o "$OUT/policy"
  "$OUT/policy"
done
export PYTHONPATH="$PWD/experiments/megamoe/python:$PWD/experiments/megamoe/scripts:$PWD"
python -m pytest -q experiments/megamoe/tests/test_ep64*.py
```

主机测试枚举 0～2049 行、不同 Wave 预算和起始偏移，另用包含空专家的多专家分布检查跨 Wave 边界、完成槽和第二层回放。它不执行真实搬运、矩阵指令或通信。真实 NPU 上还要核对计数、精度、死等、计时开关一致性以及随机路由与重复运行。若出现超时，先用相同条件的 full 和 tail_control 区分环境问题与尾块划分问题。
