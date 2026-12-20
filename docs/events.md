# 五类事件如何对应

两边对齐的是控制流程中能观测到的时刻。硬件异步写回、远端内存可用和发送队列确认各有自己的顺序。对齐工具将每张卡、每套实现最早的 KERNEL_TIMING 记为零，各自保留原始周期值（1000 周期每微秒）。不做跨卡时钟相减，也不要求专家编号、矩阵分块编号或通信批次逐项一一对应。

|关注点|DeepEP tag32|DeepGEMM-POD v11|读图含义|
|---|---|---|---|
|元数据就绪|AIC_METADATA_WAIT 结束|AIC_METADATA_WAIT 结束|矩阵核已经观察到专家分块信息。两边准备动作不同，先比较结束时刻，再看 AIV_METADATA 的生产过程。|
|通信发送|AIV_UDMA_SEND 开始|AIV_COMBINE_URMA_SEND 开始|进入发送软件路径。tag32 按非空远端范围标记，含路由地址和描述符准备。POD 可含单独完成标记。不要把两边事件数当成相同数据包数。|
|通信完成|AIV_UDMA_QUIET 结束|AIV_COMBINE_CQE_WAIT 结束|发送端观察到队列完成。POD 查询完成队列中的记录，DeepEP 等指定目标队列排空。它们都是观察上界。单次等待短可能因为较晚才检查。|
|计算结果就绪|AIV_GMM2_RESULT_WAIT 结束|AIV_COMBINE_WAIT 结束|消费方通过已有依赖确认第二层路由专家结果可读。POD 同时归还事件槽。第一层就绪在 DeepEP 另记 AIV_GMM1_RESULT_WAIT。|
|最终汇总|AIV_REDUCE_ISSUE 开始|AIV_REDUCE_ISSUE 开始|第一批可用返回值进入加权汇总。DeepEP 的融合路径按 token 记，包含取数、计算与输出提交。与 POD 每段工作量不同。|

## 硬件流水与内部时间线

先读 SUMMARY.md 的硬件表。若 tag32 的矩阵乘利用率偏低，结合 aligned.json 和 rank_R_local.json 查第一层输入就绪、第二层结果等待。若向量核标量执行占比高，查逐目标卡发送、路由地址构造和轮询。若搬运占比高，核对输入读取与回传写入是否重叠。一次调用的硬件比例不能直接归属于某个内部事件，也不能相加推算空闲时间。

hardware.json 在 Kernel 参数中保留各次 Level1 样本，独立于算子内部流水图。原生 Profiler 时间线和 Kernel 详情在对应 hardware_R 目录。AIC 与 AIV 属于一个融合算子的两类硬件资源，不能用两个假设的连续时间段代替硬件测量。硬件占比数据缺失时优先检查导出的原始 CSV 和工具链支持。

## 额外观察点

- **接收卡能否开始工作**　DeepEP 的 AIV_UDMA_MARKER 对应按序发送的完成通知，AIV_REMOTE_READY_WAIT 结束表示接收核心等到了所需通知。后面还有卡内同步。AIV_FINAL_CROSS_RANK_WAIT 含更大的同步区间。POD 的 AIV_FINAL_REDUCE_POLL 可能包含有用工作。不要把整个轮询区间记为浪费。
- **计算与回传的关系**　用最后一次 AIC_GMM2_ISSUE 结束和 AIV_GMM2_RESULT_WAIT 结束区分下发和可读。tag32 中原来依赖活动外层事件的等待改成独立区间。无需新增同步指令。
- **汇总收尾**　AIV_SHARED_RESULT_WAIT 单列等待共享专家的时间，AIV_REDUCE_DRAIN 包含在原有两个输出写回事件上等待的时间。未进入融合路径则详细事件可能缺失，保留 AIV_UNPERMUTE 总区间。最后一次 quiet 默认可以在汇总完成后发生。
- **跨卡和跨核**　aligned.json 合并同一事件跨核重叠的区间，仅用于查看活动分布。rank_R_local.json 保留单核事件。96 条执行线由 32 组矩阵核、向量核 0 和向量核 1 构成。单核累计时长和跨核区间都不可直接相加估算全算子耗时。缓冲溢出、版本错误和时钟异常会使解析失败。

## 看到差距后改哪里

|反复出现的现象|下一项实验|参考实现|
|---|---|---|
|元数据确认晚，第一层矩阵乘也晚|核对统计表发布、首块分发和第一批输入被消费的次序。只试提前发布已就绪的数据块。|[POD 元数据生产](../DeepGEMM-POD/deep_gemm/include/deep_gemm/mega_moe.hpp#L2587-L2637)|
|第二层结果可读晚，发送准备很短|先对照第一层结果等待、激活和第二层启动，再决定是否调整矩阵分块与权重准备。|[POD 第二层依赖](../DeepGEMM-POD/deep_gemm/include/deep_gemm/mega_moe.hpp#L2020-L2048)|
|结果已可读，第一批回传迟或发送队列长|跟踪相同目标卡的发送行数、最后一次提交与完成标记。可尝试按队列完成进度分批提交和回收。|[POD 提交及完成确认](../DeepGEMM-POD/deep_gemm/include/deep_gemm/mega_moe.hpp#L1659-L1702)|
|接收通知晚，汇总迟|查对端生产慢还是等待粒度过大。只对已具备完整路由与共享结果的行试提前汇总。|[POD 汇总进度](../DeepGEMM-POD/deep_gemm/include/deep_gemm/mega_moe.hpp#L807-L901)|
|汇总启动接近但结束晚|检查共享专家等待、权重读取、加权计算和输出排空。|[DeepEP 融合汇总](../DeepEP/experiments/megamoe/csrc/kernels/mega_moe/quantized/stage/mega_moe_unpermute.hpp)|

在两边用同一输入重复采样。时延更长的阶段如果已与其他工作重叠，不一定影响整轮完成时间。每次只移植有证据支持的一项机制，保留 DeepEP 对外 API、返回地址编码和原有数值顺序。复用代码前核对对应许可、依赖和完成语义，保留来源。POD 的通信队列与 DeepEP 的 SHMEM 队列并非相同接口。

## 代码入口

- [DeepEP 事件声明](../DeepEP/experiments/megamoe/csrc/kernels/mega_moe/common/ascend_timer_v2.hpp)与[按目标卡打点](../DeepEP/experiments/megamoe/csrc/kernels/mega_moe/quantized/mega_moe_wave_a8w4.hpp)。
- [POD 原生导出](../DeepGEMM-POD/deep_gemm/mega/timer.py)与[计时说明](../DeepGEMM-POD/README.md#L318-L320)。打开计时可能影响提交节奏。每次复测均需对比 timer-off。
- [配对与覆盖](../tools/paired.py)、[采集](../tools/capture.py)、[解析](../tools/review.py)。tag32 版本标记写在每核动态计数区的对齐空位，协议 1。每核每类上限 4096，超限拒绝解析。仅选择保存的卡有原始设备流水。
