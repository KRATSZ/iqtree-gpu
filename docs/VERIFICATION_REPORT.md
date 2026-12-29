# IQ-TREE GPU v0.2.0 独立验证

> **v0.3.0 状态说明（发布前补充）**：本文件是 `v0.2.0`（commit `57a642b`）的历史独立审查报告，所引用的源码行号均对应 `v0.2.0` 只读快照。报告中的 B1–B11、R2、R4 已在后续提交 `ed5126f` 与 `86acfb9` 中修复并回归（包括默认搜索迭代数、可逆内核资格、空包内存泄漏、AUTO 线程探测、NNI 回退筛选状态、后端校验与主机缓冲容量等），`v0.3.0` 发布说明与 [README](../README.md) 的验证表记录了修复后的测试结果；当前代码不再是本报告描述的未修复状态。

**建议先修 B1 和 B2 再放行。** 默认完整搜索过早退出，强制切换内核时逐位点结果有被错误覆盖的风险。单卡短搜索和已归档的双卡拟合都没有覆盖这两个条件。

审查基线为 `57a642b7a7d01df5dd7295bafc13ff5d75ea9761`。从 `upstream-sync/v0.3/final-source` 先复制、再只读分析 `/tmp/verification-snapshot-v02`。与该版本 `patches/resident-source.sha256` 所列 24 个文件逐一核对通过。下文行号仅指该快照，`CU` 代表 `tree/gpu/cuda_likelihood.cu`，省略目录的树相关文件均在 `tree/`。未运行 IQ-TREE、未连接集群、未评审其他分支的新修复。

【确定】指从控制流、分配算式或原日志可以直接判定。对输出、崩溃、显存耗尽的实际影响若未复现，单独标明。下列复验均为建议，脚本实际覆盖范围见文末。

## 一、确定的缺陷

### B1　高 · 默认完整搜索被拒

- **触发与原因**　干净环境使用 `README.md:84–96` 的完整搜索命令，省略 `-n`。`utils/tools.cpp:7229–7233` 初始化 `min_iterations=-1`，显式 `-n` 才会改写它（2848–2856）。`main/phyloanalysis.cpp:3546–3554` 在 `runTreeReconstruction` 入口就以 `<=0` 报错。第 3600 行才调用 `IQTree::initSettings`，在 `iqtree.cpp:243–256` 展开默认正值。
- **后果与修复**　默认命令在第一条搜索阶段日志之前退出。保留提前拒绝显式 `-n 0`，允许默认哨兵值，待默认值展开后再验证正数。用同一份输入分别省略 `-n`、给 `-n 0` 和 `-n 1 --ninit 1`，预期仅第二项在入口被拒。短搜索通过不能替代默认参数测试。

### B2　高 · CPU 写出的位点值会被无效的设备数据覆盖

- **触发与原因**　固定拟合满足 resident 绑定条件时再加 `--kernel-nonrev -wsl`。`utils/tools.cpp:3116–3118`、`model/modelsubst.h:73–74` 允许对可逆模型强制使用非可逆内核。`phylotree.cpp:1010–1026,1058–1063` 只检查模型形状等条件，遗漏 `useRevKernel()`。以 FMA 为例，`phylokernelfma.cpp:92–104,131` 选择 CPU 路径，`phylokernelnonrev.h:1296,1452` 写 `_pattern_lh`，没有写设备 `log_sites`。
- **后果**　`phylotreesse.cpp:235–247` 只要 active 且无状态错误，就用 `CU:3711–3722` 覆盖 CPU 结果。`CU:2829–2831` 分配的 `log_sites` 首次可能未初始化，切换内核后也可能是旧值。`phylotree.cpp:1514–1518` 将其复制给调用者，`main/phyloanalysis.cpp:3973–3978` 继续算方差并输出，位点展开见 `main/treetesting.cpp:25–55`。总分可以正常，`PLAN/SHARD` 齐全也可能没有 fallback。【不知道】具体哪些位点会出错，未做设备复现。
- **修复与复验**　在规划和绑定前限定可逆内核。切换内核时失效设备状态，只有本次 GPU 根计算确实写入才回读。对照纯 CPU 与请求 resident 的同一强制非可逆固定树，检查逐位点及方差，要求后者明确拒绝或显式回退。也检查 `phylotreesse.cpp:1539–1545,1627–1630` 的临时切换。独立 NNI 的 `iqtree.cpp:3284–3287` 已有可逆检查，但不能保护首次拟合。

### B3　高 · 节省内存模式遇空包会漏主机内存

- **触发与原因**　`--save-mem-buffer`（`utils/tools.cpp:4123–4124`）、非站点专属模型、非空内部节点遍历。`phylokernelnew.h:1366–1376` 先分配 `echildren` 和可选的 `partial_lh_leaves`，1397–1400 遇空包或先前 worker 已置错就返回，绕过 1448–1452、1460–1465 的释放。调用端 3150–3157、3371–3378 先遍历再跳过空包，`phylotreesse.cpp:213–215` 直接转发。
- **复验与修复**　32 个不同模式、SIMD 宽 4、`-T 4`，`phylotreesse.cpp:46–52` 和 `likelihood_packet_bounds.h:8–22` 产生边界 `[0,8,16,20,24,28,32,32,32]`。最后两包为空，仍满足 `iqtree.cpp:5050–5055` 的硬下限。C60 三度内部节点仅 `echildren` 每个空包就漏 `4800 × 20 × 2 × 8 = 1,536,000` 字节。将空包和错误检查前移到分配之前，或改为自动释放，使用 LeakSanitizer 重复冷遍历并对照关闭该选项的运行。

### B4　高 · 固定预留不能覆盖随模式数增长的工作区

- **触发与原因**　`CU:3160–3255` 按设备计算固定布局，却只给模型表、分配粒度和所有线程的临时区预留 `(512 + 8 × 分片总数) MiB`。`CU:3588–3590` 的根计算缓冲按包长乘类别数增长，`CU:146–155,1826–1831` 扩容时新旧缓冲还可能同时存在。
- **可核算的反例**　49 个叶、290,000 个不同模式、宽 4、`-T 1`、单分片固定拟合、无 trial。`phylotree.cpp:952–958,1033–1040` 和 `utils/tools.h:2984–2995` 给出 stride 290,020、最少 6 槽。假设主机允许至少 6 槽，卡上空闲不少于 `IQTREE_RESIDENT_DEVICE_BUDGET_MIB=75724` 所限的 79,402,369,024 B。
  - 固定项加 6 个普通槽为 `290020 × (38622 + 6 × 38880) = 78,857,018,040 B`。加 520 MiB 后为 79,402,277,560 B，规划通过。
  - 仅 `packet.first` 就要 `290000 × 240 × 8 = 556,800,000 B`。扣除 weights 和 invariant 少用的尾部 320 B，合计仍超上限 **11,448,696 B**，尚未计入其余工作区。
- **后果与修复**　【确定】规划能放行超过配置预算的布局。【不知道】具体机器是否耗尽显存，取决于实际空闲量。按设备累计可达的最大包长、线程缓存和扩容峰值，再留额外余量。对上述边界用分配计数器核算，要求在 bind 前缩槽或拒绝，不能等到根计算才发现。

### B5　中 · 自动选线程把临时失败带入正式计算

- **触发与原因**　OpenMP 下用 `-T AUTO`、显式 2 或 4 分片、开启节省内存槽，并进入 `testNumThreads`。`main/phyloanalysis.cpp:3696–3698`、`iqtree.cpp:5058–5063,5094–5098` 首先试 1 线程，只有 1 包。`likelihood_packet_bounds.h:36–43` 无切点，`CU:3192–3193` 规划失败，`phylotree.cpp:1048–1050,1624–1640` 把 `resident_cpu_only` 置真。
- **后果与修复**　`iqtree.cpp:5140,5161–5164` 删除缓存后即使选中可分片线程数，`phylotree.cpp:1113–1124` 也未清除标志，第 1012 行跳过重绑。本次有 fallback 日志，后续不会再绑定常驻布局。隔离探测期状态或跳过切点不足的试验，保留真正的驱动故障锁定。对比 AUTO 与显式同线程数，检查最终布局和 prune 计数。

### B6　中 · 搜索与单轮 NNI 的互斥检查失效

`resident_options.h:73–80` 先检查空的 `result.round`，后读取 `IQTREE_NNI_ROUND`。只设 `IQTREE_RESIDENT_SEARCH=1 IQTREE_NNI_ROUND=gpu-local` 并用 `-safe -n 1 --mem 76G` 时可通过早期检查。`main/phyloanalysis.cpp:3886–3887` 仍会调用独立轮次，`iqtree.cpp:3284–3287` 又要求 `-n 0`，可能完成昂贵搜索才报错。先读完所有选项再验证互斥。分别用 `gpu-local`、`cpu-native` 复验，要求在首次拟合前退出。单独 TRACE、SEARCH 与 B1 或 FIXED_FIT 的互斥已覆盖。

### B7　中 · 搜索结束时记录了错误，却仍作为正常结束返回

`iqtree.cpp:3582–3594` 忽略 `recordResidentLikelihood(iqgpu_resident_nni_batch(0), …)` 的返回值。若 CUDA 已禁用、布局丢失或 trial 未退出（`CU:2977–2989,3389–3404`），会记 fallback，却仍保存 epoch、销毁回合并输出正常 `NNI_END`。`phylotree.h:1538–1549` 的 active 判断不读 `resident_status`，下次计算才可能在 `phylotreesse.cpp:241–247` 恢复。这里可以确定漏处理，不能断言当前分数必错。

比照独立轮次 `iqtree.cpp:3313–3316`，在打印 END 和保存设备 epoch 前恢复并重算或明确中止。仅在最后一次 `batch(0)` 注入失败，检查返回时的 active、status、epoch、分数和 END。现有 `IQTREE_NNI_ROUND_FAULT` 注入在候选结束（`phylotree.cpp:5111–5118`），覆盖不到此处。

### B8　中 · 晚期回退重试改变了候选筛选条件

`iqtree.cpp:3390–3429` 依赖上轮 `appliedNNIs` 和当前 `tabuSplits` 选边。3445–3455 已清空禁忌集合并替换上轮移动，3476–3481 还可能缩为单个候选。若在优化分支或发布批次时失去 GPU，3486–3507 恢复拓扑与枝长、清空移动，再回到同一步。前一轮已接受移动且已启用 speedNNI 时，重试失去局部范围。首步带禁忌集合时也会丢失过滤条件。候选评估阶段的早期回退则走 3431–3443、3878–3893。

【确定】重试所用筛选状态不完整。【推测】树或分数可能变化。将上轮移动、禁忌集合和边界注入状态保留到发布成功，或复用已选边集。第二步发布前注入失败，逐项对照 CPU 从同一已提交树开始时访问的边 ID。若刻意改为全扫描，需要记录策略变化。回退会关闭 resident，未看到由此永久重试的路径。

### B9　中 · 后端选择和日志可能误导

- **无 CUDA 构建**　`phylotree.cpp:4770–4773` 只拒绝 GPU 单轮，忽略显式固定拟合和搜索。`main/phyloanalysis.cpp:3554–3563` 与 `iqtree.cpp:3123–3126` 仍能输出 PHASE、ITER，`iqtree.cpp:3328–3340` 不会输出 resident NNI 起点。用 CPU 构建、SEARCH、TRACE、`-n 1` 复验，可能在无 PLAN、无 fallback 的情况下完成 CPU 任务。应在入口明确拒绝或声明全程 CPU。
- **后端拼写**　单轮在 `resident_options.h:87–94` 验证枚举，固定拟合和搜索却使用 `gpu/gpu_bridge.cpp:1158–1165` 的“只排除小写 cpu”逻辑，与 76–86 的普通路径不同。`IQTREE_LIKELIHOOD_BACKEND=cpU` 仍允许 resident 规划。统一白名单并在无效时退出。
- **故障原因**　`phylotree.cpp:1599–1609` 对手工状态码也打印 `iqgpu_error()`，而 `CU:30,1614,3353–3367` 中成功返回后的注入码 1 没有更新线程本地错误串。`phylotree.cpp:4625–4626` 的输入变更也如此。可能打印空原因或前次 CUDA 错误。区分主机原因和设备异常，用注入日志核对实际操作、状态码和原因。

### B10　中 · 底层 API 缺少边界检查，正常命令行可达性未知

范围是 `gpu/likelihood_api.h:89–125` 的直接调用。【确定】以下输入缺少校验。【不知道】是否存在把这些输入送入接口的有效命令行数据。

- `CU:3273–3277` 只拒绝负 tip 状态。若某值等于 `state_count`，`CU:3471–3472,3588–3589` 仅上传 `state_count` 行，`CU:1381–1382,2137–2139,3035–3037` 按状态直接索引，越过有效表。绑定时记录最大状态，使用前核对 tip 表、系数和逆矩阵长度。用合法表最后一行及下一行做边界用例。
- `CU:3423–3436` 允许 prepare 只上传真实长度，`CU:2961–2973` 允许后续包读到 stride。真实长度 5、宽 4、首次上传 5 后提交 8 的根计算，`CU:3601–3604,3074–3078` 会读到没有上传的 invariant。`CU:3128–3130` 对归约长度的截断发生得更晚。记录已准备的有效区间并在 launch 前验证。常规调用 `phylokernelnew.h:2966–2968,3068–3071` 使用补齐后的长度。
- `CU:3165–3177` 的 planner 未像 bind（3270）那样限定 trial 槽为 0、2、6。直接传 `INT_MAX` 时 `trial_slots + 1` 发生有符号溢出。`phylotree.cpp:1013–1017` 的当前调用仅传合法值。共享参数校验并对加法、乘法均做溢出保护，使用 UBSan 验证拒绝负值及极端值。

### B11　低 · 分片容器扩容失败时泄漏刚构造的对象

`CU:2907–2914,3307–3317` 的 `vector<unique_ptr<ResidentFit>>` 通过 `emplace_back(new ResidentFit(...))` 接收裸指针。若对象已构造而 vector 扩容抛出 `bad_alloc`，新对象尚未被接管，已有分片能释放，刚创建的分片及其显存会漏掉。先预留 `cuts.size()`，并在插入前建立 `unique_ptr`。注入容器分配失败，核对析构次数与设备占用。正常析构的设备选择另见下节。

## 二、需复验的疑点

### R1　高 · 并发释放可能使已返回的引用失效

【推测】若不同宿主线程并发调用计算和 free、bind 或 prepare，`CU:2914–2938` 的锁仅保护按线程 ID 和设备查找或创建包。函数返回引用时锁已释放。`CU:3321–3328` 可在同一锁内清空整个映射和全局布局，`CU:2961–2973,3268,3317,3429–3448` 对布局和镜像也缺少全生命周期保护。结果可能是悬空引用、读写竞争或两个 owner 相互覆盖。

【确定】常规 `-T > 1` 确有并发包计算，但 `phylokernelnew.h:2569–2571,3135–3137,3359–3361` 的并行循环处理分离区间，结束有隐式汇合。worker 通过 `phylotree.cpp:1599–1609` 记录状态，恢复在 `phylotreesse.cpp:235–247,289–299,317–326` 调用方进行。**未找到单树标准命令在 worker 未退出时 free 的证据。** 建议在接口声明单 owner 约束，或以共享所有权和独占换绑保护整个使用期。用可控屏障暂停取包后的线程，再请求释放，检查释放是否等待最后一个使用者，可先在模拟 CUDA 层用 ASan/TSan 验证。

### R2　高 · 局部 NNI 预热期间回退仍可能保留固定槽

【推测】`phylotree.cpp:4799–4800` 缓存了 resident 和 local，4851–4854 在 `priming=true` 时计算，5031–5032 才进入 trial。此时失败会在 `phylotreesse.cpp:237–247` 直接恢复并重跑。`phylotree.cpp:6965–6972` 仍可固定槽，`memslot.cpp:137–150,177–188` 会避开固定槽。若 CPU 再次耗尽槽，`phylotree.cpp:6893–6898,6926` 的 resident 异常分支已不可用，可能触发断言。若槽检查通过，旧的 resident 标志还可能对已释放的布局调用 begin。外层 `iqtree.cpp:3878–3893` 只有等候选函数返回才能重扫。

建议预热期故障直接退出候选，先解除固定、清除 local 和 priming，再由外层重扫。使用最小槽、需要预热的深树，在预热 prune 故障点单次置错，检查 CPU 重扫次数、固定槽、断言及原树枝长。现有候选结束注入不足以排除此风险。

### R3　中 · 异步工作已排队后抛错，缺少明确的异常收尾

【推测】`CU:159–171,193,1826–1843` 使用异步拷贝及非阻塞流。`CU:3469–3485` 一侧已上传而另一侧分配失败，或 `CU:3669–3696` 首卡已启动而另一卡失败，都可能跳过正常等待。`CU:113–121,2977–2989` 记录异常并清 CUDA 错误，没有逐流等待。某些拷贝、释放或运行时错误可能已隐式同步，未证实输入复用时仍有未完成访问。

在第二次分配和第二卡启动处分别注入错误，追踪源缓冲释放、事件完成和 CPU 恢复的先后。给已提交的队列加异常清理，或保持输入所有权到完成事件。正常的 `download_sites` 阻塞复制本身不构成这里的故障证据。

### R4　中 · 更换更大的 alignment 时旧主机容量可能仍在使用

`phylotree.cpp:420–425` 的 `setAlignment` 更新普通 CUDA 配置和 alignment 指针，未在该入口重建 resident。`4613–4639` 在计算前比对模式、序列、权重和模型，输入变化会触发恢复或缓存失效。但 `952–1006,1012,1271–1347` 重复初始化时只给空指针分配，`tip_partial_lh` 等偏移又按新尺寸计算。【推测】若调用者增大模式数后没有先 delete，主机旧区间可能已不足，事后 CPU 回退也无法扩容。未证实标准命令存在这种调用顺序。

`1113–1159` 显式 delete 会释放绑定、清空输入快照和搜索 epoch，但不清除 `resident_cpu_only` 或未消费的 `resident_status`。建议为布局记录容量和代次，尺寸变化时重建，区分永久驱动故障和可重试的布局失败。用同一树对象依次测试同尺寸改权重、扩大模式数、先 delete 再重绑和无变化重复初始化，检查 ASan 与第二次 PLAN。

## 三、设计限制及正常路径核查

### 设备、显存与算术

- **切点与设备**　`likelihood_packet_bounds.h:8–54` 仅用严格递增、落在真实模式区间内的 SIMD 包边界，尾部补齐归最后一片。`CU:3190–3223,3284–3316` 规划与绑定均从可见编号 0 开始，按累计 stride 最小者分配，同值取较低编号，使用前 `min(分片数, 可见卡数)` 张卡。单分片选逻辑卡 0。每卡按自己的实际 stride 和 `min(空闲, 配置上限)` 算槽，再取最小值。支持分片多于卡，不保证等量分配，也不按空闲量重新选卡。弱卡可使全局回退。用可见设备掩码选卡，在异构卡上对调顺序验证各卡合计 stride。
- **显存明细**　设类别数 C、状态数 S、叶数 L、trial 槽数 t、SIMD 宽 w。`q = 8CS`，`b = q + 2C`，均以字节计。下表列出 `CU:3160–3255` 与实际分配的对应关系。

| 项目 | 计入方式与源码 |
| --- | --- |
| 普通槽 | `CU:2820–2831` 每个 stride 单位每槽 partials 为 q、scales 为 2C，C60 合计 38,880 B。 |
| 固定项 | 同处及 `3432–3436` 包括 theta 的 q、tip_states 的 4L、log_sites / weights / invariant 各 8、theta_scales 的 2。合计 q + 4L + 26，97 叶为 38,814 B。后两个向量按实际上传长度，规划按 stride 留足。 |
| NNI 临时区 | `CU:2776–2793,2849–2854` 有 trial 时实际为每个 stride 单位 `t × b + q + 10`，与 `(t+1) × b` 取大。C60 多留 470 B，四类别 DNA 的实际值比等价槽高 2 B，已取较高值。无 trial 为 0。 |
| 模型表及镜像 | `CU:2756–2773,3432–3436` 每片另有 inverse 和 tip_values。`phylokernelnew.h:2521–2524`、`alignment/alignment.cpp:1051` 下，宽 4 的 C60 分别为 `60 × 20 × 20 × 8` 和 `24 × 60 × 20 × 8`。四个输入各有主机镜像，镜像不占显存。 |
| 线程及归约 | `CU:2916–2922,2941–2944,3125–3132,3470–3476,3548–3550,3588–3590,3638–3645,3675–3678` 每个曾用的线程与设备组合各有一包。C60 两个 inputs 和 coefficients 各可达 24q。first 需容纳根计算的 `8 × 包长 × C` 或 buffered 的整段结果，second 为每模式 8 B，totals 最多 16 B，numeric_error 为 4 B。单卡共享 carry 为 8w，多卡每片 ordered_carry 为 8w。容量增大后不会按小包缩回。 |
| 预留与溢出 | `CU:121–129,146–155,3225–3245` 对主要维度乘积及最小需求相加做检查。模型表、线程包、carry 和分配开销依赖统一预留，缺口见 B4。直接传非法参数的风险见 B10。 |

- **算术顺序**　`CU:3091–3118,3634–3704` 单卡多片让各 lane 延续前片累加值，多卡各片从零开始，主机按片序合并同一 lane 后再树形求和。两者浮点括号不同。未设 SHARDS 返回 0，显式 1 也只绑一片，但后者设置 ordered（`CU:3142–3158,3307`）。`phylokernelnew.h:2511–2515,2560–2571,2586–2599,2824–2832` 在多线程下分别可能走动态 OpenMP 归约和按包顺序累加。改变 `-T` 还会改变切点。结果不保证所有内部 FP64 值逐位相同。建议在发现外部差异后固定 `-T 4`，先对照未设与显式 1，再比较单卡和双卡 4 片，分离线程和设备影响。

### 流、错误与搜索状态

- **正常同步**　`CU:2766–2772,3438–3441` 准备完成后等待。`2941–2958,3495,3521–3528,3127–3135,3606–3607` 在 prune、theta、导数或根计算返回前同步对应队列。`3634–3662` 单卡分片在同一流顺序使用 first、coefficients 和清零后的共享 carry。`3669–3704` 多卡同一线程在每卡上复用各自的流，每片的结果保留在独立 ordered_carry，逐片同步下载后才合并。`3711–3722` 在调用端并行循环汇合后逐卡复制真实模式。未发现正常路径中后一片覆盖前片结果的证据。
- **析构与数值**　`CU:38–50,2858–2861,2922–2925,3321–3328` 在析构成员之前选回所属设备，作用域退出恢复调用者设备。runtime 卸载时跳过清理，析构中切设备的返回值未检查，未证实正常跨卡错删。`2156–2160,2192–2209,3012–3016,3063–3065` 非有限值与 scale 超限分别使用错误标记 2 和 1，超限可覆盖普通错误。`2951–2958`、`phylotree.cpp:1602–1608,1624–1628` 将 scale 超限转成致命错误。根或缓冲总分另做非有限检查（`CU:3133–3135,3705–3707`）。
- **正常跨轮状态**　`iqtree.cpp:3334,3484–3512,3587` 只在批次发布成功后推进回合 epoch。`CU:3389–3404` 要求非零值恰好递增 1，0 仅清除 validated，已提交值保留。无接受批次时下轮沿用原值。trial 序号属于回合，`CU:3361–3367` 清除 trial。绑定或删除在 `phylotree.cpp:1081,1120` 归零。中途回退后 CPU 接受的批次也可推进回合计数并在结束时复制，但后续 GPU 包装已停用，未证实下一次 GPU 会沿用错误 epoch。建议额外覆盖“接受、空轮、再接受”，逐片核对 `1 → 1 → 2`。
- **日志和内存选项**　`phylotree.h:2497–2498`、`iqtree.cpp:3328–3340,3582–3592` 的 call 只统计开着 TRACE 且以 resident 进入的回合。回合中途退回 CPU 仍可有 END，后续 CPU 调用不再计数。`phylotree.cpp:4873,5124` 等 ROUND 日志不依赖 SEARCH_TRACE。`utils/tools.cpp:4099–4104,7459` 和 `main/phyloanalysis.cpp:3641–3655` 表明未给 `--mem` 时通常使用普通布局，内存紧张可能自动切换。`phylotree.cpp:1027–1031` 对显式 SHARDS（包括 1）或 NNI、搜索要求节省内存槽，缺失时记录 fallback。未显式分片的固定拟合可能保留全布局。建议发布端明确标注实际后端和回退阶段，回归时显式传 `--mem`。

## 四、旧日志能证明什么

以下是 `upstream-sync/review-logs/` 的**历史摘录**，仅作基线。8,192 Simion 位点，CUDA 12.4，sm_80。分片数与线程数记为 SHARDS/T。

| 文件与行 | 条件 | 可核对的结果 |
| --- | --- | --- |
| `slurm-review-2145307.out:7–85` | fit 1/1、2/2、4/2、4/4 | 各组退出 0，Optimal 和 BEST 均为 `-397717.287`，两种文件各自 SHA-256 相同。 |
| 同文件 87–149 | NNI 1/1、2/2、4/2 | 各组退出 0，Optimal 为 `-397717.287`，BEST 为 `-397512.853`，最终树哈希相同。未记录 NNI 的位点文件哈希。 |
| `slurm-search-2145345.out:6–21` | 单卡 `-n 1 --ninit 1` | 一对 call=1 的 BEGIN/END，接受 15 个移动，ITER=1，最终 `-397498.1188628139`。 |

`slurm-review-2145307.out:92,113` 的 NNI 内部 logl 分别为 `-397512.85252148577` 和 `-397512.85252148588`。打印的 BEST 一致，内部数值相差约 `1.16 × 10⁻¹⁰`。日志不足以把差异唯一归因于某个归约步骤。原始文件的历史摘要如下。

```text
fit treefile  4e5695a7efb40c053e76e191cbd2a10bed690b5efcd2d85dbe769127c894c1ab
fit sitelh    ca69b43491c208715f8907355d6e3fd43029e8ef22338ac3855d8427e813401d
NNI treefile  0e09919ce05b8a5c311baf5d45510552e013e439a5bb255e94e7b2e591a929ef
```

## 五、可执行回归和本地验证

在已分配设备的节点运行 `tests/resident_regression.sh`。以下命令只打印计划，实际运行时去掉 `--dry-run`。`--mem` 是主机内存选项，示例值沿用基线。脚本不申请设备，不更改集群设置。

```bash
tests/resident_regression.sh --dry-run \
  --bin ./build/iqtree3 --alignment data.fa --guide-tree guide.tree \
  --gpus 2 --also-t2 --nni-tree start.tree --alpha 0.5902 \
  --search-smoke --mem 76G --out-dir results
```

- **组合**　单卡默认 1/1、4/4。两卡及以上默认 1/1、2/2、4/4，`--also-t2` 加 4/2。保留原可见设备顺序，参考和搜索只看第一张卡，多卡用前两张。`--shards-list 2,4` 同样会先生成单卡参考。给 `--nni-tree` 或 `--alpha` 任一项就运行 NNI，缺少的值取自首次拟合的 treefile 或 `run.iqtree` 中的 `Gamma shape alpha`（`model/rategamma.cpp:249`）。为复现既有给定精度的 alpha，建议显式传值。
- **判定**　fit 和 NNI 分别对照本阶段单卡单片。严格比较两项打印分数和 `run.treefile`、`run.sitelh` 的 SHA-256。每次检查退出码、每次 PLAN 后分片数与槽数、连续区间、实际设备数、无回退和成功的 CUDA prune 计数。`gpu/gpu_bridge.cpp:807–845` 与 `phylokernelnew.h:1444–1446` 说明 prune 计数是辅助证据，其他阶段计数可为 0。单靠该统计不能证明全程都在 GPU，更不能排除各配置共有的错误。
- **搜索**　额外检查连续且配对的 `IQTREE_SEARCH_NNI_BEGIN/END` 和 `IQTREE_SEARCH_ITER iteration=1`，要求最终分数与输出文件存在。搜索不与固定树做等价比较。短搜索不覆盖默认迭代数、跨多次调用的 epoch 和人工故障注入。单卡 4 片、NNI 4/4、NNI 的位点哈希和上述负例仍需实测。
- **结果**　每轮在新的 `resident.XXXXXXXX` 目录下保留独立的 stdout、stderr、退出码、输出文件和有效结果的 `result.txt`。后者依次为 Optimal、BEST、树 SHA-256、位点 SHA-256。正常运行退出 0 表示全过，1 表示失败，2 表示输入错误。
- **本地已验证**　`bash -n`、系统 Bash 语法、`--help`、单卡 5 组和双卡 9 组 dry-run、环境变量输入、设备掩码与错误参数。单独将日志解析规则用于归档的四组 fit 去重片段，均读出基线分数。错误设备数量、缺少 ROUND_BEGIN 的 NNI 摘录及缺少统计的搜索摘录被拒绝。没有拿摘录冒充完整运行，未执行新 GPU 回归。

## 六、快照复核

本机临时快照路径为 `/tmp/verification-snapshot-v02`，不随本提交分发。跨机器复核以发布补丁及其 SHA-256 清单为准。以下为本次定位所用源码文件的 MD5。

```text
64831a4b0678dea2febf75710ecacf71  tree/gpu/cuda_likelihood.cu
180d0d563499c6b0d02ab4de7045392a  tree/gpu/gpu_bridge.cpp
6740ac62462967d28fd5f2a2d6592077  tree/gpu/likelihood_api.h
f3bbd2064f89ad2ccc2c7ee64d2eacae  tree/phylotree.cpp
d00378f92738105132c5e6b1fd435d5c  tree/phylotree.h
02187ae0ebf83a8f9761ccc3a0e16de3  tree/iqtree.cpp
42fa8259f26001a5ad2a7401965bbb75  tree/resident_options.h
c0ce2cc5e7b3f7372a63a563cf15bbae  tree/phylokernelnew.h
c566340b4da243f587fce22a028767a3  tree/phylotreesse.cpp
daebaf3a7fcbd1a5504490b60c8d66fc  tree/likelihood_packet_bounds.h
d941460ea6a5e89c227aa3cace1a6c36  tree/memslot.cpp
117f65c0d04ec63764034021949f84de  tree/phylokernelfma.cpp
cd6a6371f2196503fe7d486c8385a01f  tree/phylokernelnonrev.h
158b2632f1f8f2f751d3fa20c9c7e6a9  main/phyloanalysis.cpp
430bf9d4966fc5199ae43b957c37c68d  main/treetesting.cpp
c6c0a9a4054151f084974dc5f43ac66c  utils/tools.cpp
b4ccaaaaa4d7a8ba6af57aa88687878d  utils/tools.h
6fcea0a2484a98aff9d5abcb76b79fc8  model/modelsubst.h
d2c04a3518083be3494c5ea38e16c4d3  model/rategamma.cpp
1502d24033805f9d798947990313c2ce  alignment/alignment.cpp
```
