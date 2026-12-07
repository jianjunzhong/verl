# 给同事的使用说明（人看的部分）

1. 把 `hixl_p2p_selftest.py` 拷到一台 Ascend 机器上（最好整机 8 卡；至少 2 卡，fan-in/fan-out 用例需要 ≥3 卡）。
   环境要求：python ≥ 3.10、torch、torch_npu、CANN ≥ 8.5（带 `hixl` python 模块）。**不需要装 verl**。
2. 在该目录打开你的 coding agent，把下面「给 Agent 的 Prompt」整段贴进去。
3. agent 结束后，只需把**这一个 `hixl_p2p_selftest.py` 文件**发回给我（调试日志、环境信息、硬件测试结果都已经写在文件里）。
   如果最后还有没解决的失败，再顺手打包 `hixl_selftest_logs/` 最新一次的目录一起发我。

---

# 给 Agent 的 Prompt

## 你的任务

你在一台 Huawei Ascend NPU 机器上。当前目录有一个单文件 `hixl_p2p_selftest.py`，里面装着 verl（RL 训练框架）新写的
**HIXL 单边 RDMA（one-sided READ/WRITE）后端** `HixlEngine` 的完整副本，以及一套针对它的硬件测试。
这个后端是照着 CANN `hixl` 的 pybind 绑定写的，**从来没在真实 NPU 上跑过**。你的目标是：

> 在真实 NPU 上把它调到 **verl 生产可用**：全量测试通过、行为可解释、失败模式有界，且修改能干净地合回 verl。

同一套测试 harness 已经在 8×H20 上用 NIXL 后端（CUDA 侧的同类实现，已验证可用）完整跑通，
所以在 NPU 上看到的失败**大概率是 `HixlEngine` 或 HIXL 用法的问题**，不是测试本身的问题（但不排除，见规则 3）。

## 先读懂这个文件（5 分钟）

文件顶部 docstring 讲了全部约定，要点：

- `# >>>>>> VERL-SECTION BEGIN: <verl 路径>` … `# <<<<<< VERL-SECTION END` 之间是 verl 源码的**逐字节副本**，最终会被机械地导出并合回 verl：
  - `verl/plugin/platform/p2p/base.py`：跨后端契约 `P2PEngine`（NIXL 也实现它）；
  - `verl/utils/device.py :: get_npu_versions`、`verl/plugin/platform/platform_npu.py :: alloc_pinned_host`：NPU 主机内存分配策略；
  - `verl/plugin/platform/p2p/hixl_backend.py`：**主要调试对象**。
  - 段内 `# [single-file] <code>` 表示在 verl 里是 `<code>`（如相对 import）；以 `# [single-file-only]` 结尾的行在 verl 里不存在。
- HARNESS 部分：测试基础设施 + 测试用例，只通过公开的 `P2PEngine` 接口驱动后端。
- `DEBUG-LOG` 块（文件顶部）：你要填写的调试记录。
- `HARDWARE-RESULTS` 块（文件末尾）：由 `--record-results` 自动写入。

测试分类：

| 类别 | 含义 | 通过要求 |
|---|---|---|
| `env` | 环境与 HIXL API 全貌（签名、枚举、常量、拓扑、相关文件） | 必须 PASS |
| `contract` | verl 仓库里 `tests/plugin/test_p2p_contract_on_gpu.py` 的 1:1 移植 + 错误/生命周期契约 + HIXL API 假设检查 | 必须 PASS |
| `prod` | 生产需要的：跨进程/跨卡全组合、非对齐与边界、大量描述符、大块拆分、并发、WRITE 完成可见性与源缓冲立即复用、多 slab 与双向双角色、fan-in/out、跨线程、对端重启/死亡、超时恢复（READ+WRITE）、取消+quiesce、长时间随机、资源泄漏 | 必须 PASS |
| `probe` | 记录行为供决策（如连接后再注册、tensor view、comm_mode、host 内存类型） | 只在崩溃、挂死、**静默错误数据**时 FAIL |
| `bench` | 带宽/延迟 | 跑完即可，数据要合理 |

每个测试默认在**独立子进程**里跑：段错误 → `CRASH`（带 faulthandler 栈），挂死 → `TIMEOUT`（带全部线程栈），
不会拖垮整轮。每个测试的完整日志在 `hixl_selftest_logs/<时间戳>/<test id>.log`。

## 硬性规则

1. **修 bug 只改 VERL-SECTION**，主要是 `hixl_backend.py`；必要时可改 `alloc_pinned_host` / `get_npu_versions`。
   `base.py` 是跨后端契约，原则上不动；如果 HIXL 确实无法满足契约，在 DEBUG LOG 记 `CONTRACT-ISSUE`，写清楚证据、方案和对 NIXL 的影响后再改。
2. **VERL-SECTION 里的代码会原样进 verl**：保持现有风格（类型注解、docstring、`logger` 用法、注释密度和语气），
   不留 `print`/调试代码/硬编码 IP、端口、卡号或本机特有的 hack；新 import 放进该段自己的 import 区；遵守 `# [single-file]` 约定。
   注释只写代码本身表达不了的约束，不写"修复了 xxx"这类过程性话语（过程写进 DEBUG LOG）。
3. **不准为了通过而削弱测试**：不删断言、不放宽 bound/超时、不把 `prod` 降成 `probe`、不加 skip、不改测试数据规模。
   可以**新增**测试和诊断。若你有证据认定某个测试本身写错了，可以修，但必须记 `HARNESS-CHANGE` 并写明证据。
   `--timeout-scale` 只用于诊断，最终全量运行必须用默认值 1.0。
4. **每个修复都要有证据**，不要猜 API：`python -c "import hixl; help(hixl.Hixl)"`、`--env` 输出里的 pybind 签名/docstring、
   CANN 头文件（`--env` 的 `hixl_related_files` 会列出 `hixl*.h`、`hixl_py*.so` 等路径）、HIXL/CANN 官方文档、`--trace-hixl` 的调用轨迹、CANN plog。
5. **宁可清晰报错，也不能静默给错数据或无限挂起**。HIXL 做不到的事，后端应当抛出带说明的异常。
6. **公共接口不变**：`HixlEngine` 已有构造参数、`P2PEngine` 方法签名、环境变量名（`VERL_P2P_*`）保持兼容。
   注意 verl 仓库里还有基于 stub 的 CPU 单测（`test_p2p_capability_on_cpu.py`），请不要删掉对 `comm_mode`、`transfer_sync` 回退、`connect_info` nonce、`quiesce`、IPv6 endpoint 格式化等特性的支持。
   新增参数必须有默认值，并在 DEBUG LOG 说明。
7. 不要改文件里的 marker 行（`>>>>>>` / `<<<<<<`），否则无法导出合并。

## 工作流程

**Step 0：摸清环境和 API**
```bash
python hixl_p2p_selftest.py --env > env.json        # 重点看 hixl_api / hixl_import / get_npu_versions / hccn_conf
python hixl_p2p_selftest.py --list
python hixl_p2p_selftest.py -k contract.hixl_api_assumptions
```
对照 `HixlEngine` 用到的每个 HIXL 符号，确认签名、返回值形态、枚举名、常量值与代码假设一致。

**Step 1：全量跑一遍拿基线**
```bash
python hixl_p2p_selftest.py --json baseline.json
```

**Step 2：逐个修**。推荐顺序：`contract.hixl_api_assumptions` → `contract.error_and_lifecycle_semantics` → 其余 `contract.*`（同进程）→ `contract.cross_process_*`
→ `prod.xproc_matrix` → `prod.write_visibility_and_buffer_reuse` → `prod.multi_slab_and_bidirectional_mesh` → 其余 `prod.*` → `probe.*` → `bench.*`。调试手段：
```bash
python hixl_p2p_selftest.py -k prod.peer_death --inproc -v --trace-hixl   # 同进程直跑，打印每个 hixl 调用、参数、返回码(带名字)、耗时
python hixl_p2p_selftest.py -k <id> --ascend-log                          # CANN 日志打到 stdout（ASCEND_GLOBAL_LOG_LEVEL=1）
python hixl_p2p_selftest.py -k <id> --engine-kw '{"comm_mode": "comm"}'    # 给所有引擎加构造参数做对照实验
python hixl_p2p_selftest.py -k <id> --devices 0,1 --repeat 5              # 指定卡 / 重复跑抓偶发
```
CANN 自己的日志一般在 `~/ascend/log/debug/plog/`（或 `$ASCEND_PROCESS_LOG_PATH`）。
可以在 harness 里加临时诊断，但最终交付前删掉临时代码，或者作为正式诊断保留并记录。

**Step 3：回归**
```bash
python hixl_p2p_selftest.py                       # 连续两次全量都要 GATE PASSED
python hixl_p2p_selftest.py                       
python hixl_p2p_selftest.py -k prod.timeout -k prod.cancel -k prod.peer_death -k prod.fan -k probe.close --repeat 3
```

**Step 4：收尾**
1. 填写文件顶部 `DEBUG-LOG`：Environment 行；每处改动一条（where / kind / symptom / root cause+证据 / fix / verified by）；回答 Q1–Q7。
2. 校验能导出（`--export` 会同时检查 4 个 VERL-SECTION 完整性、校验导出的 `.py` 语法，并导出 `_report/DEBUG-LOG.txt` 和 `_report/HARDWARE-RESULTS.json`）：
   `python hixl_p2p_selftest.py --export /tmp/hixl_export && python -m py_compile /tmp/hixl_export/verl/plugin/platform/p2p/hixl_backend.py`
3. 最后一步、在最终代码上执行：`python hixl_p2p_selftest.py --record-results`（会跑全量并把结果写进文件末尾；必须使用默认 `--timeout-scale 1.0`）。
4. 告诉用户：把 `hixl_p2p_selftest.py` 这一个文件发回即可。

## 完成标准

- 默认参数（`--timeout-scale 1.0`、不带 `-k`）在 ≥3 卡（最好 8 卡）上全量 **GATE PASSED**，连续两次；flake 回归通过。
  在 ≥3 卡且 backend=hixl 时不应出现任何 SKIP。
- `DEBUG-LOG` 完整、每条有证据；Q1–Q7 有答案。
- `HARDWARE-RESULTS` 由 `--record-results` 在最终代码上写入，gate 为 PASSED。
- `--export` 正常，导出的文件能编译。
- 如果确实有修不了的问题（例如 HIXL/CANN 本身的限制或 bug）：不要硬凑通过；在 DEBUG LOG 记 `KNOWN-LIMITATION`，
  给出最小复现、版本号和建议的处理方式（后端报清晰错误 / 契约调整 / 等 CANN 修复），并照常 `--record-results`（gate 为 FAILED 也要记录）。

## 优先排查的风险点（都是推测，逐一用证据确认或排除）

1. **API 形态**：`register_mem` 是否返回 `(ret, handle)`；`transfer_async` 的参数个数（是否需要额外的 args/选项对象）和返回 `(ret, req)`；
   `get_transfer_status` 返回 `(ret, status)` 还是只返回 status、终态之后再查返回什么；`connect`/`disconnect`/`transfer_sync` 是否接受关键字 `timeout_in_millis`；
   `MemDesc(addr, len)`、`TransferOpDesc(local_addr=, remote_addr=, len=)` 构造方式；`SUCCESS`/`PARAM_INVALID`/`ALREADY_CONNECTED` 常量与 `TransferStatus` 成员名。
2. **initialize**：`local_engine` 字符串格式（`ip:port` / 纯 ip；是否必须是 device 网卡 IP——参考 `hccn.conf`；IPv6 写法）；
   options 的 key 和取值（`LocalCommRes` 的 JSON 和版本号、`GlobalResourceConfig`）；`comm_mode="auto"` 通过 `get_capability(CLIENT_SERVER_COMM)` 探测的逻辑是否正确。
3. **设备上下文**：`__init__` 用 `torch.npu.current_device()` 绑定设备而**忽略了 `local_rank`**；在没调用过 `set_device` 的线程里建引擎或发起传输会怎样
   （`prod.transfers_from_other_threads`、`probe.engine_built_in_fresh_thread`）。HIXL 是否要求调用线程绑定 ACL context。
4. **注册顺序**：HIXL 要求 `connect` 前注册全部本地内存。initiator 在首次传输后再 `register()`、target 在对端已连接后再注册，分别是什么行为（两个 `probe.register_after_connect_*`；另注意 `prod.target_reregister_new_slab` 会测 target 注销旧 slab 再注册新 slab、随后 initiator `invalidate_peer + add_peer` 重连）。
   请做出决定并实现：要么透明支持（确认没有 in-flight 传输后断开 → 注册 → 下次传输重连），要么抛出清晰的错误；绝不能崩溃或给出错误数据。在 Q1 写明选择和理由。
5. **主机内存**：A2/A3 需要 `aclrtMallocHost`（torch `pin_memory=True`），A5 需要普通 `malloc`；`get_npu_versions()` 先执行 `npu-smi info -t board -i 1`，在某些容器/单卡上会抛异常，
   导致 `alloc_pinned_host` 退回 pinned（在 A5 上可能选错）。用 `probe.host_alloc_modes` 和 `--env` 的 `npu_smi_board_0` 验证当前芯片上的实际情况。
6. **超时/取消与并发 close**：超时后 `disconnect` 一个 DMA 还在进行的链路是否安全；orphan handle 的 drain 与 `quiesce()` 语义是否成立；
   `close()` 时还有 in-flight 传输怎么办（注意当前 `_xfer_ranges` 看到 `req not in self._active_handles` 会直接 `return` 而非抛错，而 `close()` 清空了 `_active_handles`；`probe.close_with_transfer_in_flight` 会记录 `dst_matched_if_completed`）；
   另若走 `transfer_sync` 回退路径，检查返回 `hixl.TIMEOUT` 时是否应抛 `TimeoutError` 而非 `RuntimeError`。
7. **阻塞事件循环**：`_ensure_connected` 在协程里同步调用 `connect()`，最长阻塞 asyncio loop `connect_timeout` 秒
   （`prod.peer_death_*` 的 details 里有 `max_event_loop_stall_s`）。如果明显（>1s），评估放到 executor 线程里做（注意线程 ACL context），并记录决定。
8. **对端死亡/重启**：connect 一个已死的 target、连接后 target 被 kill、target 同端口重启且缓冲区地址不变但数据变了：是否都在 bound 内报错，是否会卡在 C++ 里，之后同一个引擎能否恢复，是否会读到旧数据。
   （连接后对端被 kill 的情况，测试允许"读成功但内容恰好是对端死前的数据"——同节点传输可能仍映射着对端内存，NIXL 走 CUDA IPC 时就是这样；返回任何其他内容都算失败。）
9. **同进程 target + initiator & 跨进程双角色**：`contract.*` 是在同进程里建 target + initiator（verl 的 NPU CI 也会这么跑）；`prod.multi_slab_and_bidirectional_mesh` 则是两个进程各自同时持有一个 target 和一个 initiator 互连。
   如果 HIXL 不支持同进程自连，记录为 `CONTRACT-ISSUE` 并给出方案（在 Q2 和 Q7 写清楚两者的实测结论）。
10. **WRITE 硬件 ACK 与缓冲复用**：`verl` 的权重同步（如 `sharded_nixl`）在 `await write_ranges(...)` 返回后会立刻复用本地 staging buffer 并通过 TCP/ZMQ 通知对端读数据。
    用 `prod.write_visibility_and_buffer_reuse` 验证 HIXL 的 `COMPLETED` 状态确实代表远端数据已可见且本地 DMA 已停止读取源缓冲。
11. **规模边界**：单次描述符个数上限、单个描述符大小上限（`VERL_P2P_MAX_READ_BYTES` 默认 512 MiB）、非对齐偏移/长度及精确末尾字节、多 slab 注册表上限、tensor view（64 KiB 对齐 vs 非对齐）注册。
12. **资源**：反复创建/关闭 initiator 和 target 引擎的 fd、线程泄漏；`_pick_free_port` 先 bind 再释放存在端口竞态。
13. 若本机 `hixl` 有 `transfer_async`，`transfer_sync` 回退路径不会被执行到；这没关系，但请在 DEBUG LOG 写明本机走的是哪条路径。
