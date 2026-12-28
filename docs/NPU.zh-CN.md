# Intel NPU 分区与 OpenVINO 共享输入输出

从 v0.13.0 起，Hyper-V Accel-P 正式支持 Intel AI Boost 的单个 NPU 分区，可独立使用，也可与 GPU 共用 `accelp.ko`。两者使用各自的适配器通道，共用全局 VMBus 通道。GPU 继续通过 DRM render 节点工作。计算分区注册为 DRM accel 节点，提供 Intel Level Zero 所需的部分 IVPU 接口。GPU 应用枚举适配器时会跳过计算分区。

## 环境

- 已验证 Debian 13 amd64、Linux 6.12、Intel GPU `8086:7D67` 与 AI Boost `8086:AD1D`。客户机须能看到计算分区 `1414:008A`，只有图形分区 `1414:008E` 时无法使用 NPU。
- 按[安装与内核构建说明](NATIVE.zh-CN.md)准备模块。仅在设备空闲时切换，旧版 gpup 与 accelp 不能同时使用同一全局通道。使用图形分区时还需升级相应的用户态库。v0.12.0 发行包仅提供图形模块。
- 实测用户态为 [Intel Linux NPU 驱动 v1.39.1](https://github.com/intel/linux-npu-driver/releases/tag/v1.39.1) 中的 Level Zero 驱动和编译器、libze1 1.20.6、OpenVINO 2026.5.1 和 NumPy 2.5.5。NPU 用户态依赖需单独准备。核对 libze_loader.so.1 和 libze_intel_npu.so.1 可用，使用私有目录时可以通过 ZE_ENABLE_ALT_DRIVERS 指向后者的绝对路径。
- 打开 NPU 设备和执行 `ioctl` 都需要 `CAP_SYS_ADMIN`。驱动只接受打开该设备的进程发起的 `ioctl`，请让同一个推理进程完成两步操作。

在已加载模块并配置用户态的客户机上，从源码目录运行测试。仅构建内核时，使用 `scripts/accelpctl status`。

```bash
accelpctl status
python3 tests/npu/shared_io.py --count 64 --seed 1
accelpctl status
```

## 直接使用请求的张量

编译时明确选择 `NPU`。固定输入输出尺寸，为每个活跃请求各保留一组张量。生产者把特征直接写入输入视图，消费者在下一次推理前读取输出视图。

```python
compiled = core.compile_model(model, "NPU")
req = compiled.create_infer_request()
src = req.get_input_tensor()
dst = req.get_output_tensor()
features, scores = src.data, dst.data
for sample in stream:
    write_features_into(sample, features)
    req.infer(share_outputs=True)
    consume_before_reuse(scores)
```

`write_features_into` 和 `consume_before_reuse` 由应用实现。把已有数组赋给 `features[:]` 仍然会拷贝输入。需要长期保存某次结果时，请独立保存，或等消费者释放该请求后再复用。

[验证程序](../tests/npu/shared_io.py) 直接在输入视图内生成数据，检查两个张量均完整位于加速设备的可写共享映射，逐次核对张量地址、返回值与输出视图共享内存、实际执行设备和 NumPy 参考值。驱动固定 GEM 页并通过 Hyper-V 建立映射。这个测试验证应用与请求之间的零拷贝，不能排除插件、宿主或硬件内部的搬运。没有验证 GPU 到 NPU 的 DMA-BUF 导入。单独创建 host tensor 再绑定的路径在实验中发生提交错误，当前示例只使用请求自带的张量。

## 边界和统计

仅支持一个计算分区。接口使用固定的 37xx 兼容参数，同步提交并等待 fence。单缓冲区最多 256 MiB，单个打开文件最多 512 MiB。未覆盖跨进程导入、异步并发、热插拔、休眠或复位恢复。此接口不提供多租户安全隔离。

`accelpctl status` 显示当前模块及设备路径。`npu_clients` 和 `npu_bytes` 统计驱动跟踪的会话和缓冲区，`npu_inferences` 统计成功批次中的推理命令，`npu_errors` 统计批次运行失败。计数随模块卸载重置。

## 查看进程的 NPU 使用率

v0.14.0（DKMS 0.8.0）起，先用 `accelpctl status` 确认已加载新版模块。选择一个正在连续推理的进程，把示例中的 1234 换成其 PID。读取其他用户的进程需要相应的 procfs 权限。

```bash
sudo accelpctl npu 1234
```

命令间隔一秒读取两次 `/proc/PID/fdinfo/FD`，按 `drm-client-id` 去重。输出的 `busy_ns` 是这些会话的累计运行时间增量，`elapsed_ns` 是单调时钟测得的采样间隔。两者相除得到进程的 NPU 使用率，百分比最多显示 100%。这只反映该进程在当前计算分区上的运行时间。其他进程、宿主和其他虚拟机的负载不在其中。短任务、文件关闭或采样期间客户端变化可能导致缺失，建议选择持续运行的推理任务。

驱动用会话所属的宿主进程句柄查询 WDDM `PROCESS_NODE`。当前所有批次共用节点 0 的一个上下文。`accelp-npu-time` 是宿主 `RunningTime` 换算的累计纳秒数，`accelp-npu-inferences` 是该会话成功批次中的推理命令数。使用独立字段可以避免原版 htop 将 NPU 活动计入 GPU%。原版 htop 没有 NPU 列。

仅在读取 fdinfo 且有新完成的批次时查询，成功后缓存 100 毫秒。首次完成前没有时间字段。宿主查询失败或时间回退时省略时间字段，5 秒后再按需尝试，推理继续运行。`accelpctl status` 中的 `npu_stats_queries` 和 `npu_stats_errors` 分别统计查询和错误次数。多名读取者会共享缓存，短采样区间可能有偏差。

在已配置推理环境的空闲测试客机中关闭其他监控工具，运行 `python3 tests/npu/fdinfo.py`。测试并行启动两个共享张量推理进程，只暂停和恢复自己启动的进程，检查按需查询、缓存、独立计时和退出回收。
