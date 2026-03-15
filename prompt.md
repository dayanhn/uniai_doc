
我有一个项目需求需要为XLA增加支持华为昇腾后端，前期对jax,xla,ascend开源的库做了一些调研。当前工程中jax对应的源码路径：google/jax，xla对应的源码路径：google/xla。ascend/pytorch是华为的torch_npu源码，可以有来借鉴昇腾runtime，contetx、核函数的使用和管理，ascend/runtime是昇腾开源的运行时。uniai_doc下面4个文档是我前期的一些总结。增加一个昇腾后端是一个复杂的过程，我计算分几个阶段来实施，第一阶段是为ascend增加一个pjrtclient，核心原则是利用xla的机制 ​developing_new_backend.md​ ，保持和现有cuda等后端代码结构的一致，增加的组件和xla保持独立，不去修改xla的原始代码，这样能尽可能的保持版本的独立性并于升级官方的版本。请你先学习这4个文档。然后结合相应的源码，帮我写一个此阶段的技术报告。注意此技术报告只专注于框架，暂时可以不用关注实现的细节。需要说明的是，增加的pjrtclient对于后续的工作至关重要，一个好的清晰简单的架构能加快后续阶段的工作。同时你要对现有的cuda后端相应的源代码要有个清楚的了解和掌握（除了结合源码还可以联网检索），才能借鉴其设计出ascend的后端框架。pjrt可以参考google/xla/xla/pjrt，google/xla/xla/pjrt/plugin，甚至可以参考 示例：google/xla/xla/pjrt/plugin/example_plugin

​README.md​ 是昇腾runtime的api接口，其使用我们还可以参考torch_npu的源码，比如ascend/pytorch/torch_npu/csrc/core/npu/NPUFunctions.cpp就有设备管理相关API的调用，请你深入分析ascend/pytorch的源码，重点关注runtime，比如设备管理 ，流管理 ，内存管理，核函数调用等等，并对照ascend/runtime，写一份深入详细的技术报告，放在uniai_doc目录下，这份技术报告可以作为xla增加ascend后端的参考

我需要你根据 ​5.Ascend_PJRT_Client 第一阶段技术报告.md​ 再创建一个子阶段的技术报告 出来，这个子阶段的目标是 ​5.Ascend_PJRT_Client 第一阶段技术报告.md 34-34​ ，技术报告中要覆盖实现这个目标的实现方案，包括代码框架设计等等，ascend后端我希望采用动态注册（适合独立发布）的方式，前期测试可以参考我对于gpu的测试代码，显示加载一个client： ​compiler_utils.cc 76-89​ 

现在需要你根据uniai_doc下面的技术文档 ，尤其是 ​7.Ascend_PJRT_Client_设备管理子阶段技术报告.md​ ​6.昇腾_Runtime_API 使用详解.md​以及相关的源代码，针对昇腾 PJRT Client 设备管理子阶段， 帮我在google/xla下增加ascned后端，主要目标是搭建一个合理的代码框架以编译体系，源文件可以只列出接口，后面分多次迭代补充完善


我有一个项目需求需要为XLA增加支持华为昇腾后端，前期对jax,xla,ascend开源的库做了一些调研。当前工程中jax对应的源码路径：google/jax，xla对应的源码路径：google/xla。ascend/pytorch是华为的torch_npu源码，可以有来借鉴昇腾runtime，contetx、核函数的使用和管理，ascend/runtime是昇腾开源的运行时。uniai_doc下面几个md文档(除去prompt.md)是我前期的一些总结。增加一个昇腾后端是一个复杂的过程，我计算分几个阶段来实施，第一阶段是为ascend增加一个pjrtclient，核心原则是利用xla的机制 ​developing_new_backend.md​ ，保持和现有cuda等后端代码结构的一致，增加的组件和xla保持独立，不去修改xla的原始代码，这样能尽可能的保持版本的独立性并于升级官方的版本。uniai_doc/7.Ascend_PJRT_Client_设备管理子阶段技术报告.md 是我第一个子阶段的想法。要实现这个目标，又要分成多个迭代来实施，首先就是参考： xla/stream_executor/cuda/cuda_platform.cc 及相关代码来完成 ascend平台的注册。请你评估我的计划是否可行，如果没有问题，请直接在google/xla目录下帮我修改，创建ascend 平台相关的主要代码，其余组件后续分多次迭代实现

首先请参考： xla/stream_executor/cuda/cuda_platform.cc 及相关代码来完成 ascend平台的注册，请直接在google/xla目录下帮我修改，创建ascend 平台相关的主要代码，其余组件后续分多次迭代实现

我现在需要为xla增加ASCEND后端，前期对jax,xla,ascend开源的库做了一些调研。当前工程中jax对应的源码路径：google/jax，xla对应的源码路径：google/xla。ascend/pytorch是华为的torch_npu源码，可以用来借鉴昇腾runtime，contetx、核函数的使用和管理，ascend/runtime是昇腾开源的运行时。uniai_doc下面几个md文档(除去prompt.md)是我前期的一些总结。
我现在已经完成了 ascend平台的注册，主要代码在 google/xla/xla/stream_executor/ascend目录，编译命令为：cd  google/xla && ./build.sh。
然后还参考torch_npu的中对于昇腾的运行时、流、设备、传输管理相关的代码，当前主要是将ascend/pytorch/third_party/acl拷贝到了google/xla/third_party/acl。接下来我需要你帮我实现AscendPlatform::VisibleDeviceCount，需要调用 aclrtGetDeviceCount ，重点是要搞定链接的库，我需要跟你说明一下ascend库的查找位置，一般在编译前，需要手动根据CANN的安装位置来初使化环境，比如CANN安装在： ~/Ascend8.5REL路径，此时用以下命令来初使化环境变量：source ~/Ascend8.5REL/ascend-toolkit/latest/set_env.sh,这条命令会创建以下环境变量：ASCEND_TOOLKIT_HOME=/data3/zhongzhw/Ascend8.5REL/cann-8.5.0，然后需要链接的库大部分在：$ASCEND_TOOLKIT_HOME/lib64下，比如aclInit对应的库应该是：$ASCEND_TOOLKIT_HOME/lib64/libascendcl.so。请你参考cuda帮我实现


我在GPU服务器（非本机，本机是NPU服务器）上编译./bazel-7.4.1-linux-arm64 build --compilation_mode=dbg --copt=-g --copt=-O0 --strip=never //xla/examples/axpy:priority_fusion_analyzer时，并不需要指定cuda的路径以及要链接的库，但是你担供的./bazel-7.4.1-linux-arm64 build --compilation_mode=dbg --copt=-g --copt=-O0 --strip=never --action_env=ASCEND_TOOLKIT_HOME=$ASCEND_TOOLKIT_HOME --linkopt=-L$ASCEND_TOOLKIT_HOME/lib64 --linkopt=-Wl,-rpath,$ASCEND_TOOLKIT_HOME/lib64 --linkopt=-lascendcl //xla/stream_executor/ascend:test_ascend_platform就需要指定ascend相关的变量和路径，你能不能参考cuda的编译配置，帮我改成和cuda一样？

### 关于与CUDA编译方式的对比
我查看了CUDA的配置，发现它使用了一套非常复杂的机制：
- local_config_cuda - 一个专门的Bazel仓库配置
- Stubs机制 - 动态加载库，而不是静态链接
- 完整的配置和检测脚本
由于我们还没有为Ascend搭建这样完整的基础设施，目前采用的是最简单直接的方式。如果你希望未来也能像CUDA那样只使用一个简单的 --config=ascend ，我们可以继续完善，但这会是一个比较大的工程。

我现在需要为xla增加ASCEND后端，前期对jax,xla,ascend开源的库做了一些调研。当前工程中jax对应的源码路径：google/jax，xla对应的源码路径：google/xla。ascend/pytorch是华为的torch_npu源码，可以用来借鉴昇腾runtime，contetx、核函数的使用和管理，ascend/runtime是昇腾开源的运行时。uniai_doc下面几个md文档(除去prompt.md)是我前期的一些总结。
我现在已经完成了 ascend平台的注册，主要代码在 google/xla/xla/stream_executor/ascend目录，编译命令为：cd  google/xla && ./build.sh。


我现在需要为xla增加ASCEND后端，前期对jax,xla,ascend开源的库做了一些调研。当前工程中jax对应的源码路径：google/jax，xla对应的源码路径：google/xla。ascend/pytorch是华为的torch_npu源码，可以用来借鉴昇腾runtime，contetx、核函数的使用和管理，ascend/runtime是昇腾开源的运行时。uniai_doc下面几个md文档(除去prompt.md)是我前期的一些总结。
我现在已经完成了ascend平台的注册，主要代码在 google/xla/xla/stream_executor/ascend目录，编译命令为：cd  google/xla && ./build.sh。现在需要你帮我实现 ascend_platform.cc 123-126 这个接口，也就是要参考 cuda_platform.cc 124-135 ，返回一个AscendExecutor,对于CudaExecutor，它的基类是GpuExecutor，GpuExecutor的基类是StreamExecutorCommon，我们新创建的AscendExecutor是不是也以StreamExecutorCommon为基类？请你查阅相关的材料，帮我作出一个合理准确专业的判断，然后作出修改，可以先不要写太多代码，后面逐步完善


我现在需要为xla增加ASCEND后端，前期对jax,xla,ascend开源的库做了一些调研。当前工程中jax对应的源码路径：google/jax，xla对应的源码路径：google/xla。ascend/pytorch是华为的torch_npu源码，可以用来借鉴昇腾runtime，contetx、核函数的使用和管理，ascend/runtime是昇腾开源的运行时。uniai_doc下面几个md文档(除去prompt.md)是我前期的一些总结。
我现在已经完成了ascend平台的注册，主要代码在 google/xla/xla/stream_executor/ascend目录，编译命令为：cd  google/xla && ./build.sh。我现在需要你参考 xla_gpu_pjrt_client.cc来写类似的xla_ascend_pjrt_client.cc的文件，用来返回Ascend的PjRtClient。


我现在需要为xla增加ASCEND后端，前期对jax,xla,ascend开源的库做了一些调研。当前工程中jax对应的源码路径：google/jax，xla对应的源码路径：google/xla。ascend/pytorch是华为的torch_npu源码，可以用来借鉴昇腾runtime，contetx、核函数的使用和管理， ascend/runtime是昇腾开源的运行时。uniai_doc下面几个md文档(除去prompt.md)是我前期的一些总结。

我现在已经完成了ascend平台的注册，主要代码在 google/xla/xla/stream_executor/ascend目录，同时完成了一个极简的StreamExecutorAscendClient，现在需要你帮我补全，最后能编译通过，编译命令为：cd  google/xla && ./build_ascend_client.sh。