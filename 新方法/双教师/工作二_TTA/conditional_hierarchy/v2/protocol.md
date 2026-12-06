# N12-A：支持条件分类器工程前置

2026-11-07。首次真实TabICL运行前冻结。本阶段使用训练侧合法支持标签作为上下文，不解释留出房间标签，不评价准确率。直接TabICL为工程载体及未来外部模型控制，不能自动视为独立新方法贡献。

## 资产与环境

官方原版TabICL0.1.3，源码commit c4cd0d02feef7a8440bd7f656aa8f356a6ce0982。PyPI wheel SHA256 b7cf7c504d94bd6e4099ecd22ff7b20b1e6ea580f6e0761f3c1bd0b705b3a797。

官方旧权重来自jingang/TabICL-clf，revision eaf789a9b25ee8486d6f48997ba076f850bbc30b，文件tabicl-classifier-v1-0208.ckpt，SHA256 f5bae1d31181a1bb4ab8e97d2a5e62a504e856f23b4ea62c7fcc2f8eec4995b6，108313922字节。只从固定公开URL下载，先核SHA后weights_only加载，禁止API自动下载或升级到v2。

在新独立venv中安装，系统Python3.10.12、Torch2.2.2/cu118优先。所有依赖锁定安装报告，原pointcept环境不升级。依赖安装失败保留日志，不改原环境绕过；若新版本不兼容，记录工程阻断再判断，不静默替换。

冻结source_support.npz SHA256 3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920：7135行，row_index=arange，scene/point_id/coord与control_memory逐字节相同，feat为同pass原始未L2的256D访问均值；prob为真实原头逐访问softmax累加归一化。不能用head(meanfeat)替代source概率。

## 固定分折与权限

按物理房间scene名前9字符分组。仅按身份选支持原点最多的房间，ties房间字典序；该房间全点作为query，剩余所有合法支持作为context。选择后先保存并封存split，再流式解释训练侧标签。ZIP可解压跳过字节，但held标签值不得转成数组或用于预测/评分。

每个训练标签必须属于manifest该scene授权集合；保留全部57类。支持上下文不裁点、不降维、不按置信度挑样。源模型已见支持，整房间排除只隔离条件分类模块，不称encoder-unseen。

## 固定单模型API

`TabICLClassifier`参数固定：n_estimators=1，norm_methods=['none']，feat_shuffle_method='random'，class_shift=False，batch_size=1，use_hierarchical=True，use_amp=True，softmax_temperature=0.9，average_logits=True，model_path为固定本地权重，allow_auto_download=False，checkpoint_version='tabicl-classifier-v1-0208.ckpt'，device='cuda:0'，random_state=42，n_jobs=4。

外部CUDA_VISIBLE_DEVICES=7，逻辑cuda0对应物理GPU7。random+n1是固定seed的一次特征置换；不使用原版会落入异常分支的feat_shuffle_method='none'。不默认32次集成，不对源特征额外L2。

57类官方层次为根6组与6叶，leaf class sizes=[10,10,10,9,9,9]，全query经过全部叶；输出必须按classes_=0…56映射。未来source混淆组织分组只是待验证项目假设，本阶段使用官方默认类序，不改外仓、不测试新分组效果。

## 真实工程检查

完整query房间一次predict_proba。固定前min(16,Q)行再按1/7/8截成chunk分别预测（末段按实际长度），并一次固定逆序预测后还原。各结果与完整query抽点比较，atol=rtol=1e−5、argmax差0；分批/逆序只用于无GT数值工程检查，不作集成输出。

检查输出[Q,57]、有限非负、行和误差≤1e−5、classes_严格0…56，行身份保序。保存全部预测/身份、重复检查、成本、峰值allocated/reserved、Torch/CUDA/依赖版本、输入/权重/模型state、RNG/backend前后凭证；模型字段已静态核为classifier.model_，配置字段为classifier.inference_config_。fit后通过公开model_.to(clf.device_)显式移到逻辑cuda0，单列model_move_seconds，然后对classifier.model_参数和buffers计算SHA，要求多次预测前后不变。该迁移无参数拟合，不修改外部源码。

Python、NumPy、Torch CPU及目标CUDA RNG/backend在作用域保存，固定seed42并在退出时恢复；模型eval、参数不更新。内层300秒/CPU4/GPU7，外层330秒。GPU7独占，不为其他任务预留显存；以实际OOM和预注册预算为资源边界。全流程成本与首次fullquery、重复parity额外成本分开；不能把重复parity总耗时直接当单次部署费用，亦不能隐去每predict支持侧重算。

使用公开inference_config接口，为COL_CONFIG、ROW_CONFIG、ICL_CONFIG统一设置min_batch_size=50000、offload=False、device='cuda:0'、use_amp=True、verbose=True。官方safe batch上限50000且取max(min,estimate)，因此本前置COL约260行、ROW少于7600行时整batch直跑；内部多batch路径在batch<=min时遇OOM也直接抛出，不能减半重试。hierarchy ICL本就auto_batch=False。不存在max_batch_size或auto_batch配置键，不发明这些参数。核验clf.inference_config_的实际三Mgr字段。此静态控制须经真实运行验收；不能以默认最终成功冒称从未OOM。OOM、超时、自动转CPU或参数变化均记失败，不删支持、不改维度、不增加预算救运行。

## 终态

fresh输出，所有数据先封存再终态；summary/run/progress异常分别落盘，锁和定时器防止success后晚到timeout覆盖。不自动支持OOF、不读任何held效果、不打开7locked或正式val。

任一接口/identity/parity/资源门失败停止本工程版，先取证，不扫参数。通过只放行制定正式支持机制/匹配控制，不表示研究成功。正式双seedHM、Base、最强同资源控制和部署费用门保持不变。


# N12-A v2：推理缓存状态检查修正

2026-11-07。首次v1真实调用已完成全query预测，但工程状态门未通过，旧代码与attempt1完整保留。本补充只修正可证实的工程检查问题，不修改模型、特征、分折、训练标签权限、API、随机种子、概率一致性门或300/330秒预算。

## 修正依据

固定官方wheel的rope.py将cached_freqs/cached_scales初始设为None；tmp_store用register_buffer(persistent=False)登记首次forward生成的缓存，Encoder默认cache_if_possible=True且learned_freq=False。缓存因此可在eval/no_grad时由None物化为Tensor，出现在named_buffers但不进入state_dict。v1将所有named_buffers合成一个SHA要求不变，无法区分该缓存与学习参数，属于工程状态门定义错误。

v1只保存总hash，尚不能证明实际变化只有这些缓存。v2必须以逐tensor证据验证，不能假定全部异常已解释，也不能简单去掉所有buffer检查。

## 不变与缓存门

- 全部named_parameters与持久state_dict字段、shape/dtype/device/字节SHA必须前后一致，不允许任何新增、删除或数值改变。
- 非持久buffer仅允许精确字段`row_interactor.tf_row.rope.cached_freqs`在首次前向由None物化；owner必须是固定官方RotaryEmbedding，配置use_xpos=False。`cached_scales`和`scale`保持None，其他任何非持久buffer变化仍失败。逐项记录名称、shape、dtype、device、SHA及变化类型。
- 对允许缓存核验其确定性频率/尺度构造、有限值、类型与device约束；不能仅靠名称contains('cache')跳过。无法核验的变化失败，不扩大白名单。
- 不额外warmup后才计时，第一次实际forward成本继续完整计入。

## 留证修正

每次官方predict返回概率后，先以原子方式保存未验收调用输出和行身份，再检查概率、配置与模型状态。未验收文件不得当成功结果或评分；只有完整工程门通过后才能总seal及成功终态。

保留primary exception与traceback。finally内状态检查、费用保存、RNG恢复等失败各记secondary_errors/secondary_state_error，不覆盖原始错误。任何失败保留已产生的调用、逐tensor差异及显存/耗时，不伪造完整预测。

## 原实验保持

6756个训练侧合法支持、379个query点的结构分折规则不变；原特征未L2；seed42、单成员、57类官方树、逻辑cuda0映射物理GPU7、三Mgr min_batch_size50000/offloadFalse、CPU4、不自动OOM重试；Qfull加最前16行1/7/8分块和逆序一致性atol=rtol1e−5且argmax差0。

新代码快照smoke_code_v2，新输出smoke_v2_attempt1，保留原v1及全部产物。训练侧标签可用，held标签不解释不评分。此次仍只工程前置，尚不代表独立层次机制或正式双seed目标通过。
