# N2多视图机制：原点与可见性前置检查

2026-11-06。当前结论是**部分通过，RGB掩码到深度/三维的物理配准仍阻塞**，不是N2方法效果。

本轮只在已授权开发扫描scene0392_00上读取coord/point_id、原PLY、首个缓存视图00000及对应深度/相机元数据，未读语义GT、locked或val，未生成方法预测。没有使用GPU。

- 237895行原PLY xyz、训练coord.npy、查询cache coord逐位相同，point_id=arange；该链路无需axisAlignment变换，已核对旧预处理代码。
- 均匀抽样20000个原点，在cut_bound=10的公开诊断下，2624点在图内（13.12%），848点满足已测深度可见性（4.24%，占图内32.317%）。使用绝对深度差≤0.1m，残差中位1.978cm、95分位7.973cm。cut0诊断图内13.84%、可见4.48%；两个cut均不从GT选。
- 现有Torch投影器在CPU与显式公式逐项相同；另一个NumPy实现使用不同遮挡定义，未混用。
- 后续定向追查已确认包含本场景的两份train YAML均为cut10/img_interval2；adapter仅硬链接首帧且不做注册。RGB mask968×1296到depth480×640仍只有比例缩放，实际跨相机外参或上游registered证据未找到，配准结论为blocked。详见[来源与ISB契约JSON](calibration_provenance_and_isb_schema.json)。
- 首次脚本因服务器Python3.8无ast.unparse退出，1.499秒；兼容修复另存attempt2，1.678秒完成。原始失败记录保留，不修改旧生产源码。

结构化证据：[第二次检查JSON](result_scene0392_00_attempt2.json)、[配准来源核查](calibration_provenance_and_isb_schema.json)、[ISB重导出可实施性](isb_geometry_reexport_feasibility.json)。原脚本与输入hash在JSON中。定向追查已收口，不全盘扫、不假定identity、不用别的场景外参替代、不通过语义效果挑映射。原ISB检查点已知路径缺文件，现有缓存只可作明确披露来源不完整的条件性探索。

在配准未核明前，N2三维预测保持关闭。可以核验原始二维mask冲突的存在性，但这不能宣称三维分割增益。已语义筛选的final600输出不作为原始掩码替代。
