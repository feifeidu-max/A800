# 新版本首次服务器完整测试记录

构库已成功完成2355.666秒，三份实际库独立哈希/预算/共享特征核验通过。随后首次服务器完整测试运行62项，59项通过、3项ERROR，0项断言失败，原始`tests.log`和`unit_tests.json`保留不覆盖。

三项ERROR均为本地/远端目录布局差异：

- `test_development.py`两项用本地`实验记录/20261106_failure_redesign/redesign_base_split.json`路径，远端部署清单位于code目录。
- `test_selection.py`一项用本地`joint_inference/joint_solver.py`，远端旧代码位于独立work2_joint目录。

修复仅为测试fixture显式环境路径：`SELECTIVE_SPLIT_PLAN`、`SELECTIVE_EXTRACTOR_CODE`；本地缺省仍用本地布局，远端缺少文件仍失败，不跳过测试。后续测试输出另存`unit_tests_v2.json`，不把第一次记录改成成功。

另有独立只读审查发现D3前需要加强freeze解锁：原verify_freeze只核bank/split/model/scenes，未核冻结代码和seed。该问题在新GPU开发之前修复并增加拒绝源码/seed漂移测试，属于协议修复，不改候选公式/参数/旧P2core。锁定验证尚未被读取，修复不混入已运行的开发或正式预测。
