# 构库启动器异常与恢复记录

- 237个场景全部提取完成，memory已经原子提交：7280节点、455patch、57类。
- worker最终rc=2，日志末尾为Bash引号EOF。当前本地/远端同名脚本bash -n均通过；故障与运行中覆盖同一启动脚本后Bash继续读取旧偏移一致。该执行管理问题由主会话改动造成，不归因于模型或显存。
- 原始失败状态/log保留，不伪装成成功。独立verify_bank核验产物哈希、注册/shot、逐类上限、开发隔离和模型哈希通过；未重算支持库。
- 修复dispatch_stage：每阶段先bash -n，独占写入jobs/<stage>.launch.sh不可变快照，worker一次读入内容通过stdin交Bash，不再从可能被覆盖的文件继续读命令。
- 按blocking-supervise约定取消继续使用自动stage链，后续由主会话逐个手动启动tests、smoke、dev、test，终态后才接下一阶段。
- 恢复后服务器36项测试通过；smoke在train scene0044_01完成七臂、无GT入预测、原点对齐和模型哈希检查。
