# N3-A第二次冒烟：严格配置适配

2026-11-07，首失败保持在runs/smoke、jobs/smoke与code_smoke_attempt1。当前第二次输出独立runs/smoke_attempt2。

固定差异已由CPU安全读取和独立源码审查核明：checkpoint22键、公开JSON28键，共享字段tuple/list规范化后全部相等；JSON多出的4个dec字段在encoder模式未使用，freeze_encoderFalse/layer_scaleNone等于生效构造默认。仅这六键/固定值准入，未知额外键、共享值/标量类型变化或enc_modeFalse拒绝。

修复版本SHA：
- smoke_sonata.py `dd714623e44d8bd37ff25c4704ad6eb03788b4ca1545aece166fd896ccae9b86`
- test_smoke.py `4f48295c51ff326a89dfd752c7af6f316cd0e1dccdf22289dfb37ce39dbbcb45`

本地10项测试通过0.367秒，服务器10项通过0.160秒；独立增量审查无阻塞。严格权重、原始checkpoint构造、eval、冻结、单forward、原点映射和数据预算未改变。

第二次已手动启动，driver PID2458846，提交时间戳1793986861.3099296，GPU7共享锁，180秒内部/210秒外部预算；只读监督挂起。启动不代表成功，待真实终态与产物核验。
