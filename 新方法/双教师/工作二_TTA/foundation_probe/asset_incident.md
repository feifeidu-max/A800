# Sonata资源获取与静态验收记录

2026-11-07。仅下载公开模型/代码，没有上传项目数据，下载文件未直接执行。

- source commit `18c09ff8d713494f78a8213792262b910977a65d`，源码zip1954345字节，SHA `895f9b9c201f01be610c9adca2ef0b17eb8724b5a411cfb4205d251e42520006`。
- HF revision `df99897472c09f91ba9288da0a034aacffc0b010`。官方API的sonata.pth为434008287字节、LFS SHA `c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50`，原对象记录在`official_model_identity.json`。
- 首次传输提前EOF，实际433931714字节、缺76573，SHA不匹配且ZIP尾目录无效；失败receipt、inspection与原文件完整保留，没有加载。
- HTTP206请求缺失尾部，写入新的副本而非覆盖原件；最终大小与官方SHA一致，ZIP457成员CRC通过。见`../foundation_assets/sonata_model_recovery_v2/receipt.json`。
- 官方config1026字节，SHA `666331ec3c0b55ca8e8011e09fb7eaad52d9b995db00f639bfe7746d699c8923`。
- 已传服务器独立`work2_foundation_20261107/assets/model_v2`，服务器再次sha256sum与上述模型/config值一致。

只读静态审查确认22textfiles与receipt一致、17py均兼容Python3.8语法；没有发现Torch>2.1核心API硬依赖，但实际导入ABI仍待冒烟。官方load按name会走revision main，Torch<2.4还默认普通反序列化，runner必须绕开，固定本地SHA并weights_only加载。model.eval必须显式设置以关闭drop_path；eval中的shuffle_orders仍需固定RNG。

静态依据不替代模型forward。当前正在编写单scene0392_00、GPU7、180秒独立smoke，数据权限/验收条件已固定在N3_A_编码器冒烟协议_20261107.md。不得自行给未执行结果标passed。
