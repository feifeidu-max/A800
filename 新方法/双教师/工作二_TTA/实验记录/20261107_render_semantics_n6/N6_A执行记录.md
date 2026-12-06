# N6-A固定单视图渲染执行记录

2026-11-07。真实CPU4运行0.869907秒，geometry_preflight_passed=true，无GPU/模型/GT/p0。固定scene0392_00、00000采集位姿、自定义640×480内参，所有237895原点参加投影。

- 近裁等条件合法137017点，投影中心在虚拟画幅内45972点。
- 有效像素173507/307200，56.4801%；孔洞43.5199%。
- 唯一可见原点32845/237895，13.8065%；多个splat像素不当作独立观测。
- 深度范围0.58705–3.42509m，中位1.85932m。
- RGB-owner逐位相等、owner-depth一致、3×3重投影足迹、无效字段、独立minimum.at参考与主排序zbuffer逐像素一致，全部通过。
- 本地/服务器9项合成测试分别0.878/0.361秒通过；固定核心/调度静态审查无阻塞。

主线程只观察一次[固定渲染图](render/render.png)：虽然黑色孔洞明显，仍能辨认床、椅子等室内结构与大致空间布局；该输入尚有进行一次固定语义信息探针的可读性。此为适用性观察，不是语义准确率，也不证明所有可见面真实无遮挡。没有挑选其他相机、调视角、补洞或重新渲染。

[manifest](render/manifest.json)保留原producer的readability_status=not_assessed，不回改原产物；本记录补充协调者观察。几何通过仅允许N6-B前置，不表示分割结果有效。隐藏的205050个原点没有本视图的新语义证据。

产物SHA：render.png `e7bba9f18ef8cc5a7881f25c6c4227998da124c5087dfabc2c0f7ba7139925c7`；render_arrays.npz `4acac1df5e85b0ae63e4a35d60242ebb208caaeb37ff91a72a3c96b1e7857383`；camera.json `f89b726ff32e0f28e8d1317914d8b9fc9a2d3bfa6ae31c5c51ba7baa0b8ea015`。

独立saved-output核验已通过：CPU4，0.839255秒，65检查。从原coord/color及固定pose独立计算413205个足迹候选，经两遍minimum.at核全部307200像素；深度/原ID/RGB/覆盖/分位数全部一致。7保存文件两端SHA及8输入前后SHA通过；未import renderer、未读GT/p0、未重绘或再次视觉审查。

[verify_render.py](../../render_semantics/verify_render.py) SHA `5e513875a535f6b43cc71dc6e3d2e9825cccb3b64da687c1339553b494585ae7`；[核验JSON](render_verification_v1.json) SHA `4e2e0afc9e4cdea560d79780581c0e50bc141948cd62432401f6a6fe48ba81ff`。结论仍只限本次映射，不外推语义效能。
