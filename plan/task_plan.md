# S4 工作状态

用户授权S4限定验收已完成；暂停等待审核，不启动完整实验。

- [x] 检查真实入口、CARLA0.9.13与HJR/PlanT资产并核验复制前后哈希
- [x] 最小修复三个CLI配置参数类型；新增4项测试，共52项通过
- [x] Town02/Expert：Baseline、三个legacy、paper Band core均完成短训练/加载评价
- [x] Town05/PlanT：组合策略完成相同闭环
- [x] 保留两次服务初始化失败与成功重试记录
- [x] 六份事件文件无非有限标量；原算法/配置未变，测试服务已清理
- [x] 交付s4_report.md及plan/s4证据
- [ ] 用户审核后续工作；未启动完整论文实验或PCPO修正

以下保留S3完成记录：

- [x] 新增共享FPPOBoundary训练流程及四个薄类
- [x] 注册三种legacy与paper Band core，保留原Baseline
- [x] S1golden完整单步对照
- [x] 三策略多个课程轮次、连续两次更新对照loss/ratio/GAE/梯度/参数/Adam状态
- [x] 关闭新增机制时与Baseline完整更新一致
- [x] 四策略checkpoint临时目录往返，HJR无梯度/更新
- [x] 共48项测试通过，0失败/错误/跳过
- [x] 旧项目41395文件元数据无变化，既有算法及fixtures未变
- [x] 更新说明与S3报告
- [x] 用户审核S3并授权S4

S3阶段没有CARLA运行；S4运行证据另见s4_report.md。设备工具与checkpoint格式仍未重构。
