# ResolveFlow Agent 简历描述

## 可直接使用版本

### ResolveFlow Agent——智能客服工单诊断与协同处置系统

独立开发｜大模型应用开发｜2026.07–至今

项目描述：面向客服与服务台场景，构建从自然语言诉求、知识检索、业务核验到人工审批和结果回写的闭环工单 Agent，支持多轮信息补全、高风险操作中断恢复、证据引用及全过程审计。

- **状态化工单编排：** 基于 LangGraph 编排意图识别、字段补全、知识检索和工具调用；使用 DeepSeek 区分政策咨询与执行请求并识别多轮意图，通过 `interrupt/resume` 暂停和恢复高风险操作。
- **可追溯 Hybrid RAG：** 使用 BGE-M3 生成 dense/sparse 表示，由 Milvus 完成混合检索、业务类别过滤和 Top-K 重排；统一保存 `document_id`、`chunk_id`、相关度分数与知识链接，使回复可追溯到具体政策依据，并支持 Recall@K、MRR 和证据引用正确性评测。
- **安全业务工具层：** 将客户订单列表、订单核验、支付流水查询和退款执行封装为确定性工具，模型只负责任务规划；退款前校验订单归属、重复支付流水、退款金额和审批状态，通过审批号实现幂等执行，并将审批人、工具参数、结果和证据写入 MySQL 审计时间线。
- **人机协同与角色隔离：** 将客户对话端与审核工作台分离，客户只能查看等待状态，审核人员通过专用接口处理退款；后端禁止申请人自审，审批结果作为事件恢复原始 LangGraph 会话，不再伪装为客户消息，同时支持自动分派、SLA 超时升级和人工转派。
- **服务化与质量保障：** 使用 Redis 保存 checkpoint 与会话 TTL，通过 FastAPI、Streamlit 和 Docker Compose 完成服务化部署；建立覆盖意图分类、RAG 检索、工具调用与审批恢复的自动化测试。

技术栈：Python、FastAPI、Streamlit、LangChain、LangGraph、DeepSeek、Pydantic、MySQL、Alembic、Milvus、BGE-M3、Redis、Docker Compose

## 使用说明

以上描述中的数据库与 RAG 能力应在 Docker 端到端验收通过后再放入正式简历。人工盲测完成前，不填写线上准确率；合成集结果只能描述为“离线回归测试”。
