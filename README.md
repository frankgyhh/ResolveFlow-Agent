# ResolveFlow Agent

> 智能客服工单诊断与协同处置系统

ResolveFlow Agent 面向客服与服务台场景，使用 LangGraph 编排工单分类、知识检索、业务工具调用、人工审批和结果持久化。系统强调“可执行、可中断、可恢复、可审计”，而不只是知识库问答。

## 系统界面

浅色企业级界面将客户对话与审核工作台按角色分离：客户可查询订单、提交问题并查看审批状态，审核人员在运营队列中处理退款、转派工单和查看团队负载；界面适配桌面端与移动端。

![ResolveFlow 对话中心](media/resolveflow-light-home.png)

![ResolveFlow 工单工作台](media/resolveflow-light-operations.png)

![ResolveFlow 移动端界面](media/resolveflow-light-mobile.png)

## 核心能力

- DeepSeek 结构化分析工单类别、优先级及当前轮意图，并基于已核验事实生成自然回复；模型异常时分别回退到确定性规则和安全模板。
- BGE-M3 同时生成 dense/sparse 向量，Milvus 执行类别过滤和加权 Hybrid Search，返回带 `document_id`、`chunk_id`、分数与原文链接的 Top-K 证据。
- MySQL 保存客户、订单、支付流水、工单、审批、退款、工具执行审计和最终处置结果；退款绑定指定订单和重复支付流水，并按审批号幂等执行。
- 提供按当前 `customer_id` 隔离的订单列表工具，区分订单查询与退款申请意图，业务事实直接来自 MySQL，而不是提示词中的固定订单号。
- 支持复合及多轮意图：首次表达“想退款但不知道订单号”时直接查询本人订单；后续也能结合当前工单理解“编号想不起来”等自然表达，并在按序号选择后恢复原任务；同时支持取消退款或切换到账号、账单等新问题。
- 区分退款政策咨询与资金操作：流程、条件和处理时间问题先通过 RAG 返回人工审核流程与时间边界；只有明确申请退款时才补充订单号并创建审批任务。
- 对话生成只接收工具或 RAG 已核验的事实，模型不得补造订单、金额、政策和处理结果；订单号及关键结论通过程序校验，不合格回复自动降级到安全模板。
- 对能力询问、一般客服知识和超范围问题提供差异化回复；有依据时引用知识链接，无匹配证据时明确能力边界并建议转人工。
- Redis 8 保存 LangGraph checkpoint 与 store，通过 TTL 管理会话状态，支持中断后继续人工审批。
- 按类别和优先级自动分派客服团队并计算 SLA；超时 sweep 会升级至主管团队，全部状态、审批与工具操作写入工单时间线。
- 客户端只显示等待审核状态；审核端通过专用 FastAPI 接口批准或拒绝，后端拒绝申请人审批自己的退款，审批结果作为审计事件而非客户消息保存。
- 提供按状态、团队、优先级及 SLA 超时条件筛选的运营队列、全文搜索、团队负载指标和人工转派审计；FastAPI 提供 Agent API，Streamlit 提供对话与运营管理 Demo。

## 系统结构

```text
用户 / Streamlit
      │
      ▼
FastAPI ── LangGraph 工单生命周期 ── DeepSeek
                  │
        ┌─────────┼─────────┐
        ▼         ▼         ▼
      MySQL     Milvus     Redis 8
   业务与审计   BGE-M3 RAG  状态与记忆
                  │
             etcd + MinIO
```

工作流：

```text
工单接入 → 当前轮意图识别 → 字段补全 / 查询订单 / 取消或切换任务 → Milvus Hybrid RAG → 工具规划 → 风险判断
        → 自动执行 / 人工审批 → Grounded Response → MySQL 回写与审计
```

## 技术栈

Python、FastAPI、Streamlit、LangChain、LangGraph、Pydantic、DeepSeek、MySQL、Milvus、BGE-M3、Redis 8、Docker Compose

## 一键启动

要求：Docker Desktop 使用 Linux/WSL 2 容器，建议为 Milvus Standalone 分配至少 8 GB 内存。

```powershell
Copy-Item .env.example .env
# 在 .env 中填写 DEEPSEEK_API_KEY，并设置随机 AUTH_SECRET
docker compose up --build --detach
docker compose ps
```

首次启动会下载 BGE-M3 权重并保存到 `bge_model_cache` volume，后续启动复用缓存，因此第一次健康检查耗时较长。

启动后访问：

- 客户端：<http://localhost:8501/?agent=resolveflow-agent&user_id=demo-customer&role=customer>
- 审核工作台：<http://localhost:8501/?agent=resolveflow-agent&user_id=demo-reviewer&role=reviewer>
- FastAPI 文档：<http://localhost:8080/docs>
- Milvus WebUI：<http://localhost:9091/webui/>

`demo-customer` 在 MySQL 中包含三笔演示订单，其中 `order-demo-2001` 为重复扣款场景。客户可以直接询问“我有哪些订单”；在退款过程中如果不知道订单号，也可以说“查看我的订单”，Agent 会列出本人订单并接受“第 3 个”这类选择，然后回到原退款任务。LangGraph 在高风险操作前中断，客户页面只显示等待状态；`demo-reviewer` 在独立审核工作台中批准或拒绝，随后工作流从 Redis checkpoint 恢复，并将审批、工具执行、退款和最终证据写入 MySQL。

当前 `role` 参数用于本地 Demo 的界面隔离，专用审批接口会校验审核角色并禁止申请人与审批人相同；公开部署仍应接入 JWT、OIDC 或企业 SSO，由可信身份凭证提供角色，不能依赖 URL 参数。

```powershell
docker compose exec agent_service python scripts/validate_refund_demo.py
```

该命令不调用大模型，会同时验证 FastAPI、Redis、MySQL 与 Milvus。真实 DeepSeek 验收
固定调用两次模型 API：

```powershell
python scripts/validate_deepseek_e2e.py --confirm-api-cost
```

停止服务但保留数据：

```powershell
docker compose stop
```

## 数据库迁移

后端启动时会自动执行 `alembic upgrade head`。当前 Schema 包含 10 张 MySQL 业务及审计表；从旧版
`create_all()` 数据库升级时，系统会在确认原有 8 张表完整后写入基线版本，再新增支付流水、
工单事件表和协同字段，不删除已有数据。
如果检测到残缺的未管理 Schema，服务会拒绝启动，避免对未知结构继续修改。

```powershell
docker compose exec agent_service python -m alembic current
docker compose exec agent_service python -m alembic history
```

协同处置接口：

```text
GET  /resolveflow/threads/{thread_id}/ticket
POST /resolveflow/sla/sweep
GET  /resolveflow/tickets
GET  /resolveflow/operations/overview
POST /resolveflow/tickets/{ticket_id}/reassign
POST /resolveflow/tickets/{ticket_id}/approval
```

新的表结构变化必须生成新的迁移文件，不再通过删除数据库重新建表。

## 本地轻量开发

不启动数据库时，可使用 SQLite checkpoint、JSON 业务数据和本地确定性 Hybrid RAG：

```dotenv
DATABASE_TYPE=sqlite
BUSINESS_BACKEND=json
RAG_BACKEND=local
USE_FAKE_MODEL=true
```

```powershell
uv sync --frozen
uv run pytest -q -p no:cacheprovider
uv run python scripts/evaluate_resolveflow.py
```

离线评测会输出分类、字段抽取 Precision/Recall/F1、检索 Recall@3/MRR、审批安全门、证据引用、工作流成功率及 P50/P95 耗时。可同时生成 JSON 与 Markdown 报告：

```powershell
uv run python scripts/evaluate_resolveflow.py `
  --output artifacts\offline-evaluation.json `
  --markdown-output docs\offline-evaluation-baseline.md
```

涉及 DeepSeek 的对比评测必须额外传入 `--confirm-api-cost`，默认 Baseline 不调用模型 API。

真实 DeepSeek 端到端验证是显式 opt-in，固定调用两次模型 API：

```powershell
uv run python scripts/validate_deepseek_e2e.py --confirm-api-cost
```

## 数据与安全边界

- `MODE=production` 时必须设置 `AUTH_SECRET`，API 使用 Bearer Token。
- `.env` 已被 Git 忽略，不要提交 DeepSeek Key、数据库密码或其他凭据。
- MySQL、Redis 和 Milvus 端口仅绑定 `127.0.0.1`。
- 高风险退款必须经过 LangGraph `interrupt` 人工审批，业务层会再次校验订单归属、审批状态和两笔匹配的支付流水，并将退款绑定到具体重复支付记录。
- 本地角色参数用于展示客户/审核协作流程，不等价于生产级登录鉴权；公网环境必须由可信令牌承载用户和角色。
- 当前自动评测集是合成回归集，仅用于防止功能退化，不能作为真实业务准确率写入简历。

详细设计见 [Schema](docs/resolveflow-schema.md)、[工作流](docs/resolveflow-workflow.md)、[DeepSeek 与 RAG](docs/deepseek-rag.md)、[评测](docs/evaluation.md) 和 [部署](docs/deployment.md)。可直接使用的项目简历描述见 [docs/resume.md](docs/resume.md)。

## 上游来源

本项目基于 MIT License 的 [JoshuaC215/agent-service-toolkit](https://github.com/JoshuaC215/agent-service-toolkit) 二次开发。上游冻结记录见 [docs/resolveflow-baseline.md](docs/resolveflow-baseline.md)，原始说明保存在 [docs/upstream-template-readme.md](docs/upstream-template-readme.md)。

## License

[MIT License](LICENSE)
