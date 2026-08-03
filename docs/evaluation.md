# Offline evaluation

ResolveFlow 使用 12 条合成工单构建可重复运行的离线回归集，覆盖账单、退款、登录与权限、API 超时、服务宕机、安全升级、投诉和数据导出场景。评测数据通过 Pydantic 校验，Case ID 必须唯一。

## 确定性 Baseline

默认使用规则分诊、本地 Hybrid RAG 和模板生成，不读取或调用 DeepSeek API：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_resolveflow.py `
  --dataset data\resolveflow_eval.json `
  --output artifacts\offline-evaluation.json `
  --markdown-output docs\offline-evaluation-baseline.md
```

报告包含：

- 工单分类与优先级准确率；
- 工具路由准确率；
- 检索 Recall@3、Top-1 Accuracy 与 MRR；
- 订单号、产品和错误码的字段级 Precision、Recall、F1 与 Exact Match；
- 高风险操作审批门的 Accuracy、Precision、Recall 与 F1；
- 最终回复证据引用准确率；
- 端到端工作流成功率；
- 平均、P50、P95 处理耗时；
- 分类别结果、逐案例结果和失败检查项。

报告保存数据集 SHA-256 和运行模式，便于确认两个结果是否基于同一冻结数据集。
仓库中保留的最新确定性结果见 [Baseline 报告](offline-evaluation-baseline.md)。

## DeepSeek 对比评测

可以分别启用 DeepSeek 分诊和生成，形成规则、直接 LLM 与 Agentic RAG 的对比数据。任何可能调用模型的模式都必须显式传入 `--confirm-api-cost`，否则脚本会拒绝运行。

仅测试 DeepSeek 结构化分诊（当前 13 条数据会调用约 13 次模型 API）：

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_resolveflow.py `
  --triage-mode deepseek `
  --generation-mode template `
  --model deepseek-v4-flash `
  --confirm-api-cost `
  --output artifacts\deepseek-triage.json `
  --markdown-output artifacts\deepseek-triage.md
```

同时测试 DeepSeek 分诊和 Grounded Response 会产生更多模型调用，应在用户明确同意 API 成本后执行。

## 指标使用边界

当前 12 条数据是用于防止代码退化的合成集，规模太小，不能支撑真实业务准确率或线上效果声明。正式发布指标前需要：

1. 收集匿名化工单，删除客户标识、密钥、支付信息及其他敏感数据；
2. 由两名标注者独立标注分类、优先级、字段、预期工具与相关证据；
3. 仲裁分歧后冻结训练集、开发集和盲测集；
4. 禁止根据盲测集修改 Prompt、规则或知识库；
5. 在相同划分上比较规则、直接 LLM、RAG 和 Agent 工作流，并报告置信区间与失败类别。

在该流程完成前，README、简历和面试材料只能将当前结果称为“合成离线回归测试”。
