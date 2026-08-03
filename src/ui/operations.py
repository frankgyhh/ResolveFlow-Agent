from html import escape
from typing import Any

import streamlit as st

from client import AgentClientError
from ui.components import status_badge

OPERATIONS_TEAMS = [
    "service-desk",
    "billing-ops",
    "account-support",
    "technical-support",
    "customer-success",
    "incident-response",
    "support-leads",
    "incident-command",
]


def _render_team_workload(teams: list[Any]) -> None:
    if not teams:
        st.html('<div class="rf-empty">当前没有待处理的团队工单</div>')
        return
    maximum = max(team.open_count for team in teams) or 1
    rows = []
    for team in teams:
        width = round(team.open_count / maximum * 100)
        overdue = f" · {team.overdue_count} 超时" if team.overdue_count else ""
        rows.append(
            f"""
            <div class="rf-team-row">
                <strong>{escape(team.assignee_team)}</strong>
                <div class="rf-progress"><span style="width:{width}%"></span></div>
                <span>{team.open_count} 待处理{overdue}</span>
            </div>
            """
        )
    st.html("".join(rows))


def _render_refund_approval(agent_client: Any, reviewer_id: str, ticket: Any) -> None:
    """Render the dedicated human-review controls for a pending refund."""
    updated_at = ticket.updated_at.strftime("%Y-%m-%d %H:%M")
    with st.container(border=True):
        title_col, status_col = st.columns([4, 1])
        title_col.markdown(f"#### {ticket.subject}")
        status_col.markdown(status_badge(str(ticket.status)), unsafe_allow_html=True)
        with st.form(f"refund-approval-form-{ticket.ticket_id}", border=False):
            st.caption(
                f"工单：{ticket.ticket_id} · 客户：{ticket.customer_id or '未知'} · "
                f"订单：{ticket.order_id or '未提供'} · 申请时间：{updated_at}"
            )
            st.info("请核验订单归属、支付流水和退款金额。审批结果将自动同步到客户对话。")
            approval_note = st.text_area(
                "审核备注",
                placeholder="例如：订单归属、重复支付流水和退款金额均已核验。",
            )
            approve_col, reject_col = st.columns(2)
            approved = approve_col.form_submit_button(
                "批准退款",
                type="primary",
                use_container_width=True,
            )
            rejected = reject_col.form_submit_button(
                "拒绝退款",
                use_container_width=True,
            )
        if not (approved or rejected):
            return

        try:
            result = agent_client.decide_ticket_approval(
                ticket.ticket_id,
                approved=approved,
                reviewer_id=reviewer_id,
                note=approval_note.strip() or "人工审核已完成",
            )
        except AgentClientError as exc:
            st.error(f"审批失败：{exc}")
            return

        decision_label = "批准" if approved else "拒绝"
        st.toast(f"退款申请已{decision_label}，结果已同步给客户", icon="✅")
        st.success(result.content)
        st.rerun()


def render_operations_workspace(agent_client: Any, reviewer_id: str) -> None:
    st.html(
        """
        <section class="rf-workspace-head">
            <h1>工单工作台</h1>
            <p>查看团队负载、SLA 风险和待处理队列，并对工单进行人工转派。</p>
        </section>
        """
    )
    try:
        overview = agent_client.get_operations_overview()
    except AgentClientError as exc:
        st.error(f"运营数据加载失败：{exc}")
        return

    metric_open, metric_overdue, metric_approval, metric_teams = st.columns(4)
    metric_open.metric("未完成工单", overview.total_open)
    metric_overdue.metric("SLA 超时", overview.overdue_count)
    try:
        approval_queue = agent_client.list_tickets(status="waiting_approval", limit=20)
        waiting_approval = approval_queue.total
    except AgentClientError as exc:
        approval_queue = None
        waiting_approval = 0
        st.warning(f"待审批列表暂时无法加载：{exc}")
    metric_approval.metric("等待审批", waiting_approval)
    metric_teams.metric("承接团队", len(overview.teams))

    approval_title, approval_refresh = st.columns([5, 1])
    approval_title.markdown("### 待审批退款")
    if approval_refresh.button(
        "刷新",
        icon=":material/refresh:",
        use_container_width=True,
        key="refresh-pending-approvals",
    ):
        st.rerun()
    if approval_queue is None:
        st.html('<div class="rf-empty">暂时无法读取待审批退款，请稍后刷新</div>')
    elif not approval_queue.items:
        st.html('<div class="rf-empty">当前没有等待人工审核的退款申请</div>')
    else:
        st.caption(f"共 {approval_queue.total} 条待审批申请，按最近更新时间排列")
        pending_tickets = sorted(
            approval_queue.items,
            key=lambda ticket: ticket.updated_at,
            reverse=True,
        )
        for ticket in pending_tickets:
            _render_refund_approval(agent_client, reviewer_id, ticket)

    st.markdown("### 团队负载")
    _render_team_workload(overview.teams)

    st.markdown("### 工单队列")
    filter_status, filter_priority, filter_team = st.columns(3)
    with filter_status:
        selected_status = st.selectbox(
            "状态",
            [
                "全部",
                "new",
                "triaged",
                "waiting_customer",
                "waiting_approval",
                "in_progress",
                "resolved",
                "closed",
            ],
            key="operations-status",
        )
    with filter_priority:
        selected_priority = st.selectbox(
            "优先级",
            ["全部", "urgent", "high", "normal", "low"],
            key="operations-priority",
        )
    with filter_team:
        selected_team = st.selectbox(
            "团队",
            ["全部", *OPERATIONS_TEAMS],
            key="operations-team",
        )
    overdue_only = st.checkbox("仅查看 SLA 超时工单", key="operations-overdue")
    search_query = st.text_input(
        "搜索工单",
        placeholder="输入工单号、会话号、客户或问题关键词",
        key="operations-search",
    )

    try:
        queue = agent_client.list_tickets(
            status=None if selected_status == "全部" else selected_status,
            assignee_team=None if selected_team == "全部" else selected_team,
            priority=None if selected_priority == "全部" else selected_priority,
            overdue=True if overdue_only else None,
        )
    except AgentClientError as exc:
        st.error(f"工单队列加载失败：{exc}")
        return

    visible_items = queue.items
    if search_query.strip():
        needle = search_query.strip().lower()
        visible_items = [
            ticket
            for ticket in queue.items
            if needle
            in " ".join(
                filter(
                    None,
                    [
                        ticket.ticket_id,
                        ticket.thread_id,
                        ticket.customer_id,
                        ticket.order_id,
                        ticket.subject,
                    ],
                )
            ).lower()
        ]

    st.caption(
        f"共 {queue.total} 张工单 · 当前显示 {len(visible_items)} 张 · 最多加载 {queue.limit} 张"
    )
    if not visible_items:
        st.html('<div class="rf-empty">当前筛选条件下没有工单</div>')
        return

    for ticket in visible_items:
        due_at = (
            ticket.sla_due_at.strftime("%Y-%m-%d %H:%M")
            if ticket.sla_due_at is not None
            else "未设置"
        )
        st.html(
            f"""
            <article class="rf-queue-card">
                <div class="rf-ticket-row">
                    <span class="rf-ticket-id">{escape(ticket.ticket_id)}</span>
                    {status_badge(str(ticket.status))}
                </div>
                <div class="rf-queue-title">{escape(ticket.subject)}</div>
                <div class="rf-ticket-meta">
                    {escape(ticket.category)} · {escape(ticket.priority)} ·
                    {escape(ticket.assignee_team or "未分派")} · SLA {escape(due_at)}
                </div>
            </article>
            """
        )
        with st.expander("查看并处理工单"):
            if ticket.status == "waiting_approval":
                st.info("该退款申请可在页面上方的“待审批退款”区域处理。")
                st.divider()

            current_team = ticket.assignee_team or OPERATIONS_TEAMS[0]
            team_index = (
                OPERATIONS_TEAMS.index(current_team) if current_team in OPERATIONS_TEAMS else 0
            )
            new_team = st.selectbox(
                "转派到",
                OPERATIONS_TEAMS,
                index=team_index,
                key=f"reassign-team-{ticket.ticket_id}",
            )
            note = st.text_input("转派备注", key=f"reassign-note-{ticket.ticket_id}")
            if st.button(
                "确认转派",
                key=f"reassign-submit-{ticket.ticket_id}",
                disabled=new_team == ticket.assignee_team,
                type="primary",
            ):
                try:
                    agent_client.reassign_ticket(
                        ticket.ticket_id,
                        new_team,
                        reviewer_id,
                        note or None,
                    )
                except AgentClientError as exc:
                    st.error(f"转派失败：{exc}")
                else:
                    st.toast(f"工单已转派至 {new_team}", icon="✅")
                    st.rerun()
