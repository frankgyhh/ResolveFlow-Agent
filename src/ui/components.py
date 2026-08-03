from html import escape
from typing import Any

import streamlit as st

STATUS_STYLES = {
    "resolved": ("已解决", "success"),
    "closed": ("已关闭", "success"),
    "waiting_approval": ("等待审批", "warning"),
    "waiting_customer": ("等待客户", "warning"),
    "in_progress": ("处理中", "info"),
    "triaged": ("已分诊", "info"),
    "new": ("新工单", "info"),
}


def status_badge(status: str) -> str:
    label, style = STATUS_STYLES.get(status, (status, "info"))
    return f'<span class="rf-badge rf-badge--{style}">{escape(label)}</span>'


def render_sidebar_brand() -> None:
    st.html(
        """
        <div class="rf-brand">
            <div class="rf-brand-mark">R</div>
            <div>
                <div class="rf-brand-name">ResolveFlow</div>
                <div class="rf-brand-subtitle">Agent Service Desk</div>
            </div>
        </div>
        """
    )


def render_topbar(title: str, eyebrow: str = "智能客服工单诊断与协同处置") -> None:
    st.html(
        f"""
        <div class="rf-topbar">
            <div>
                <div class="rf-topbar-eyebrow">{escape(eyebrow)}</div>
                <div class="rf-topbar-title">{escape(title)}</div>
            </div>
            <div class="rf-online"><span class="rf-online-dot"></span>Agent 服务正常</div>
        </div>
        """
    )


def render_chat_hero() -> None:
    st.html(
        """
        <section class="rf-hero">
            <div class="rf-hero-mark">R</div>
            <h1>今天需要处理什么问题？</h1>
            <p>描述客户遇到的账号、账单或产品问题。ResolveFlow 会自动分诊、检索知识、调用业务工具，并在高风险操作前请求人工确认。</p>
        </section>
        <div class="rf-suggestion-label">试试这些常见场景</div>
        """
    )


def render_ticket_summary(ticket: Any) -> None:
    team = escape(ticket.assignee_team or "等待分派")
    due_at = (
        ticket.sla_due_at.strftime("%m-%d %H:%M") if ticket.sla_due_at is not None else "未设置"
    )
    st.html(
        f"""
        <div class="rf-ticket-card">
            <div class="rf-ticket-row">
                <span class="rf-ticket-id">{escape(ticket.ticket_id)}</span>
                {status_badge(str(ticket.status))}
            </div>
            <div class="rf-ticket-title">{escape(ticket.subject)}</div>
            <div class="rf-ticket-meta">{team}<br>SLA {escape(due_at)} · L{ticket.escalation_level}</div>
        </div>
        """
    )


def render_approval_header(approval_id: str, *, reviewer: bool = False) -> None:
    if reviewer:
        title = "退款操作等待人工确认"
        copy = "资金操作已暂停。请核验订单、支付流水和退款金额后再继续。"
    else:
        title = "退款申请正在等待审核"
        copy = "审核人员确认订单与支付记录前，系统不会执行任何资金操作。"
    st.html(
        f"""
        <div class="rf-approval-head">
            <div class="rf-approval-icon">!</div>
            <div>
                <div class="rf-approval-title">{escape(title)}</div>
                <div class="rf-approval-copy">{escape(copy)}</div>
                <div class="rf-ticket-id">审批编号 · {escape(approval_id)}</div>
            </div>
        </div>
        """
    )
