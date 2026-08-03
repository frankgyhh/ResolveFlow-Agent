import streamlit as st

LIGHT_THEME_CSS = """
<style>
:root {
    --rf-bg: #ffffff;
    --rf-sidebar: #f7f7f8;
    --rf-surface: #ffffff;
    --rf-surface-soft: #f4f4f5;
    --rf-surface-blue: #eff6ff;
    --rf-text: #18181b;
    --rf-muted: #71717a;
    --rf-border: #e4e4e7;
    --rf-border-strong: #d4d4d8;
    --rf-primary: #2563eb;
    --rf-primary-hover: #1d4ed8;
    --rf-success: #16a34a;
    --rf-warning: #d97706;
    --rf-danger: #dc2626;
    --rf-radius-sm: 10px;
    --rf-radius: 14px;
    --rf-radius-lg: 20px;
    --rf-shadow-sm: 0 1px 2px rgba(24, 24, 27, 0.04);
    --rf-shadow: 0 12px 32px rgba(24, 24, 27, 0.08);
}

html, body, [class*="css"] {
    font-family: Inter, "SF Pro Text", "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
}

.stApp {
    background: var(--rf-bg);
    color: var(--rf-text);
}

[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.86);
    backdrop-filter: blur(16px);
    border-bottom: 1px solid rgba(228, 228, 231, 0.75);
}

[data-testid="stStatusWidget"],
[data-testid="stToolbar"] {
    visibility: hidden;
    height: 0;
}

[data-testid="stAppViewContainer"] > .main .block-container {
    max-width: 1080px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

[data-testid="stSidebar"] {
    background: var(--rf-sidebar);
    border-right: 1px solid var(--rf-border);
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 1.15rem 0.9rem 1rem;
}

[data-testid="stSidebar"] hr {
    border-color: var(--rf-border);
    margin: 1rem 0;
}

.rf-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.2rem 0.25rem 1rem;
}

.rf-brand-mark {
    display: grid;
    place-items: center;
    width: 34px;
    height: 34px;
    color: white;
    background: #18181b;
    border-radius: 11px;
    font-size: 16px;
    font-weight: 750;
    box-shadow: var(--rf-shadow-sm);
}

.rf-brand-name {
    color: var(--rf-text);
    font-size: 1rem;
    font-weight: 720;
    letter-spacing: -0.02em;
}

.rf-brand-subtitle {
    color: var(--rf-muted);
    font-size: 0.72rem;
    margin-top: 1px;
}

.rf-section-label {
    color: #a1a1aa;
    font-size: 0.7rem;
    font-weight: 650;
    letter-spacing: 0.08em;
    margin: 1.1rem 0.35rem 0.45rem;
    text-transform: uppercase;
}

.stButton > button,
.stDownloadButton > button {
    min-height: 2.55rem;
    border: 1px solid var(--rf-border);
    border-radius: var(--rf-radius-sm);
    background: var(--rf-surface);
    color: var(--rf-text);
    font-weight: 560;
    box-shadow: var(--rf-shadow-sm);
    transition: all 140ms ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: var(--rf-border-strong);
    background: var(--rf-surface-soft);
    color: var(--rf-text);
    transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
    border-color: var(--rf-primary);
    background: var(--rf-primary);
    color: #ffffff;
}

.stButton > button[kind="primary"]:hover {
    border-color: var(--rf-primary-hover);
    background: var(--rf-primary-hover);
    color: #ffffff;
}

[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    border-color: transparent;
    background: transparent;
    box-shadow: none;
}

[data-testid="stSidebar"] .stButton > button:hover {
    background: #ececee;
    transform: none;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    border-color: transparent;
    background: #e9e9eb;
    color: var(--rf-text);
}

[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    border-color: transparent;
    background: #e4e4e7;
    color: var(--rf-text);
}

.rf-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1.5rem;
}

.rf-topbar-eyebrow {
    color: var(--rf-muted);
    font-size: 0.76rem;
    font-weight: 620;
    margin-bottom: 0.15rem;
}

.rf-topbar-title {
    color: var(--rf-text);
    font-size: 1.15rem;
    font-weight: 720;
    letter-spacing: -0.025em;
}

.rf-online {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.4rem 0.7rem;
    border: 1px solid #dcfce7;
    border-radius: 999px;
    background: #f0fdf4;
    color: #15803d;
    font-size: 0.75rem;
    font-weight: 620;
}

.rf-online-dot {
    width: 7px;
    height: 7px;
    background: #22c55e;
    border-radius: 999px;
    box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.13);
}

.rf-hero {
    max-width: 760px;
    margin: 8vh auto 1.7rem;
    text-align: center;
}

.rf-hero-mark {
    display: grid;
    place-items: center;
    width: 48px;
    height: 48px;
    margin: 0 auto 1rem;
    border: 1px solid var(--rf-border);
    border-radius: 16px;
    background: var(--rf-surface);
    color: var(--rf-primary);
    font-size: 1.25rem;
    font-weight: 760;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.09);
}

.rf-hero h1 {
    margin: 0;
    color: var(--rf-text);
    font-size: clamp(1.65rem, 3vw, 2.15rem);
    font-weight: 690;
    letter-spacing: -0.045em;
}

.rf-hero p {
    max-width: 590px;
    margin: 0.75rem auto 0;
    color: var(--rf-muted);
    font-size: 0.96rem;
    line-height: 1.7;
}

.rf-suggestion-label {
    margin: 1.2rem 0 0.45rem;
    color: #a1a1aa;
    font-size: 0.72rem;
    text-align: center;
}

[data-testid="stChatMessage"] {
    max-width: 860px;
    margin: 0.25rem auto;
    padding: 0.9rem 0.2rem;
    border: 0;
    background: transparent;
}

[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
    color: var(--rf-text);
    font-size: 0.96rem;
    line-height: 1.72;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    width: fit-content;
    max-width: min(76%, 720px);
    margin-right: max(0px, calc((100% - 860px) / 2));
    padding: 0.72rem 1rem;
    border-radius: 18px 18px 5px 18px;
    background: var(--rf-surface-soft);
}

[data-testid="stChatMessageAvatarUser"] {
    display: none;
}

[data-testid="stChatMessageAvatarAssistant"] {
    border: 1px solid var(--rf-border);
    background: var(--rf-surface);
    color: var(--rf-primary);
}

[data-testid="stChatInput"] {
    max-width: 860px;
    margin: 0 auto 0.65rem;
    border: 1px solid var(--rf-border-strong);
    border-radius: 22px;
    background: #f7f7f8;
    box-shadow: 0 10px 30px rgba(24, 24, 27, 0.08);
    overflow: hidden;
}

[data-testid="stChatInput"] textarea {
    min-height: 3rem;
    color: var(--rf-text);
}

[data-testid="stChatInput"] button {
    color: var(--rf-primary);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--rf-border) !important;
    border-radius: var(--rf-radius) !important;
    background: var(--rf-surface);
    box-shadow: var(--rf-shadow-sm);
}

[data-testid="stExpander"] {
    border: 1px solid var(--rf-border);
    border-radius: var(--rf-radius);
    background: var(--rf-surface);
    box-shadow: var(--rf-shadow-sm);
    overflow: hidden;
}

[data-testid="stMetric"] {
    min-height: 116px;
    padding: 1rem 1.05rem;
    border: 1px solid var(--rf-border);
    border-radius: var(--rf-radius);
    background: var(--rf-surface);
    box-shadow: var(--rf-shadow-sm);
}

[data-testid="stMetricLabel"] {
    color: var(--rf-muted);
}

[data-testid="stMetricValue"] {
    color: var(--rf-text);
    font-weight: 690;
    letter-spacing: -0.04em;
}

[data-baseweb="select"] > div,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    border-color: var(--rf-border) !important;
    border-radius: var(--rf-radius-sm) !important;
    background: #fafafa !important;
}

[role="dialog"] > div {
    border: 1px solid var(--rf-border);
    border-radius: var(--rf-radius-lg);
    background: var(--rf-surface);
    box-shadow: var(--rf-shadow);
}

.rf-ticket-card {
    margin: 0.4rem 0 0.65rem;
    padding: 0.85rem;
    border: 1px solid var(--rf-border);
    border-radius: var(--rf-radius);
    background: var(--rf-surface);
}

.rf-ticket-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
}

.rf-ticket-id {
    color: var(--rf-muted);
    font-family: "SFMono-Regular", Consolas, monospace;
    font-size: 0.68rem;
}

.rf-ticket-title {
    margin: 0.35rem 0 0.55rem;
    color: var(--rf-text);
    font-size: 0.86rem;
    font-weight: 650;
    line-height: 1.4;
}

.rf-ticket-meta {
    color: var(--rf-muted);
    font-size: 0.72rem;
    line-height: 1.6;
}

.rf-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.24rem 0.52rem;
    border-radius: 999px;
    background: #f4f4f5;
    color: #52525b;
    font-size: 0.68rem;
    font-weight: 650;
}

.rf-badge--success { background: #f0fdf4; color: #15803d; }
.rf-badge--warning { background: #fffbeb; color: #b45309; }
.rf-badge--danger { background: #fef2f2; color: #b91c1c; }
.rf-badge--info { background: #eff6ff; color: #1d4ed8; }

.rf-approval-head {
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
    padding: 0.2rem 0 0.75rem;
}

.rf-approval-icon {
    display: grid;
    place-items: center;
    flex: 0 0 38px;
    width: 38px;
    height: 38px;
    border-radius: 12px;
    background: #fef2f2;
    color: var(--rf-danger);
    font-size: 1rem;
    font-weight: 750;
}

.rf-approval-title {
    color: var(--rf-text);
    font-size: 1rem;
    font-weight: 680;
}

.rf-approval-copy {
    margin-top: 0.18rem;
    color: var(--rf-muted);
    font-size: 0.8rem;
    line-height: 1.5;
}

.rf-workspace-head {
    margin: 0 0 1.25rem;
}

.rf-workspace-head h1 {
    margin: 0;
    color: var(--rf-text);
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.04em;
}

.rf-workspace-head p {
    margin: 0.4rem 0 0;
    color: var(--rf-muted);
    font-size: 0.9rem;
}

.rf-team-row {
    display: grid;
    grid-template-columns: minmax(130px, 1fr) 3fr auto;
    align-items: center;
    gap: 0.8rem;
    padding: 0.72rem 0;
    border-bottom: 1px solid #f0f0f1;
    font-size: 0.8rem;
}

.rf-progress {
    height: 6px;
    border-radius: 999px;
    background: #ececee;
    overflow: hidden;
}

.rf-progress > span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: var(--rf-primary);
}

.rf-queue-card {
    margin-bottom: 0.8rem;
    padding: 1rem 1.05rem;
    border: 1px solid var(--rf-border);
    border-radius: var(--rf-radius);
    background: var(--rf-surface);
    box-shadow: var(--rf-shadow-sm);
}

.rf-queue-title {
    margin: 0.45rem 0 0.35rem;
    color: var(--rf-text);
    font-size: 0.96rem;
    font-weight: 650;
}

.rf-empty {
    padding: 2.5rem 1rem;
    border: 1px dashed var(--rf-border-strong);
    border-radius: var(--rf-radius);
    color: var(--rf-muted);
    text-align: center;
}

a {
    color: var(--rf-primary);
    text-decoration: none;
}

a:hover { color: var(--rf-primary-hover); }

@media (max-width: 760px) {
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding: 1rem 1rem 6.5rem;
    }

    .rf-topbar { margin-bottom: 0.8rem; }
    .rf-topbar-eyebrow { display: none; }
    .rf-hero { margin-top: 4vh; }
    .rf-hero p { font-size: 0.88rem; }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        max-width: 88%;
        margin-right: 0;
    }

    .rf-team-row { grid-template-columns: 1fr auto; }
    .rf-team-row .rf-progress { display: none; }
}
</style>
"""


def apply_theme() -> None:
    st.html(LIGHT_THEME_CSS)
