from __future__ import annotations

from pathlib import Path

import streamlit as st


def inject_custom_css(project_root: Path) -> None:
    css_path = Path(project_root) / "assets" / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def hero_block(title: str, eyebrow: str, description: str, badge: str) -> None:
    st.markdown(
        f"""
        <section class="hero-shell">
            <div class="hero-copy">
                <span class="eyebrow">{eyebrow}</span>
                <h1>{title}</h1>
                <p>{description}</p>
            </div>
            <div class="hero-badge">{badge}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def stat_cards(cards: list[dict[str, str]]) -> None:
    columns = st.columns(len(cards))
    for column, card in zip(columns, cards):
        column.markdown(
            f"""
            <div class="metric-card">
                <span class="metric-label">{card['label']}</span>
                <strong class="metric-value">{card['value']}</strong>
                <span class="metric-caption">{card['caption']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def info_pill(text: str, tone: str = "neutral") -> str:
    return f'<span class="info-pill tone-{tone}">{text}</span>'


def section_heading(title: str, description: str | None = None) -> None:
    if description:
        st.markdown(f"<div class='section-copy'><h3>{title}</h3><p>{description}</p></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='section-copy'><h3>{title}</h3></div>", unsafe_allow_html=True)
