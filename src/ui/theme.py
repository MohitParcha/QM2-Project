"""Theme system (Light and Dark modes) for the RouteCore CVRP Streamlit application."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemePalette:
    """Consistent semantic color tokens for Light and Dark UI themes."""

    name: str
    is_dark: bool
    bg: str
    surface: str
    surface_subtle: str
    text_primary: str
    text_secondary: str
    accent: str
    accent_hover: str
    accent_text: str
    border: str
    success_bg: str
    success_text: str
    success_border: str
    warn_bg: str
    warn_text: str
    warn_border: str
    error_bg: str
    error_text: str
    error_border: str
    map_muted_node: str
    depot_fill: str
    depot_ring: str
    plotly_template: str


LIGHT_THEME = ThemePalette(
    name="light",
    is_dark=False,
    bg="#F7F8FA",
    surface="#FFFFFF",
    surface_subtle="#F1F5F9",
    text_primary="#172033",
    text_secondary="#667085",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    accent_text="#FFFFFF",
    border="#E5E7EB",
    success_bg="#ECFDF5",
    success_text="#065F46",
    success_border="#A7F3D0",
    warn_bg="#FFFBEB",
    warn_text="#92400E",
    warn_border="#FDE68A",
    error_bg="#FEF2F2",
    error_text="#991B1B",
    error_border="#FECACA",
    map_muted_node="#CBD5E1",
    depot_fill="#172033",
    depot_ring="#2563EB",
    plotly_template="plotly_white",
)

DARK_THEME = ThemePalette(
    name="dark",
    is_dark=True,
    bg="#111827",
    surface="#1F2937",
    surface_subtle="#273244",
    text_primary="#F9FAFB",
    text_secondary="#9CA3AF",
    accent="#60A5FA",
    accent_hover="#3B82F6",
    accent_text="#0F172A",
    border="#374151",
    success_bg="#064E3B",
    success_text="#A7F3D0",
    success_border="#065F46",
    warn_bg="#78350F",
    warn_text="#FDE68A",
    warn_border="#92400E",
    error_bg="#7F1D1D",
    error_text="#FECACA",
    error_border="#991B1B",
    map_muted_node="#475569",
    depot_fill="#F9FAFB",
    depot_ring="#60A5FA",
    plotly_template="plotly_dark",
)


def get_theme_palette(theme_name: str) -> ThemePalette:
    """Return ThemePalette for 'light' or 'dark'."""
    return DARK_THEME if theme_name == "dark" else LIGHT_THEME


def build_theme_css(p: ThemePalette) -> str:
    """Generate clean, comprehensive CSS for Streamlit elements in Light or Dark mode."""
    shadow = "0 1px 2px rgba(0, 0, 0, 0.25)" if p.is_dark else "0 1px 2px rgba(15, 23, 42, 0.05)"
    color_scheme = "dark" if p.is_dark else "light"

    return f"""
    <style>
    :root {{
        color-scheme: {color_scheme};
        --rc-bg: {p.bg};
        --rc-surface: {p.surface};
        --rc-subtle: {p.surface_subtle};
        --rc-text: {p.text_primary};
        --rc-muted: {p.text_secondary};
        --rc-accent: {p.accent};
        --rc-border: {p.border};
        /* Glide Data Grid tokens for st.dataframe */
        --gdg-bg-cell: {p.surface};
        --gdg-bg-cell-medium: {p.surface_subtle};
        --gdg-bg-header: {p.surface_subtle};
        --gdg-bg-header-has-focus: {p.surface_subtle};
        --gdg-bg-header-hovered: {p.border};
        --gdg-text-dark: {p.text_primary};
        --gdg-text-medium: {p.text_secondary};
        --gdg-text-light: {p.text_secondary};
        --gdg-text-header: {p.text_primary};
        --gdg-border-color: {p.border};
        --gdg-accent-color: {p.accent};
    }}

    /* Core app canvas and typography */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: {p.bg} !important;
        color: {p.text_primary} !important;
    }}

    header[data-testid="stHeader"] {{
        background-color: {p.bg} !important;
        border-bottom: 1px solid {p.border};
    }}

    header[data-testid="stHeader"] * {{
        color: {p.text_primary} !important;
    }}

    .block-container {{
        max-width: 1280px;
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
    }}

    /* Typography */
    h1, h2, h3, h4, h5, h6, p, li, label, span, div {{
        color: {p.text_primary};
    }}

    .rc-muted, [data-testid="stCaptionContainer"], .stCaption {{
        color: {p.text_secondary} !important;
    }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background-color: {p.surface} !important;
        border-right: 1px solid {p.border} !important;
    }}

    section[data-testid="stSidebar"] * {{
        color: {p.text_primary};
    }}

    /* Minimalist Top Header Bar */
    .rc-topbar {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 0.9rem 1.2rem;
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: 10px;
        box-shadow: {shadow};
        margin-bottom: 0.9rem;
    }}

    .rc-brand-title {{
        font-size: 1.2rem;
        font-weight: 700;
        color: {p.text_primary};
        letter-spacing: -0.015em;
        margin: 0;
        line-height: 1.25;
    }}

    .rc-brand-sub {{
        font-size: 0.84rem;
        color: {p.text_secondary};
        margin: 0.15rem 0 0 0;
    }}

    .rc-dataset-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: {p.surface_subtle};
        color: {p.text_primary};
        border: 1px solid {p.border};
    }}

    /* Metric strip (clean restrained surface, no heavy cards) */
    .rc-metric-box {{
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        box-shadow: {shadow};
    }}

    .rc-metric-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {p.text_secondary};
        margin-bottom: 0.2rem;
    }}

    .rc-metric-val {{
        font-size: 1.25rem;
        font-weight: 700;
        color: {p.text_primary};
        line-height: 1.2;
    }}

    .rc-metric-sub {{
        font-size: 0.76rem;
        color: {p.text_secondary};
        margin-top: 0.18rem;
    }}

    /* Restrained surface containers & forms */
    [data-testid="stForm"], [data-testid="stExpander"] {{
        background-color: {p.surface} !important;
        border: 1px solid {p.border} !important;
        border-radius: 8px !important;
    }}

    /* Status pills */
    .rc-pill-ok {{
        display: inline-block;
        background: {p.success_bg};
        color: {p.success_text};
        border: 1px solid {p.success_border};
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }}

    .rc-pill-warn {{
        display: inline-block;
        background: {p.warn_bg};
        color: {p.warn_text};
        border: 1px solid {p.warn_border};
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }}

    .rc-pill-err {{
        display: inline-block;
        background: {p.error_bg};
        color: {p.error_text};
        border: 1px solid {p.error_border};
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }}

    .rc-notice {{
        background: {p.surface};
        border: 1px solid {p.border};
        border-left: 3px solid {p.accent};
        border-radius: 6px;
        padding: 0.7rem 0.95rem;
        font-size: 0.88rem;
        color: {p.text_primary};
        margin-bottom: 0.9rem;
    }}

    /* Buttons */
    button[kind="primary"], [data-testid="baseButton-primary"] {{
        background-color: {p.accent} !important;
        color: {p.accent_text} !important;
        border: 1px solid {p.accent} !important;
        font-weight: 600 !important;
        border-radius: 7px !important;
    }}

    button[kind="primary"]:hover, [data-testid="baseButton-primary"]:hover {{
        background-color: {p.accent_hover} !important;
        border-color: {p.accent_hover} !important;
    }}

    button[kind="primary"] *, [data-testid="baseButton-primary"] * {{
        color: {p.accent_text} !important;
    }}

    button[kind="secondary"], [data-testid="baseButton-secondary"],
    [data-testid="stDownloadButton"] button {{
        background-color: {p.surface} !important;
        color: {p.text_primary} !important;
        border: 1px solid {p.border} !important;
        border-radius: 7px !important;
        font-weight: 500 !important;
    }}

    button[kind="secondary"]:hover, [data-testid="baseButton-secondary"]:hover,
    [data-testid="stDownloadButton"] button:hover {{
        background-color: {p.surface_subtle} !important;
        border-color: {p.accent} !important;
    }}

    /* Segmented control / Horizontal Radio Navigation */
    div[data-testid="stRadio"] > div[role="radiogroup"] {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: 9px;
        padding: 0.3rem;
    }}

    div[data-testid="stRadio"] > div[role="radiogroup"] > label {{
        background: transparent !important;
        padding: 0.4rem 0.85rem !important;
        border-radius: 6px !important;
        margin: 0 !important;
        cursor: pointer;
        transition: background-color 0.15s ease;
    }}

    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {{
        background: {p.surface_subtle} !important;
    }}

    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {{
        display: none !important;
    }}

    div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"],
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {{
        background: {p.accent} !important;
    }}

    div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"] *,
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) * {{
        color: {p.accent_text} !important;
        font-weight: 600 !important;
    }}

    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {{
        color: {p.text_secondary};
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        margin: 0 !important;
    }}

    /* File uploader */
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {p.surface} !important;
        border: 1px dashed {p.border} !important;
        border-radius: 8px !important;
    }}

    [data-testid="stFileUploaderDropzone"] * {{
        color: {p.text_primary} !important;
    }}

    [data-testid="stFileUploaderDropzone"] small {{
        color: {p.text_secondary} !important;
    }}

    /* Inputs, selects, dropdown menus */
    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    textarea {{
        background-color: {p.surface} !important;
        border-color: {p.border} !important;
        color: {p.text_primary} !important;
    }}

    div[data-baseweb="input"] input,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] span {{
        color: {p.text_primary} !important;
    }}

    div[data-baseweb="popover"], ul[role="listbox"], ul[role="listbox"] li {{
        background-color: {p.surface} !important;
        color: {p.text_primary} !important;
        border-color: {p.border} !important;
    }}

    ul[role="listbox"] li:hover {{
        background-color: {p.surface_subtle} !important;
    }}

    /* Multiselect tags */
    span[data-baseweb="tag"] {{
        background-color: {p.surface_subtle} !important;
        color: {p.text_primary} !important;
        border: 1px solid {p.border} !important;
    }}

    /* Clean themed HTML table fallback / summary tables */
    table.rc-table {{
        width: 100%;
        border-collapse: collapse;
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: 8px;
        overflow: hidden;
        font-size: 0.87rem;
    }}

    table.rc-table th {{
        background: {p.surface_subtle};
        color: {p.text_secondary};
        font-weight: 600;
        text-align: left;
        padding: 0.55rem 0.8rem;
        border-bottom: 1px solid {p.border};
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }}

    table.rc-table td {{
        padding: 0.55rem 0.8rem;
        color: {p.text_primary};
        border-bottom: 1px solid {p.border};
    }}

    table.rc-table tr:last-child td {{
        border-bottom: none;
    }}

    /* Status / Alert containers */
    [data-testid="stAlert"] {{
        background-color: {p.surface} !important;
        border: 1px solid {p.border} !important;
        color: {p.text_primary} !important;
    }}

    /* Dividers */
    hr {{
        border-color: {p.border} !important;
    }}

    /* Responsive adjustments for smaller screens */
    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }}
        .rc-topbar {{
            padding: 0.75rem 0.9rem;
        }}
        .rc-metric-val {{
            font-size: 1.1rem;
        }}
    }}
    </style>
    """
