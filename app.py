import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from PIL import Image
from detector import FireDetector
from utils import (calculate_ground_sample_distance, calculate_fire_area,
                   extract_exif_gps, compute_ground_footprint,
                   generate_folium_location_map, update_fire_records, get_active_fires)
import streamlit.components.v1 as components
# ================================================================== #
#  SVG ICON LIBRARY — Inline 24×24 icons, red accent color
# ================================================================== #
ICONS = {
    "drone": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 12m-2 0a2 2 0 1 0 4 0a2 2 0 1 0 -4 0"/><path d="M2 6l4 4"/><path d="M18 6l-4 4"/><path d="M2 18l4 -4"/><path d="M18 18l-4 -4"/><circle cx="2" cy="6" r="1.5" fill="#E63946"/><circle cx="22" cy="6" r="1.5" fill="#E63946"/><circle cx="2" cy="18" r="1.5" fill="#E63946"/><circle cx="22" cy="18" r="1.5" fill="#E63946"/><path d="M22 6l-4 4"/><path d="M22 18l-4 -4"/></svg>',
    "flame": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 12c2-2.96 0-7-1-8c0 3.038-1.773 4.741-3 6c-1.226 1.26-2 3.24-2 5a6 6 0 1 0 12 0c0-1.532-1.056-3.94-2-5c-1.786 3-2.791 3-4 2z"/></svg>',
    "satellite": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3.707 6.293l2.586-2.586a1 1 0 0 1 1.414 0l5.586 5.586a1 1 0 0 1 0 1.414l-2.586 2.586a1 1 0 0 1-1.414 0l-5.586-5.586a1 1 0 0 1 0-1.414z"/><path d="M6 10l-3 3"/><path d="M10 6l3-3"/><path d="M12 12l4 4"/><path d="M16 16v3a1 1 0 0 0 1 1h3"/><path d="M17.5 10.5c1.5 1.5 2.5 3.5 2.5 6"/><path d="M20 7.5c2 2 3 5 3 8.5"/></svg>',
    "crosshairs": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="22" y1="12" x2="18" y2="12"/><line x1="6" y1="12" x2="2" y2="12"/><line x1="12" y1="6" x2="12" y2="2"/><line x1="12" y1="22" x2="12" y2="18"/><circle cx="12" cy="12" r="2" fill="#E63946" opacity="0.3"/></svg>',
    "signal": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 20h.01"/><path d="M7 20v-4"/><path d="M12 20v-8"/><path d="M17 20v-12"/><path d="M22 20v-16"/></svg>',
    "gauge": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 15l3.5-5"/><circle cx="12" cy="15" r="1" fill="#E63946"/><path d="M2 15.5a10 10 0 0 1 20 0"/><path d="M7 15.5a5 5 0 0 1 10 0"/></svg>',
    "shield": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/></svg>',
    "cpu": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6" fill="#E63946" opacity="0.2"/><path d="M9 2v2"/><path d="M15 2v2"/><path d="M9 20v2"/><path d="M15 20v2"/><path d="M2 9h2"/><path d="M2 15h2"/><path d="M20 9h2"/><path d="M20 15h2"/></svg>',
    "map_pin": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>',
    "camera": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>',
    "altitude": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 21l4-10 4 10"/><path d="M2 21l5-15 3 7"/><path d="M22 21l-5-15-3 7"/><line x1="2" y1="21" x2="22" y2="21" stroke-opacity="0.3"/></svg>',
    "grid": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="1"/><line x1="3" y1="9" x2="21" y2="9"/><line x1="3" y1="15" x2="21" y2="15"/><line x1="9" y1="3" x2="9" y2="21"/><line x1="15" y1="3" x2="15" y2="21"/></svg>',
    "upload": '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="16 16 12 12 8 16"/><line x1="12" y1="12" x2="12" y2="21"/><path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/></svg>',
    "check_circle": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#4ADE80" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/></svg>',
    "fire_detected": '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 12c2-2.96 0-7-1-8c0 3.038-1.773 4.741-3 6c-1.226 1.26-2 3.24-2 5a6 6 0 1 0 12 0c0-1.532-1.056-3.94-2-5c-1.786 3-2.791 3-4 2z"/></svg>',
    "area": '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="1"/><path d="M3 12h18"/><path d="M12 3v18"/></svg>',
    "objects": '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.29 7 12 12 20.71 7"/><line x1="12" y1="22" x2="12" y2="12"/></svg>',
    "terminal": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
    "sliders": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
}
def icon(name, size=20):
    """Return an inline SVG icon string."""
    svg = ICONS.get(name, "")
    if size != 20:
        svg = svg.replace('width="20"', f'width="{size}"').replace('height="20"', f'height="{size}"')
    return svg
# ================================================================== #
#  PAGE CONFIG
# ================================================================== #
st.set_page_config(
    page_title="Territory | Wildfire Command",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23E63946'><path d='M12 12c2-2.96 0-7-1-8c0 3.038-1.773 4.741-3 6c-1.226 1.26-2 3.24-2 5a6 6 0 1 0 12 0c0-1.532-1.056-3.94-2-5c-1.786 3-2.791 3-4 2z'/></svg>",
    layout="wide"
)

# ================================================================== #
#  CUSTOM CSS — Dark Scientific Theme
# ================================================================== #
st.markdown("""
<style>
/* ─── CSS VARIABLES ─────────────────────────────── */
:root {
    --accent: #E63946;
    --accent-dim: #E6394640;
    --accent-glow: rgba(230, 57, 70, 0.35);
    --bg-deep: #0A0A0F;
    --bg-card: rgba(18, 18, 26, 0.85);
    --bg-panel: rgba(22, 22, 32, 0.7);
    --border-subtle: rgba(230, 57, 70, 0.15);
    --border-active: rgba(230, 57, 70, 0.4);
    --text-primary: #E0E0E8;
    --text-dim: #8888A0;
    --green: #4ADE80;
}
/* ─── GLOBAL RESETS ─────────────────────────────── */
.stApp {
    background: var(--bg-deep) !important;
}
/* Hide default Streamlit header/footer */
header[data-testid="stHeader"] {
    background: transparent !important;
}
#MainMenu, footer {visibility: hidden;}
/* ─── HUD GRID OVERLAY ─────────────────────────── */
.hud-grid-overlay {
    position: fixed;
    top: 0; left: 0; right: 0; bottom: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        linear-gradient(rgba(230,57,70,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(230,57,70,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
}
/* ─── PULSE ANIMATION ───────────────────────────── */
@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 4px var(--accent-glow); }
    50%      { box-shadow: 0 0 16px var(--accent-glow), 0 0 32px rgba(230,57,70,0.15); }
}
@keyframes dot-pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.5; transform: scale(0.8); }
}
@keyframes fade-in-up {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes glow-border {
    0%, 100% { border-color: var(--border-subtle); }
    50%      { border-color: var(--border-active); }
}
/* ─── GLASS PANEL ───────────────────────────────── */
.glass-panel {
    background: var(--bg-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    animation: fade-in-up 0.6s ease-out;
}
.glass-panel-glow {
    background: var(--bg-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    animation: pulse-glow 3s ease-in-out infinite, fade-in-up 0.6s ease-out;
}
/* ─── SECTION HEADER ────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    font-family: 'JetBrains Mono', 'Fira Code', 'Courier New', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--text-primary);
    margin: 1.5rem 0 0.8rem 0;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border-subtle);
}
.section-header svg {
    flex-shrink: 0;
}
.section-header .label {
    background: linear-gradient(90deg, var(--accent), #ff6b7a);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
/* ─── BRAND HEADER ──────────────────────────────── */
.brand-header {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 1.5rem 0 0.5rem 0;
    animation: fade-in-up 0.5s ease-out;
}
.brand-title {
    font-family: 'JetBrains Mono', 'Fira Code', monospace;
    font-size: 1.8rem;
    font-weight: 900;
    letter-spacing: 3px;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent) 60%, #ff6b7a 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0.3rem 0 0;
    text-transform: uppercase;
}
.brand-subtitle {
    font-family: monospace;
    font-size: 0.7rem;
    letter-spacing: 4px;
    color: var(--text-dim);
    text-transform: uppercase;
    margin-top: 2px;
}
.brand-line {
    width: 60%;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    margin: 0.8rem auto 0.5rem auto;
}
.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(230, 57, 70, 0.12);
    border: 1px solid var(--accent-dim);
    border-radius: 20px;
    padding: 3px 14px;
    font-family: monospace;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 2px;
    color: var(--accent);
    text-transform: uppercase;
    margin-top: 0.5rem;
}
.live-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
    animation: dot-pulse 1.5s ease-in-out infinite;
}
/* ─── METRIC CARDS ──────────────────────────────── */
.metrics-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 1rem 0;
}
.metric-card {
    background: var(--bg-card);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border-subtle);
    border-left: 3px solid var(--accent);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    animation: fade-in-up 0.5s ease-out;
}
.metric-card:hover {
    transform: translateY(-3px);
    border-color: var(--border-active);
    box-shadow: 0 8px 30px rgba(230, 57, 70, 0.12);
}
.metric-card .mc-icon {
    margin-bottom: 6px;
}
.metric-card .mc-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 800;
    color: var(--text-primary);
    line-height: 1.2;
}
.metric-card .mc-value.fire-yes {
    color: var(--accent);
    text-shadow: 0 0 12px var(--accent-glow);
}
.metric-card .mc-value.fire-no {
    color: var(--green);
}
.metric-card .mc-label {
    font-family: monospace;
    font-size: 0.68rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--text-dim);
    margin-top: 4px;
}
/* ─── STATUS INDICATORS ─────────────────────────── */
.status-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
    font-family: monospace;
    font-size: 0.82rem;
    color: var(--text-primary);
    letter-spacing: 0.5px;
}
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.status-dot.green {
    background: var(--green);
    box-shadow: 0 0 8px rgba(74, 222, 128, 0.5);
    animation: dot-pulse 2s ease-in-out infinite;
}
.status-dot.red {
    background: var(--accent);
    box-shadow: 0 0 8px var(--accent-glow);
    animation: dot-pulse 1s ease-in-out infinite;
}
/* ─── INFO PANEL (Drone Metadata) ───────────────── */
.info-panel {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin: 0.8rem 0;
    animation: fade-in-up 0.5s ease-out;
}
.info-panel .info-row {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px 0;
    font-family: monospace;
    font-size: 0.8rem;
    color: var(--text-primary);
}
.info-panel .info-row .info-label {
    color: var(--text-dim);
    min-width: 80px;
}
.info-panel .info-row .info-value {
    color: var(--text-primary);
    font-weight: 600;
}
.info-panel .info-source {
    font-family: monospace;
    font-size: 0.72rem;
    color: var(--text-dim);
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 6px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--border-subtle);
}
/* ─── MAP CONTAINER ─────────────────────────────── */
.map-frame {
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    overflow: hidden;
    animation: glow-border 4s ease-in-out infinite;
}
.map-caption {
    display: flex;
    align-items: center;
    gap: 6px;
    font-family: monospace;
    font-size: 0.78rem;
    color: var(--text-dim);
    margin-top: 8px;
    letter-spacing: 0.5px;
}
/* ─── FOOTER ────────────────────────────────────── */
.footer-bar {
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border-subtle);
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: monospace;
    font-size: 0.7rem;
    color: var(--text-dim);
    letter-spacing: 1px;
}
.footer-version {
    color: var(--accent);
    font-weight: 700;
}
/* ─── UPLOAD ZONE OVERRIDE ──────────────────────── */
[data-testid="stFileUploader"] {
    animation: fade-in-up 0.5s ease-out;
}
[data-testid="stFileUploader"] section {
    border: 1px dashed var(--accent-dim) !important;
    border-radius: 10px !important;
    background: rgba(230, 57, 70, 0.03) !important;
    transition: all 0.3s ease;
}
[data-testid="stFileUploader"] section:hover {
    border-color: var(--accent) !important;
    background: rgba(230, 57, 70, 0.06) !important;
    box-shadow: 0 0 20px rgba(230, 57, 70, 0.08);
}
/* ─── SIDEBAR OVERRIDES ─────────────────────────── */
section[data-testid="stSidebar"] {
    border-right: 1px solid var(--border-subtle) !important;
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: 'JetBrains Mono', monospace !important;
    letter-spacing: 1.5px;
}
/* ─── IMAGE DISPLAY ─────────────────────────────── */
[data-testid="stImage"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--border-subtle);
}
/* ─── WAITING STATE ─────────────────────────────── */
.waiting-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 3rem 2rem;
    text-align: center;
    animation: fade-in-up 0.6s ease-out;
}
.waiting-state .waiting-icon {
    animation: dot-pulse 2s ease-in-out infinite;
    margin-bottom: 1rem;
}
.waiting-state .waiting-text {
    font-family: monospace;
    font-size: 0.85rem;
    color: var(--text-dim);
    letter-spacing: 1px;
}
.waiting-state .waiting-sub {
    font-family: monospace;
    font-size: 0.7rem;
    color: var(--text-dim);
    opacity: 0.6;
    margin-top: 4px;
}
/* ─── STREAMLIT ELEMENT OVERRIDES ───────────────── */
/* Slider track accent */
[data-testid="stSlider"] [role="slider"] {
    background-color: var(--accent) !important;
}
/* Checkbox accent */
[data-testid="stCheckbox"] label span[data-testid="stCheckbox"] {
    border-color: var(--accent) !important;
}
/* Remove extra padding on main */
.block-container {
    padding-top: 1rem !important;
}
/* Responsive metric cards */
@media (max-width: 768px) {
    .metrics-row {
        grid-template-columns: repeat(2, 1fr);
    }
}
</style>
<!-- HUD Grid Overlay -->
<div class="hud-grid-overlay"></div>
""", unsafe_allow_html=True)
# ================================================================== #
#  GOOGLE FONTS — JetBrains Mono for scientific monospace look
# ================================================================== #
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700;800&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)
# ================================================================== #
#  SPLASH SCREEN — Cinematic intro (first load only)
# ================================================================== #
if 'splash_shown' not in st.session_state:
    st.session_state.splash_shown = False
if not st.session_state.splash_shown:
    st.session_state.splash_shown = True
    st.markdown("""
<style>
/* ═══════════════════════════════════════════════════
   SPLASH SCREEN — TERRITORY INTRO ANIMATION
   ═══════════════════════════════════════════════════ */
/* ─── OVERLAY ───────────────────────────────────── */
.splash-overlay {
    position: fixed;
    inset: 0;
    z-index: 100000;
    background: #050508;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    animation: splash-dismiss 0.8s ease-in 6.2s forwards;
}
@keyframes splash-dismiss {
    0%   { opacity: 1; }
    100% { opacity: 0; pointer-events: none; visibility: hidden; display: none; }
}
/* Hide sidebar and header while splash is active */
section[data-testid="stSidebar"], header[data-testid="stHeader"] {
    opacity: 0;
    pointer-events: none;
    animation: reveal-ui 0.5s ease-in 6.2s forwards;
}
@keyframes reveal-ui {
    to { opacity: 1; pointer-events: auto; }
}
/* ─── BACKGROUND GRID ───────────────────────────── */
.splash-grid {
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(230,57,70,0.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(230,57,70,0.06) 1px, transparent 1px);
    background-size: 50px 50px;
    opacity: 0;
    animation: splash-fade-in 1.5s ease-out 0.2s forwards;
}
/* ─── CENTER CONTAINER ──────────────────────────── */
.splash-center {
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: center;
    z-index: 2;
}
/* ─── RADAR RETICLE ─────────────────────────────── */
.radar-container {
    position: relative;
    width: 260px;
    height: 260px;
    margin-bottom: 2rem;
}
.radar-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
}
/* Outer ring draws itself */
.radar-ring-outer {
    cx: 130; cy: 130; r: 120;
    fill: none;
    stroke: #E63946;
    stroke-width: 1.5;
    stroke-dasharray: 754;
    stroke-dashoffset: 754;
    animation: draw-ring 1.5s ease-out 0.3s forwards;
}
/* Inner ring */
.radar-ring-inner {
    cx: 130; cy: 130; r: 70;
    fill: none;
    stroke: rgba(230,57,70,0.4);
    stroke-width: 1;
    stroke-dasharray: 440;
    stroke-dashoffset: 440;
    animation: draw-ring 1.2s ease-out 0.6s forwards;
}
/* Tiny center ring */
.radar-ring-center {
    cx: 130; cy: 130; r: 6;
    fill: none;
    stroke: #E63946;
    stroke-width: 2;
    opacity: 0;
    animation: splash-fade-in 0.3s ease-out 0.8s forwards;
}
.radar-center-dot {
    cx: 130; cy: 130; r: 2;
    fill: #E63946;
    opacity: 0;
    animation: splash-fade-in 0.3s ease-out 1s forwards;
}
@keyframes draw-ring {
    to { stroke-dashoffset: 0; }
}
/* Crosshairs */
.radar-cross-h {
    x1: 0; y1: 130; x2: 260; y2: 130;
    stroke: rgba(230,57,70,0.25);
    stroke-width: 0.8;
    stroke-dasharray: 4 8;
    opacity: 0;
    animation: splash-fade-in 0.5s ease-out 0.5s forwards;
}
.radar-cross-v {
    x1: 130; y1: 0; x2: 130; y2: 260;
    stroke: rgba(230,57,70,0.25);
    stroke-width: 0.8;
    stroke-dasharray: 4 8;
    opacity: 0;
    animation: splash-fade-in 0.5s ease-out 0.5s forwards;
}
/* Corner brackets */
.radar-bracket {
    fill: none;
    stroke: #E63946;
    stroke-width: 2;
    opacity: 0;
    animation: splash-fade-in 0.4s ease-out 0.9s forwards;
}
/* ─── RADAR SWEEP BEAM ──────────────────────────── */
.radar-sweep {
    position: absolute;
    top: 10px; left: 10px;
    width: 240px; height: 240px;
    border-radius: 50%;
    background: conic-gradient(
        from 0deg,
        transparent 0deg,
        rgba(230,57,70,0.25) 15deg,
        rgba(230,57,70,0.08) 40deg,
        transparent 60deg
    );
    opacity: 0;
    animation: splash-fade-in 0.5s ease-out 1.2s forwards,
               radar-rotate 2s linear 1.2s infinite;
}
@keyframes radar-rotate {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
}
/* ─── DETECTION DOTS (fire markers on radar) ───── */
.detect-dot {
    position: absolute;
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #E63946;
    box-shadow: 0 0 12px rgba(230,57,70,0.8), 0 0 24px rgba(230,57,70,0.3);
    opacity: 0;
    transform: scale(0);
}
.detect-dot::after {
    content: '';
    position: absolute;
    inset: -8px;
    border-radius: 50%;
    border: 1px solid rgba(230,57,70,0.5);
    animation: detect-ripple 1.5s ease-out infinite;
}
@keyframes detect-ripple {
    0%   { transform: scale(1); opacity: 0.5; }
    100% { transform: scale(2.5); opacity: 0; }
}
.detect-dot.d1 { top: 25%; left: 58%; animation: detect-pop 0.4s ease-out 2.3s forwards; }
.detect-dot.d2 { top: 52%; left: 32%; animation: detect-pop 0.4s ease-out 2.6s forwards; }
.detect-dot.d3 { top: 38%; left: 68%; animation: detect-pop 0.4s ease-out 2.9s forwards; }
.detect-dot.d4 { top: 60%; left: 55%; animation: detect-pop 0.4s ease-out 3.1s forwards; }
@keyframes detect-pop {
    0%   { opacity: 0; transform: scale(0); }
    60%  { transform: scale(1.6); }
    100% { opacity: 1; transform: scale(1); }
}
/* ─── HORIZONTAL SCAN LINE ──────────────────────── */
.splash-scanline {
    position: absolute;
    left: -60px;
    width: 380px;
    height: 1px;
    background: linear-gradient(90deg, transparent, #E63946, transparent);
    box-shadow: 0 0 15px rgba(230,57,70,0.6);
    opacity: 0;
    animation: splash-scan-sweep 1.5s ease-in-out 1.8s forwards;
}
@keyframes splash-scan-sweep {
    0%   { top: 0; opacity: 0; }
    10%  { opacity: 1; }
    90%  { opacity: 1; }
    100% { top: 260px; opacity: 0; }
}
/* ─── DRONE FLIGHT PATH ─────────────────────────── */
.drone-path {
    fill: none;
    stroke: rgba(230,57,70,0.35);
    stroke-width: 1.5;
    stroke-dasharray: 400;
    stroke-dashoffset: 400;
    animation: draw-path 2s ease-in-out 1.5s forwards;
}
@keyframes draw-path {
    to { stroke-dashoffset: 0; }
}
/* Drone icon moving along path */
.drone-icon-splash {
    position: absolute;
    opacity: 0;
    animation: splash-fade-in 0.3s ease-out 1.5s forwards,
               drone-move 2s ease-in-out 1.5s forwards;
}
@keyframes drone-move {
    0%   { top: 20%; left: 15%; }
    25%  { top: 35%; left: 55%; }
    50%  { top: 55%; left: 70%; }
    75%  { top: 65%; left: 40%; }
    100% { top: 45%; left: 80%; }
}
/* ─── FIRE EMBERS (floating particles) ──────────── */
.ember {
    position: absolute;
    bottom: -10px;
    left: var(--x);
    width: var(--size, 3px);
    height: var(--size, 3px);
    border-radius: 50%;
    background: var(--color, #E63946);
    opacity: 0;
    animation: ember-rise var(--dur, 3s) ease-out var(--delay, 0s) forwards;
    z-index: 1;
}
@keyframes ember-rise {
    0%   { transform: translateY(0) translateX(0) scale(1); opacity: 0; }
    10%  { opacity: 0.9; }
    50%  { opacity: 0.6; }
    100% { transform: translateY(calc(-100vh - 20px)) translateX(var(--drift, 30px)) scale(0.3); opacity: 0; }
}
/* ─── TEXT: SCANNING ────────────────────────────── */
.splash-scan-text {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: rgba(230,57,70,0.7);
    margin-top: 1.5rem;
    overflow: hidden;
    white-space: nowrap;
    clip-path: inset(0 100% 0 0);
    animation: type-text 0.8s steps(22) 1.3s forwards;
    border-right: 2px solid rgba(230,57,70,0.6);
}
@keyframes type-text {
    to { clip-path: inset(0 0 0 0); }
}
/* ─── TEXT: DETECTED ────────────────────────────── */
.splash-detected-text {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #E63946;
    margin-top: 0.5rem;
    opacity: 0;
    text-shadow: 0 0 10px rgba(230,57,70,0.5);
    animation: detected-flash 0.6s ease-out 2.5s forwards;
}
@keyframes detected-flash {
    0%   { opacity: 0; transform: scaleX(0.8); }
    30%  { opacity: 1; text-shadow: 0 0 30px rgba(230,57,70,0.8); }
    100% { opacity: 1; transform: scaleX(1); text-shadow: 0 0 10px rgba(230,57,70,0.4); }
}
/* ─── TITLE: TERRITORY ──────────────────────────── */
.splash-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 3.5rem;
    font-weight: 900;
    letter-spacing: 12px;
    color: #fff;
    margin-top: 1.5rem;
    opacity: 0;
    position: relative;
    animation: title-reveal 0.8s cubic-bezier(0.16, 1, 0.3, 1) 3.5s forwards;
}
.splash-title::after {
    content: '';
    position: absolute;
    bottom: -4px;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, #E63946, transparent);
    transform: scaleX(0);
    animation: line-expand 0.6s ease-out 4s forwards;
}
@keyframes title-reveal {
    0%   { opacity: 0; transform: translateY(20px) scale(0.95); letter-spacing: 30px; filter: blur(4px); }
    60%  { filter: blur(0); }
    100% { opacity: 1; transform: translateY(0) scale(1); letter-spacing: 12px; }
}
@keyframes line-expand {
    to { transform: scaleX(1); }
}
/* ─── SUBTITLE ──────────────────────────────────── */
.splash-subtitle {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 6px;
    text-transform: uppercase;
    color: var(--text-dim, #8888A0);
    margin-top: 0.8rem;
    opacity: 0;
    animation: splash-fade-in 0.5s ease-out 4.2s forwards;
}
/* ─── SYSTEM BOOT LINES ─────────────────────────── */
.splash-boot {
    margin-top: 2rem;
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 4px;
    min-width: 320px;
}
.splash-boot-line {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 1px;
    color: rgba(224,224,232,0.7);
    opacity: 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.splash-boot-line .boot-ok {
    color: #4ADE80;
    font-weight: 700;
}
.splash-boot-line.b1 { animation: splash-fade-in 0.3s ease-out 4.5s forwards; }
.splash-boot-line.b2 { animation: splash-fade-in 0.3s ease-out 4.7s forwards; }
.splash-boot-line.b3 { animation: splash-fade-in 0.3s ease-out 4.9s forwards; }
.splash-boot-line.b4 { animation: splash-fade-in 0.3s ease-out 5.1s forwards; }
/* ─── PROGRESS BAR ──────────────────────────────── */
.splash-progress {
    width: 320px;
    height: 2px;
    background: rgba(230,57,70,0.15);
    border-radius: 1px;
    margin-top: 1.5rem;
    overflow: hidden;
    opacity: 0;
    animation: splash-fade-in 0.3s ease-out 5.3s forwards;
}
.splash-progress-fill {
    height: 100%;
    width: 0;
    background: linear-gradient(90deg, #E63946, #ff6b7a);
    box-shadow: 0 0 8px rgba(230,57,70,0.5);
    animation: progress-fill 0.8s ease-out 5.4s forwards;
}
@keyframes progress-fill {
    to { width: 100%; }
}
/* ─── SHARED KEYFRAMES ──────────────────────────── */
@keyframes splash-fade-in {
    from { opacity: 0; }
    to   { opacity: 1; }
}
</style>

<!-- ══════════════════════════════════════════════════
SPLASH OVERLAY HTML
══════════════════════════════════════════════════ -->
<div class="splash-overlay">
<div class="splash-grid"></div>
<div class="ember" style="--x:8%;  --size:3px; --delay:0.5s; --dur:4s; --drift:-20px; --color:#E63946;"></div>
<div class="ember" style="--x:15%; --size:2px; --delay:1.2s; --dur:3.5s; --drift:15px; --color:#ff6b7a;"></div>
<div class="ember" style="--x:25%; --size:4px; --delay:0.8s; --dur:4.5s; --drift:-30px; --color:#E63946;"></div>
<div class="ember" style="--x:35%; --size:2px; --delay:2.0s; --dur:3s; --drift:25px; --color:#ff8c42;"></div>
<div class="ember" style="--x:42%; --size:3px; --delay:1.5s; --dur:4.2s; --drift:-15px; --color:#E63946;"></div>
<div class="ember" style="--x:55%; --size:2px; --delay:0.3s; --dur:3.8s; --drift:20px; --color:#ff6b7a;"></div>
<div class="ember" style="--x:62%; --size:4px; --delay:1.8s; --dur:4s; --drift:-25px; --color:#E63946;"></div>
<div class="ember" style="--x:70%; --size:2px; --delay:0.9s; --dur:3.2s; --drift:10px; --color:#ff8c42;"></div>
<div class="ember" style="--x:78%; --size:3px; --delay:2.2s; --dur:4.4s; --drift:-18px; --color:#E63946;"></div>
<div class="ember" style="--x:85%; --size:2px; --delay:1.0s; --dur:3.6s; --drift:22px; --color:#ff6b7a;"></div>
<div class="ember" style="--x:92%; --size:3px; --delay:1.7s; --dur:3.9s; --drift:-12px; --color:#E63946;"></div>
<div class="ember" style="--x:50%; --size:5px; --delay:0.6s; --dur:5s; --drift:5px; --color:#E63946;"></div>
<div class="splash-center">
<div class="radar-container">
<svg class="radar-svg" viewBox="0 0 260 260">
<circle class="radar-ring-outer"/>
<circle class="radar-ring-inner"/>
<circle class="radar-ring-center"/>
<circle class="radar-center-dot"/>
<line class="radar-cross-h" x1="0" y1="130" x2="260" y2="130"/>
<line class="radar-cross-v" x1="130" y1="0" x2="130" y2="260"/>
<polyline class="radar-bracket" points="20,50 20,20 50,20"/>
<polyline class="radar-bracket" points="210,20 240,20 240,50"/>
<polyline class="radar-bracket" points="240,210 240,240 210,240"/>
<polyline class="radar-bracket" points="50,240 20,240 20,210"/>
<path class="drone-path" d="M 40,60 Q 100,100 160,80 T 220,140 Q 180,200 130,180"/>
</svg>
<div class="radar-sweep"></div>
<div class="splash-scanline"></div>
<div class="detect-dot d1"></div>
<div class="detect-dot d2"></div>
<div class="detect-dot d3"></div>
<div class="detect-dot d4"></div>
<div class="drone-icon-splash" style="position:absolute; top:20%; left:15%;">
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#E63946" stroke-width="2">
<circle cx="12" cy="12" r="3"/>
<line x1="5" y1="5" x2="9" y2="9"/>
<line x1="19" y1="5" x2="15" y2="9"/>
<line x1="5" y1="19" x2="9" y2="15"/>
<line x1="19" y1="19" x2="15" y2="15"/>
<circle cx="5" cy="5" r="1.5" fill="#E63946"/>
<circle cx="19" cy="5" r="1.5" fill="#E63946"/>
<circle cx="5" cy="19" r="1.5" fill="#E63946"/>
<circle cx="19" cy="19" r="1.5" fill="#E63946"/>
</svg>
</div>
</div>
<div class="splash-scan-text">SCANNING TERRAIN</div>
<div class="splash-detected-text">THERMAL ANOMALY DETECTED</div>
<div class="splash-title">TERRITORY</div>
<div class="splash-subtitle">Wildfire Surveillance Command</div>
<div class="splash-boot">
<div class="splash-boot-line b1">
<span>&gt;</span>
<span>AI MODULE</span>
<span style="color:rgba(255,255,255,0.2)">........</span>
<span class="boot-ok">ONLINE</span>
</div>
<div class="splash-boot-line b2">
<span>&gt;</span>
<span>DRONE LINK</span>
<span style="color:rgba(255,255,255,0.2)">......</span>
<span class="boot-ok">ESTABLISHED</span>
</div>
<div class="splash-boot-line b3">
<span>&gt;</span>
<span>DETECTION ARRAY</span>
<span style="color:rgba(255,255,255,0.2)">..</span>
<span class="boot-ok">ARMED</span>
</div>
<div class="splash-boot-line b4">
<span>&gt;</span>
<span>TELEMETRY</span>
<span style="color:rgba(255,255,255,0.2)">.......</span>
<span class="boot-ok">STREAMING</span>
</div>
</div>
<div class="splash-progress">
<div class="splash-progress-fill"></div>
</div>
</div>
</div>
""", unsafe_allow_html=True)
# ================================================================== #
#  Pre-scan uploaded file for EXIF BEFORE sidebar renders
# ================================================================== #
default_height = 100
default_fov = 80
default_lat = 41.3275
default_lon = 19.8187
has_exif = False
if 'exif_data' not in st.session_state:
    st.session_state.exif_data = None
# ================================================================== #
#  HEADER / BRAND BLOCK
# ================================================================== #
st.markdown(f"""
<div class="brand-header">
    <div>{icon("crosshairs", 36)}</div>
    <div class="brand-title">Territory</div>
    <div class="brand-subtitle">Wildfire Surveillance Command</div>
    <div class="brand-line"></div>
    <div class="live-badge">
        <span class="live-dot"></span>
        System Active
    </div>
</div>
""", unsafe_allow_html=True)

# ================================================================== #
#  SIDEBAR
# ================================================================== #
with st.sidebar:
    # Sidebar brand
    st.markdown(f"""
    <div style="text-align:center; padding: 0.5rem 0 0.8rem 0;">
        <div>{icon("drone", 28)}</div>
        <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; letter-spacing: 2px;
                    color: var(--text-dim); text-transform: uppercase; margin-top: 4px;">
            Drone Telemetry
        </div>
        <div style="width: 40%; height: 1px; background: linear-gradient(90deg, transparent, var(--accent), transparent);
                    margin: 0.5rem auto 0;"></div>
    </div>
    """, unsafe_allow_html=True)

    # Use EXIF-derived defaults if available from a previous run
    exif = st.session_state.exif_data
    if exif:
        default_height = min(max(int(exif.get('altitude', 100) or 100), 10), 500)
        default_lat = exif['lat']
        default_lon = exif['lon']
        has_exif = True
    st.markdown(f"""<div class="section-header">{icon("altitude", 16)} <span class="label">Flight Parameters</span></div>""", unsafe_allow_html=True)
    drone_height = st.slider("Drone Height (m)", min_value=10, max_value=500, value=default_height)
    camera_fov = st.slider("Camera HFOV (deg)", min_value=60, max_value=120, value=default_fov)
    st.markdown(f"""<div class="section-header">{icon("map_pin", 16)} <span class="label">Location</span></div>""", unsafe_allow_html=True)
    if has_exif:
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:6px; font-family:monospace; font-size:0.72rem; color:var(--green); margin-bottom:8px;">
            {icon("satellite", 14).replace('#E63946', '#4ADE80')} Auto-populated from EXIF
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:6px; font-family:monospace; font-size:0.72rem; color:var(--text-dim); margin-bottom:8px;">
            {icon("terminal", 14)} Manual input — upload geotagged image to auto-fill
        </div>
        """, unsafe_allow_html=True)
    lat = st.number_input("Latitude", value=default_lat, format="%.6f")
    lon = st.number_input("Longitude", value=default_lon, format="%.6f")

    st.markdown(f"""<div class="section-header">{icon("sliders", 16)} <span class="label">Detection Settings</span></div>""", unsafe_allow_html=True)
    conf_thresh = st.slider("Confidence Threshold", 0.0, 1.0, 0.25)
    use_heuristic = st.checkbox("Force Heuristic (Calibration)",
                                value=False,
                                help="Override AI with color-based detection")
    # Sidebar footer
    st.markdown("""
    <div style="margin-top: 2rem; padding-top: 1rem; border-top: 1px solid rgba(230,57,70,0.1);
                font-family: monospace; font-size: 0.62rem; color: var(--text-dim); text-align:center; letter-spacing: 1px;">
        TERRITORY v0.5 // CORE PIPELINE
    </div>
    """, unsafe_allow_html=True)
# ================================================================== #
#  Initialise Resources
# ================================================================== #

@st.cache_resource
def load_detector():
    model_path = 'best.pt' if os.path.exists('best.pt') else None
    return FireDetector(model_path=model_path)
detector = load_detector()
# ================================================================== #
#  SECTION 1: Fire Detection
# ================================================================== #
st.markdown(f"""
<div class="section-header">
    {icon("satellite", 18)}
    <span class="label">Fire Detection</span>
</div>
""", unsafe_allow_html=True)
col1, col2 = st.columns([2, 1])
with col1:
    # Sub-section header
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:8px; margin-bottom:0.5rem;">
        {icon("camera", 16)}
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; font-weight:600;
                     letter-spacing:1.5px; text-transform:uppercase; color:var(--text-primary);">
            Live Drone Feed
        </span>
    </div>
    """, unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Drone Snapshot", type=['jpg', 'png', 'jpeg'], label_visibility="collapsed")
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        # --- Extract EXIF GPS ---
        exif_gps = extract_exif_gps(image)
        # If new EXIF data found that differs from stored, update and rerun
        if exif_gps:
            stored = st.session_state.exif_data
            is_new = (stored is None or
                      stored.get('lat') != exif_gps['lat'] or
                      stored.get('lon') != exif_gps['lon'])
            if is_new:
                st.session_state.exif_data = exif_gps
                st.rerun()
            # Use EXIF values
            lat = exif_gps['lat']
            lon = exif_gps['lon']
            if exif_gps.get('altitude'):
                drone_height = min(max(int(exif_gps['altitude']), 10), 500)
        else:
            # Clear stored exif if image has none
            if st.session_state.exif_data is not None:
                st.session_state.exif_data = None
                st.rerun()
        # --- Compute Ground Footprint ---
        footprint = compute_ground_footprint(
            lat, lon, drone_height, camera_fov,
            image.width, image.height
        )
        # Run Detection
        annotated_img, detections, fire_pixels, mode = detector.detect(
            image, conf_threshold=conf_thresh, force_heuristic=use_heuristic
        )

        # Display in glass panel
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.image(annotated_img, caption=f"Analysis Result — {mode}", use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        # Calculate Size
        gsd = calculate_ground_sample_distance(drone_height, camera_fov, image.width)
        fire_area_m2 = calculate_fire_area(fire_pixels, gsd)
        # --- Drone Metadata Info Panel ---
        gps_source_icon = icon("satellite", 14).replace('#E63946', '#4ADE80') if exif_gps else icon("terminal", 14)
        gps_source_label = "EXIF (IMAGE)" if exif_gps else "MANUAL (SIDEBAR)"
        st.markdown(f"""
        <div class="info-panel">
            <div class="info-source">{gps_source_icon} DATA SOURCE: {gps_source_label}</div>
            <div class="info-row">
                {icon("map_pin", 14)}
                <span class="info-label">Position</span>
                <span class="info-value">{lat:.6f}, {lon:.6f}</span>
            </div>
            <div class="info-row">
                {icon("altitude", 14)}
                <span class="info-label">Altitude</span>
                <span class="info-value">{drone_height}m AGL</span>
            </div>
            <div class="info-row">
                {icon("camera", 14)}
                <span class="info-label">FOV</span>
                <span class="info-value">{camera_fov} degrees</span>
            </div>
            <div class="info-row">
                {icon("grid", 14)}
                <span class="info-label">Footprint</span>
                <span class="info-value">{footprint['ground_width_m']:.1f}m x {footprint['ground_height_m']:.1f}m</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        # --- Metrics Row ---
        st.markdown(f"""
        <div class="section-header">
            {icon("gauge", 16)}
            <span class="label">Analysis Report</span>
        </div>
        """, unsafe_allow_html=True)
        fire_detected = bool(detections)
        update_fire_records(lat, lon, fire_detected)
        fire_class = "fire-yes" if fire_detected else "fire-no"
        fire_text = "DETECTED" if fire_detected else "CLEAR"
        st.markdown(f"""
        <div class="metrics-row">
            <div class="metric-card">
                <div class="mc-icon">{ICONS["fire_detected"]}</div>
                <div class="mc-value {fire_class}">{fire_text}</div>
                <div class="mc-label">Fire Status</div>
            </div>
            <div class="metric-card">
                <div class="mc-icon">{ICONS["area"]}</div>
                <div class="mc-value">{fire_area_m2:.2f} m&sup2;</div>
                <div class="mc-label">Est. Fire Area</div>
            </div>
            <div class="metric-card">
                <div class="mc-icon">{ICONS["objects"]}</div>
                <div class="mc-value">{len(detections)}</div>
                <div class="mc-label">Objects Found</div>
            </div>
            <div class="metric-card">
                <div class="mc-icon">{icon("cpu", 28)}</div>
                <div class="mc-value" style="font-size:1.1rem;">{mode}</div>
                <div class="mc-label">AI Engine</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Reset EXIF cache when file is removed
        if st.session_state.exif_data is not None:
            st.session_state.exif_data = None
            st.rerun()
        # Waiting state
        st.markdown(f"""
        <div class="glass-panel">
            <div class="waiting-state">
                <div class="waiting-icon">{icon("upload", 48)}</div>
                <div class="waiting-text">Awaiting Image Stream</div>
                <div class="waiting-sub">Upload a drone snapshot to begin analysis</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
with col2:
    # Geospatial Section
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:8px; margin-bottom:0.5rem;">
        {icon("map_pin", 16)}
        <span style="font-family:'JetBrains Mono',monospace; font-size:0.78rem; font-weight:600;
                     letter-spacing:1.5px; text-transform:uppercase; color:var(--text-primary);">
            Geospatial Data
        </span>
    </div>
    """, unsafe_allow_html=True)
    # Folium map with styled container
    st.markdown('<div class="map-frame">', unsafe_allow_html=True)
    try:
        active_fires = get_active_fires()
        loc_map = generate_folium_location_map(lat, lon, zoom_start=14, active_fires=active_fires)
        loc_html = loc_map._repr_html_()
        components.html(loc_html, height=360, scrolling=False)
    except Exception:
        map_data = pd.DataFrame({'lat': [lat], 'lon': [lon]})
        st.map(map_data, zoom=14)
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="map-caption">
        {icon("crosshairs", 14)}
        <span>{lat:.6f}, {lon:.6f}</span>
    </div>
    """, unsafe_allow_html=True)
    # System Status
    st.markdown(f"""
    <div class="section-header" style="margin-top:1.2rem;">
        {icon("shield", 16)}
        <span class="label">System Status</span>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    <div class="glass-panel" style="padding: 0.8rem 1.2rem;">
        <div class="status-item">
            <span class="status-dot green"></span>
            {icon("drone", 14).replace('#E63946', '#4ADE80')}
            <span>Drone Connected</span>
        </div>
        <div class="status-item">
            <span class="status-dot green"></span>
            {icon("cpu", 14).replace('#E63946', '#4ADE80')}
            <span>AI Module Active</span>
        </div>
        <div class="status-item">
            <span class="status-dot green"></span>
            {icon("signal", 14).replace('#E63946', '#4ADE80')}
            <span>Telemetry Online</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
# ================================================================== #
#  FOOTER
# ================================================================== #
st.markdown(f"""
<div class="footer-bar">
    <div>
        {icon("terminal", 14)}
        <span style="margin-left: 6px;">Project Territory</span>
    </div>
    <div>
        <span class="footer-version">v0.5</span>
        <span style="margin: 0 8px; opacity: 0.3;">|</span>
        <span>Core Detection Pipeline</span>
    </div>
</div>
""", unsafe_allow_html=True)
