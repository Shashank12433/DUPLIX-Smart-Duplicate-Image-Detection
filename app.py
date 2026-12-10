from pathlib import Path
from itertools import combinations
from io import BytesIO
import base64
import hashlib
import html
import time

import altair as alt
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import streamlit as st
from threadpoolctl import threadpool_limits

from features import describe, pair
from verify import decision

threadpool_limits(1)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="DUPLIX AI · Intelligent Duplicate Image Detection",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# UI Helpers (Pure presentation, zero ML side effects)
# ---------------------------------------------------------------------------
def _encode_thumb_b64(raw_bytes: bytes, max_size=(340, 240)) -> str:
    with Image.open(BytesIO(raw_bytes)) as im:
        im.thumbnail(max_size)
        rgb = im.convert("RGB")
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=84)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _svg_icon(name: str, color: str = "#38bdf8") -> str:
    icons = {
        "images": f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/></svg>',
        "pairs": f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="7" cy="12" r="3"/><circle cx="17" cy="12" r="3"/><path d="M10 12h4"/><path d="M7 5v2M17 17v2"/></svg>',
        "exact": f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/><rect x="3" y="3" width="18" height="18" rx="4" stroke-opacity="0.35"/></svg>',
        "near": f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="8" y="8" width="13" height="13" rx="2.5"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
        "diff": f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/></svg>',
        "groups": f'<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
        "shield": f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
        "cpu": f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    }
    return icons.get(name, "")


# ---------------------------------------------------------------------------
# Global Futuristic Glassmorphism Theme & GPU-Accelerated CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg-void: #050811;
  --bg-navy: #0a1020;
  --surface-glass: rgba(14, 22, 42, 0.68);
  --surface-glass-strong: rgba(17, 27, 51, 0.86);
  --border-subtle: rgba(148, 163, 184, 0.16);
  --border-glow: rgba(56, 189, 248, 0.38);
  --cyan: #22d3ee;
  --violet: #a78bfa;
  --emerald: #34d399;
  --amber: #fbbf24;
  --rose: #fb7185;
  --text-primary: #f1f5f9;
  --text-secondary: #94a3b8;
  --text-muted: #64748b;
}

html, body, .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--text-primary);
  background-color: var(--bg-void);
}

/* Layered Animated Mesh Orbs + Subtle Cyber Grid */
.stApp {
  background-image:
    radial-gradient(circle at 12% 10%, rgba(34, 211, 238, 0.12), transparent 36%),
    radial-gradient(circle at 88% 18%, rgba(167, 139, 250, 0.14), transparent 38%),
    radial-gradient(circle at 50% 92%, rgba(52, 211, 153, 0.08), transparent 42%),
    linear-gradient(rgba(148, 163, 184, 0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148, 163, 184, 0.035) 1px, transparent 1px);
  background-size: 100% 100%, 100% 100%, 100% 100%, 44px 44px, 44px 44px;
  background-position: 0 0, 0 0, 0 0, -1px -1px, -1px -1px;
}

/* Ambient Floating Light Orbs & Particles Layer */
.ambient-canvas {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  overflow: hidden;
}
.ambient-orb {
  position: absolute;
  border-radius: 50%;
  filter: blur(72px);
  opacity: 0.35;
  will-change: transform;
}
.orb-cyan {
  width: 420px; height: 420px;
  background: radial-gradient(circle, #22d3ee, transparent 70%);
  top: -110px; left: -90px;
  animation: driftOrbA 18s ease-in-out infinite alternate;
}
.orb-violet {
  width: 460px; height: 460px;
  background: radial-gradient(circle, #8b5cf6, transparent 70%);
  top: 18%; right: -130px;
  animation: driftOrbB 22s ease-in-out infinite alternate;
}
.orb-emerald {
  width: 340px; height: 340px;
  background: radial-gradient(circle, #10b981, transparent 70%);
  bottom: -100px; left: 32%;
  animation: driftOrbA 25s ease-in-out infinite alternate-reverse;
}
.particle {
  position: absolute;
  width: 3px; height: 3px;
  border-radius: 50%;
  background: rgba(186, 230, 253, 0.55);
  box-shadow: 0 0 8px rgba(34, 211, 238, 0.8);
  animation: floatParticle 14s linear infinite;
}

/* Custom Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #070b16; }
::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, rgba(34,211,238,0.45), rgba(167,139,250,0.45));
  border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(34,211,238,0.75); }

[data-testid="stHeader"] { background: transparent !important; }
.block-container {
  position: relative;
  z-index: 1;
  max-width: 1420px;
  padding-top: 1.75rem;
  padding-bottom: 3.5rem;
}

/* Hero Section */
.duplix-hero {
  position: relative;
  overflow: hidden;
  border-radius: 24px;
  padding: 34px 38px;
  margin-bottom: 1.4rem;
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(23, 20, 56, 0.84) 52%, rgba(11, 37, 52, 0.86) 100%);
  border: 1px solid rgba(125, 211, 252, 0.24);
  box-shadow:
    0 24px 60px -15px rgba(2, 6, 23, 0.85),
    inset 0 1px 0 rgba(255, 255, 255, 0.08);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  animation: heroEnter 0.7s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.duplix-hero::before {
  content: "";
  position: absolute;
  inset: 0;
  border-radius: 24px;
  padding: 1px;
  background: linear-gradient(115deg, rgba(34,211,238,0.5), rgba(167,139,250,0.35), rgba(52,211,153,0.4));
  -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
  -webkit-mask-composite: xor;
  mask-composite: exclude;
  pointer-events: none;
}
.hero-grid {
  display: grid;
  grid-template-columns: 1fr 220px;
  gap: 24px;
  align-items: center;
}
.hero-brand-row {
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 12px;
}
.brand-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 5px 12px;
  border-radius: 999px;
  background: rgba(34, 211, 238, 0.1);
  border: 1px solid rgba(34, 211, 238, 0.32);
  color: #67e8f9;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.73rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.hero-title {
  font-size: clamp(2.05rem, 4.2vw, 3.25rem);
  font-weight: 800;
  letter-spacing: -0.04em;
  line-height: 1.06;
  margin: 0 0 8px 0;
  background: linear-gradient(95deg, #ffffff 10%, #bae6fd 55%, #c4b5fd 95%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-tagline {
  font-size: 1.08rem;
  font-weight: 600;
  color: #e2e8f0;
  margin: 0 0 6px 0;
}
.hero-desc {
  font-size: 0.93rem;
  color: var(--text-secondary);
  line-height: 1.58;
  max-width: 680px;
  margin: 0 0 18px 0;
}
.telemetry-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
}
.telemetry-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 13px;
  border-radius: 10px;
  background: rgba(9, 14, 28, 0.72);
  border: 1px solid rgba(148, 163, 184, 0.18);
  font-size: 0.8rem;
  color: #cbd5e1;
  font-family: 'JetBrains Mono', monospace;
}
.status-dot-live {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #34d399;
  box-shadow: 0 0 10px #34d399;
  animation: pulseDot 2s ease-in-out infinite;
}
.hero-scan-beam {
  position: absolute;
  bottom: 0;
  left: 0;
  width: 36%;
  height: 2px;
  background: linear-gradient(90deg, transparent, #22d3ee, #a78bfa, transparent);
  animation: beamSweep 4.8s ease-in-out infinite;
}

/* Holographic Rings Visual on Right of Hero */
.holo-stage {
  position: relative;
  width: 196px;
  height: 196px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: center;
}
.holo-ring {
  position: absolute;
  border-radius: 50%;
  border: 1.5px solid transparent;
}
.holo-ring-1 {
  inset: 4px;
  border-top-color: #22d3ee;
  border-right-color: rgba(34, 211, 238, 0.25);
  border-bottom-color: rgba(167, 139, 250, 0.45);
  animation: spinCW 11s linear infinite;
}
.holo-ring-2 {
  inset: 22px;
  border-left-color: #a78bfa;
  border-bottom-color: rgba(167, 139, 250, 0.25);
  border-top-color: rgba(52, 211, 153, 0.5);
  animation: spinCCW 8s linear infinite;
}
.holo-ring-3 {
  inset: 40px;
  border: 1px dashed rgba(103, 232, 249, 0.45);
  animation: spinCW 16s linear infinite;
}
.holo-core {
  width: 74px;
  height: 74px;
  border-radius: 20px;
  background: radial-gradient(circle at 30% 30%, rgba(34, 211, 238, 0.28), rgba(15, 23, 42, 0.92));
  border: 1px solid rgba(103, 232, 249, 0.55);
  box-shadow: 0 0 32px rgba(34, 211, 238, 0.35), inset 0 0 18px rgba(167, 139, 250, 0.25);
  display: flex;
  align-items: center;
  justify-content: center;
  animation: coreBreathe 4s ease-in-out infinite;
}

/* Segmented Source Mode Control (Streamlit Radio Upgrade) */
div[data-testid="stRadio"] > label {
  font-size: 0.78rem !important;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--text-secondary) !important;
  font-weight: 600 !important;
  margin-bottom: 6px;
}
div[data-testid="stRadio"] div[role="radiogroup"] {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  background: rgba(10, 16, 32, 0.78);
  padding: 8px;
  border-radius: 16px;
  border: 1px solid var(--border-subtle);
}
div[data-testid="stRadio"] div[role="radiogroup"] label {
  margin: 0 !important;
  padding: 13px 16px !important;
  border-radius: 12px !important;
  background: rgba(17, 25, 46, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.14);
  transition: all 0.24s cubic-bezier(0.16, 1, 0.3, 1);
  cursor: pointer;
  justify-content: center;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
  border-color: rgba(34, 211, 238, 0.45);
  background: rgba(24, 37, 66, 0.85);
  transform: translateY(-1px);
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(34, 211, 238, 0.18), rgba(167, 139, 250, 0.2));
  border-color: rgba(34, 211, 238, 0.68);
  box-shadow: 0 8px 24px -6px rgba(34, 211, 238, 0.28);
}

/* Glass Cards & Section Containers */
.glass-card {
  position: relative;
  border-radius: 18px;
  padding: 22px 24px;
  background: var(--surface-glass);
  border: 1px solid var(--border-subtle);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  box-shadow: 0 14px 36px -12px rgba(2, 6, 23, 0.7);
  transition: transform 0.28s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.28s ease, box-shadow 0.28s ease;
  animation: cardRise 0.55s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.glass-card:hover {
  border-color: rgba(125, 211, 252, 0.34);
  box-shadow: 0 20px 44px -14px rgba(2, 6, 23, 0.85), 0 0 24px rgba(34, 211, 238, 0.08);
}
.section-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: #38bdf8;
  margin-bottom: 4px;
}
.section-title {
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--text-primary);
  margin: 0 0 6px 0;
  letter-spacing: -0.02em;
}
.section-sub {
  font-size: 0.9rem;
  color: var(--text-secondary);
  line-height: 1.55;
  margin: 0;
}

/* Upload Zone Enhancement */
[data-testid="stFileUploaderDropzone"] {
  border: 1.5px dashed rgba(56, 189, 248, 0.42) !important;
  border-radius: 18px !important;
  background: linear-gradient(145deg, rgba(13, 21, 40, 0.85), rgba(20, 27, 54, 0.75)) !important;
  padding: 24px !important;
  transition: all 0.25s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: #22d3ee !important;
  box-shadow: 0 0 28px rgba(34, 211, 238, 0.16) !important;
  background: linear-gradient(145deg, rgba(16, 27, 50, 0.92), rgba(26, 33, 66, 0.85)) !important;
}

/* Thumbnail Gallery Grid */
.thumb-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(156px, 1fr));
  gap: 14px;
  margin-top: 14px;
}
.thumb-card {
  position: relative;
  border-radius: 14px;
  overflow: hidden;
  background: rgba(10, 16, 30, 0.88);
  border: 1px solid rgba(148, 163, 184, 0.16);
  transition: transform 0.26s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.26s ease, box-shadow 0.26s ease;
  animation: cardRise 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.thumb-card:hover {
  transform: translateY(-4px) scale(1.015);
  border-color: rgba(34, 211, 238, 0.55);
  box-shadow: 0 14px 28px -8px rgba(2, 6, 23, 0.9), 0 0 18px rgba(34, 211, 238, 0.2);
}
.thumb-frame {
  width: 100%;
  height: 118px;
  background: #060a14;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
}
.thumb-frame img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  transition: transform 0.35s ease;
}
.thumb-card:hover .thumb-frame img {
  transform: scale(1.06);
}
.thumb-meta {
  padding: 9px 11px;
}
.thumb-name {
  font-size: 0.78rem;
  font-weight: 600;
  color: #e2e8f0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.thumb-size {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.69rem;
  color: var(--text-muted);
  margin-top: 2px;
}

/* Primary & Secondary Action Buttons */
.stButton button {
  border-radius: 13px !important;
  min-height: 48px !important;
  font-weight: 600 !important;
  letter-spacing: 0.01em !important;
  transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.22s ease, filter 0.22s ease !important;
}
.stButton button:hover:not(:disabled) {
  transform: translateY(-2px) !important;
}
.stButton button:active:not(:disabled) {
  transform: translateY(0) scale(0.99) !important;
}
.stButton button[kind="primary"] {
  background: linear-gradient(110deg, #0ea5e9 0%, #6366f1 55%, #8b5cf6 100%) !important;
  border: 1px solid rgba(186, 230, 253, 0.35) !important;
  color: #ffffff !important;
  box-shadow: 0 10px 26px -6px rgba(99, 102, 241, 0.55) !important;
}
.stButton button[kind="primary"]:hover:not(:disabled) {
  box-shadow: 0 14px 32px -4px rgba(34, 211, 238, 0.5) !important;
  filter: brightness(1.06);
}
.stButton button[kind="secondary"] {
  background: rgba(15, 23, 42, 0.85) !important;
  border: 1px solid rgba(148, 163, 184, 0.28) !important;
  color: #cbd5e1 !important;
}
.stButton button[kind="secondary"]:hover:not(:disabled) {
  border-color: rgba(251, 113, 133, 0.55) !important;
  color: #fecdd3 !important;
  box-shadow: 0 8px 22px -6px rgba(251, 113, 133, 0.25) !important;
}

/* Live Scanner Panel During Inference */
.scanner-panel {
  position: relative;
  overflow: hidden;
  border-radius: 20px;
  padding: 24px 28px;
  margin: 14px 0;
  background: linear-gradient(135deg, rgba(12, 22, 44, 0.92), rgba(24, 20, 56, 0.9));
  border: 1px solid rgba(34, 211, 238, 0.45);
  box-shadow: 0 0 36px rgba(34, 211, 238, 0.16);
}
.scanner-laser {
  position: absolute;
  top: 0;
  left: -35%;
  width: 35%;
  height: 100%;
  background: linear-gradient(90deg, transparent, rgba(34, 211, 238, 0.18), rgba(167, 139, 250, 0.12), transparent);
  animation: laserSweep 1.8s linear infinite;
  pointer-events: none;
}
.scanner-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
}
.scanner-title {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  font-size: 1.02rem;
  color: #e0f2fe;
}
.scanner-pct {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.35rem;
  font-weight: 700;
  color: #22d3ee;
}
.scanner-track {
  width: 100%;
  height: 10px;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.95);
  border: 1px solid rgba(148, 163, 184, 0.2);
  overflow: hidden;
  margin-bottom: 12px;
}
.scanner-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, #22d3ee, #818cf8, #34d399);
  transition: width 0.18s ease-out;
  box-shadow: 0 0 14px rgba(34, 211, 238, 0.65);
}
.scanner-meta {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 10px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: #94a3b8;
}

/* KPI Metric Cards */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 14px;
  margin: 16px 0 22px 0;
}
@media (max-width: 1180px) {
  .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 680px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .hero-grid { grid-template-columns: 1fr; }
  .holo-stage { display: none; }
}
.kpi-card {
  position: relative;
  border-radius: 18px;
  padding: 18px 18px 16px 18px;
  background: linear-gradient(155deg, rgba(16, 25, 48, 0.85), rgba(10, 16, 32, 0.92));
  border: 1px solid rgba(148, 163, 184, 0.16);
  box-shadow: 0 12px 30px -12px rgba(2, 6, 23, 0.8);
  transition: transform 0.26s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.26s ease, box-shadow 0.26s ease;
  animation: cardRise 0.55s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.kpi-card:hover {
  transform: translateY(-4px);
  border-color: var(--accent-color, #38bdf8);
  box-shadow: 0 18px 36px -12px rgba(2, 6, 23, 0.9), 0 0 22px var(--accent-glow, rgba(56, 189, 248, 0.2));
}
.kpi-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 10px;
}
.kpi-icon-box {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid rgba(148, 163, 184, 0.18);
}
.kpi-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--accent-color, #94a3b8);
}
.kpi-value {
  font-size: 1.95rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: #f8fafc;
  line-height: 1.1;
  margin-bottom: 4px;
}
.kpi-label {
  font-size: 0.84rem;
  font-weight: 600;
  color: #cbd5e1;
}
.kpi-desc {
  font-size: 0.74rem;
  color: var(--text-muted);
  margin-top: 3px;
  line-height: 1.35;
}

/* Breakdown Legend Rows */
.legend-row {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 0;
  border-top: 1px solid rgba(148, 163, 184, 0.12);
}
.legend-dot {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  flex-shrink: 0;
}
.legend-stat {
  margin-left: auto;
  font-family: 'JetBrains Mono', monospace;
  font-weight: 700;
  color: #f8fafc;
  font-size: 0.9rem;
}

/* Pair Comparison Stage */
.compare-card {
  border-radius: 18px;
  padding: 16px;
  background: rgba(10, 16, 32, 0.85);
  border: 1px solid rgba(148, 163, 184, 0.18);
  transition: border-color 0.25s ease, transform 0.25s ease;
}
.compare-card:hover {
  border-color: rgba(56, 189, 248, 0.45);
}
.compare-img-box {
  width: 100%;
  height: 310px;
  border-radius: 12px;
  background: #050811;
  border: 1px solid rgba(148, 163, 184, 0.12);
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  padding: 8px;
}
.compare-img-box img {
  max-width: 100%;
  max-height: 100%;
  object-fit: contain;
  border-radius: 8px;
  transition: transform 0.3s ease;
}
.compare-card:hover .compare-img-box img {
  transform: scale(1.02);
}
.verdict-banner {
  border-radius: 16px;
  padding: 16px 20px;
  margin: 14px 0;
  background: rgba(15, 23, 42, 0.88);
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-left: 5px solid var(--verdict-color, #22d3ee);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
.verdict-pill {
  padding: 5px 12px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  background: rgba(255, 255, 255, 0.06);
  color: var(--verdict-color, #22d3ee);
  border: 1px solid var(--verdict-color, #22d3ee);
}

/* Signal Meter Bars */
.signal-card {
  border-radius: 16px;
  padding: 18px 20px;
  background: rgba(13, 20, 38, 0.82);
  border: 1px solid rgba(148, 163, 184, 0.16);
}
.signal-track {
  width: 100%;
  height: 9px;
  border-radius: 999px;
  background: rgba(6, 10, 20, 0.95);
  overflow: hidden;
  margin: 10px 0;
}
.signal-fill {
  height: 100%;
  border-radius: 999px;
  transition: width 0.6s cubic-bezier(0.16, 1, 0.3, 1);
}

/* Tabs Styling */
button[data-baseweb="tab"] {
  font-weight: 600 !important;
  font-size: 0.92rem !important;
  color: var(--text-secondary) !important;
  padding: 10px 18px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: #38bdf8 !important;
}

/* Standard Streamlit Metric Overrides (for any auxiliary metrics) */
[data-testid="stMetric"] {
  background: rgba(14, 22, 42, 0.72);
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 16px;
  padding: 16px 18px;
}
[data-testid="stMetricValue"] {
  color: #e0f2fe !important;
  font-weight: 700 !important;
}

/* Keyframes */
@keyframes heroEnter {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes cardRise {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes beamSweep {
  0% { transform: translateX(-120%); }
  100% { transform: translateX(380%); }
}
@keyframes laserSweep {
  0% { left: -35%; }
  100% { left: 105%; }
}
@keyframes spinCW {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
@keyframes spinCCW {
  from { transform: rotate(360deg); }
  to { transform: rotate(0deg); }
}
@keyframes pulseDot {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.45; transform: scale(0.82); }
}
@keyframes coreBreathe {
  0%, 100% { transform: scale(1); }
  50% { transform: scale(1.05); }
}
@keyframes driftOrbA {
  from { transform: translate3d(0, 0, 0) scale(1); }
  to { transform: translate3d(48px, 34px, 0) scale(1.08); }
}
@keyframes driftOrbB {
  from { transform: translate3d(0, 0, 0) scale(1); }
  to { transform: translate3d(-44px, 40px, 0) scale(1.06); }
}
@keyframes floatParticle {
  0% { transform: translateY(0px); opacity: 0; }
  20% { opacity: 0.7; }
  80% { opacity: 0.7; }
  100% { transform: translateY(-90px); opacity: 0; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}
</style>

<div class="ambient-canvas" aria-hidden="true">
  <div class="ambient-orb orb-cyan"></div>
  <div class="ambient-orb orb-violet"></div>
  <div class="ambient-orb orb-emerald"></div>
  <div class="particle" style="top:22%;left:18%;animation-delay:0s;"></div>
  <div class="particle" style="top:64%;left:28%;animation-delay:3s;"></div>
  <div class="particle" style="top:38%;left:74%;animation-delay:6s;"></div>
  <div class="particle" style="top:78%;left:82%;animation-delay:9s;"></div>
  <div class="particle" style="top:15%;left:55%;animation-delay:4.5s;"></div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Load Trained KNN Pipeline (Unmodified Model Path & Cache)
# ---------------------------------------------------------------------------
@st.cache_resource
def model():
    return joblib.load(ROOT / "models/duplix_knn_v3.joblib")


bundle = model()
clf = bundle["pipeline"]
knn_step = clf.named_steps["knn"]

# ---------------------------------------------------------------------------
# Hero Header with Animated Geometric Logo & Holographic Rings
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<div class="duplix-hero">
  <div class="hero-grid">
    <div>
      <div class="hero-brand-row">
        <svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
          <defs>
            <linearGradient id="duplixGrad" x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stop-color="#22d3ee"/>
              <stop offset="55%" stop-color="#818cf8"/>
              <stop offset="100%" stop-color="#34d399"/>
            </linearGradient>
          </defs>
          <rect x="3" y="3" width="22" height="22" rx="6" stroke="url(#duplixGrad)" stroke-width="2.2"/>
          <rect x="15" y="15" width="22" height="22" rx="6" stroke="#a78bfa" stroke-width="2.2" fill="rgba(15,23,42,0.65)"/>
          <circle cx="26" cy="26" r="3.2" fill="#22d3ee"/>
        </svg>
        <span class="brand-badge">DUPLIX AI · ENGINE 4.2</span>
      </div>
      <h1 class="hero-title">DUPLIX AI</h1>
      <p class="hero-tagline">Discover hidden duplicates. Simplify your image collection.</p>
      <p class="hero-desc">
        Intelligent duplicate and near-duplicate visual inspection powered by an Optimized K-Nearest Neighbors classifier, perceptual hashing, and multi-scale geometric feature verification — detecting repeated photos even after cropping, resizing, or tonal edits.
      </p>
      <div class="telemetry-strip">
        <div class="telemetry-pill"><span class="status-dot-live"></span> Model Ready</div>
        <div class="telemetry-pill">{_svg_icon("cpu", "#38bdf8")} Optimized KNN · K = {html.escape(str(knn_step.n_neighbors))} ({html.escape(str(knn_step.metric))})</div>
        <div class="telemetry-pill">{_svg_icon("shield", "#34d399")} 100% Local Processing</div>
      </div>
    </div>
    <div class="holo-stage" aria-hidden="true">
      <div class="holo-ring holo-ring-1"></div>
      <div class="holo-ring holo-ring-2"></div>
      <div class="holo-ring holo-ring-3"></div>
      <div class="holo-core">
        <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#67e8f9" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 7V5a2 2 0 0 1 2-2h2"/>
          <path d="M17 3h2a2 2 0 0 1 2 2v2"/>
          <path d="M21 17v2a2 2 0 0 1-2 2h-2"/>
          <path d="M7 21H5a2 2 0 0 1-2-2v-2"/>
          <rect x="7" y="7" width="10" height="10" rx="2"/>
          <line x1="7" y1="12" x2="17" y2="12" stroke="#a78bfa"/>
        </svg>
      </div>
    </div>
  </div>
  <div class="hero-scan-beam"></div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session State & Clear All Images Handler (Preserved Exact Logic)
# ---------------------------------------------------------------------------
if "upload_epoch" not in st.session_state:
    st.session_state.upload_epoch = 0


def clear_images():
    st.session_state.upload_epoch += 1
    st.session_state.pop("scan", None)
    st.session_state["source_mode"] = "Upload images"
    for key in list(st.session_state):
        if key.startswith(("pair_filter_", "pair_inspect_", "truth_")):
            st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Image Source Selection (Segmented Control + Beginner Guidance)
# ---------------------------------------------------------------------------
mode = st.radio(
    "Select Image Source",
    ["Upload images", "Bundled benchmark", "Fresh benchmark"],
    horizontal=True,
    key="source_mode",
    format_func=lambda x: {
        "Upload images": "Upload Personal Images (2–40 files)",
        "Bundled benchmark": "Bundled Benchmark Dataset",
        "Fresh benchmark": "Fresh Benchmark Dataset",
    }[x],
)

if mode == "Upload images":
    st.markdown(
        """
<div class="glass-card" style="margin-top:10px;margin-bottom:14px;">
  <div class="section-eyebrow">Personal Workspace</div>
  <h3 class="section-title">Upload Images for Duplicate Inspection</h3>
  <p class="section-sub">
    Drag and drop between <strong>2 and 40 images</strong> (PNG, JPG, JPEG, WEBP, BMP). Every image is compared pairwise locally in memory — your original files are never modified or deleted.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )
    files = st.file_uploader(
        "Drop images here or click to browse (2–40 images)",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        accept_multiple_files=True,
        key=f"uploads_{st.session_state.upload_epoch}",
    )
    items = [(f.name, f.getvalue()) for f in files]

    if items:
        st.markdown(
            f"""
<div style="display:flex;align-items:center;justify-content:space-between;margin:10px 0 4px 0;">
  <span style="font-size:0.88rem;font-weight:600;color:#e2e8f0;">
    Selected Images: <span style="color:#22d3ee;font-family:'JetBrains Mono',monospace;">{len(items)} / 40</span>
    &nbsp;·&nbsp; Pairwise comparisons queued: <span style="color:#a78bfa;font-family:'JetBrains Mono',monospace;">{len(items)*(len(items)-1)//2}</span>
  </span>
  <span style="font-size:0.78rem;color:#94a3b8;">Formats: PNG, JPG, JPEG, WEBP, BMP</span>
</div>
""",
            unsafe_allow_html=True,
        )
        cards_html = []
        for idx_i, (name, raw_bytes) in enumerate(items):
            b64 = _encode_thumb_b64(raw_bytes, max_size=(300, 210))
            safe_name = html.escape(name)
            size_str = _format_bytes(len(raw_bytes))
            delay = min(idx_i * 0.03, 0.45)
            cards_html.append(
                f'<div class="thumb-card" style="animation-delay:{delay:.2f}s;">'
                f'<div class="thumb-frame"><img src="data:image/jpeg;base64,{b64}" alt="{safe_name}" loading="lazy"/></div>'
                f'<div class="thumb-meta"><div class="thumb-name" title="{safe_name}">{safe_name}</div>'
                f'<div class="thumb-size">{size_str}</div></div></div>'
            )
        st.markdown(f'<div class="thumb-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)

else:
    folder = ROOT / ("fresh_test" if mode == "Fresh benchmark" else "unseen_test")
    image_dir = folder / "images"
    label_path = folder / "image_labels.csv"

    bench_desc = (
        "Independent-source evaluation dataset containing original photos paired with cropped, resized, and color-edited variants to test real-world generalization."
        if mode == "Fresh benchmark"
        else "Standard curated validation collection with ground-truth family labels for verifying duplicate and near-duplicate detection accuracy."
    )

    st.markdown(
        f"""
<div class="glass-card" style="margin-top:10px;margin-bottom:14px;">
  <div class="section-eyebrow">Labeled Evaluation Mode · Ground Truth Included</div>
  <h3 class="section-title">{html.escape(mode)}</h3>
  <p class="section-sub">{bench_desc} Unlike personal uploads, benchmark datasets include verified family labels so Precision, Recall, F1-Score, and Confusion Matrix metrics unlock automatically after analysis.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    if not image_dir.is_dir() or not label_path.is_file():
        st.error(
            f"Benchmark files missing. Expected `{image_dir}` and `{label_path}`. Restore these folders from your existing project directory."
        )
        st.button("Clear all images", on_click=clear_images)
        st.stop()

    try:
        items = [
            (p.name, p.read_bytes())
            for p in sorted(image_dir.iterdir())
            if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]
        ]
        labels_preview = pd.read_csv(label_path)
        if (
            not {"filename", "family"}.issubset(labels_preview.columns)
            or labels_preview.filename.duplicated().any()
            or labels_preview.family.isna().any()
            or not set(n for n, _ in items).issubset(set(labels_preview.filename))
        ):
            raise ValueError("Benchmark labels are incomplete or invalid.")
        thumbs = []
        for name, data in items:
            with Image.open(BytesIO(data)) as im:
                im.thumbnail((320, 220))
                thumbs.append(im.convert("RGB"))
    except Exception as e:
        st.error(f"Cannot load benchmark: {e}")
        st.button("Clear all images", on_click=clear_images)
        st.stop()

    if items:
        st.success(f"Dataset loaded successfully: {len(items)} images selected automatically.")
    else:
        st.warning("No supported images found in the benchmark folder.")

    family_count = int(labels_preview[labels_preview.filename.isin([n for n, _ in items])].family.nunique())
    unique_pairs = len(items) * (len(items) - 1) // 2

    st.markdown(
        f"""
<div class="kpi-grid" style="grid-template-columns: repeat(3, minmax(0, 1fr));">
  <div class="kpi-card" style="--accent-color:#22d3ee;--accent-glow:rgba(34,211,238,0.2);">
    <div class="kpi-top"><div class="kpi-icon-box">{_svg_icon("images", "#22d3ee")}</div><span class="kpi-tag">Dataset</span></div>
    <div class="kpi-value">{len(items)}</div>
    <div class="kpi-label">Available Images</div>
    <div class="kpi-desc">Automatically loaded from {html.escape(folder.name)}/images</div>
  </div>
  <div class="kpi-card" style="--accent-color:#a78bfa;--accent-glow:rgba(167,139,250,0.2);">
    <div class="kpi-top"><div class="kpi-icon-box">{_svg_icon("pairs", "#a78bfa")}</div><span class="kpi-tag">Combinatorics</span></div>
    <div class="kpi-value">{unique_pairs}</div>
    <div class="kpi-label">Total Possible Comparisons</div>
    <div class="kpi-desc">Unique image pairs evaluated by the pipeline</div>
  </div>
  <div class="kpi-card" style="--accent-color:#34d399;--accent-glow:rgba(52,211,153,0.2);">
    <div class="kpi-top"><div class="kpi-icon-box">{_svg_icon("groups", "#34d399")}</div><span class="kpi-tag">Ground Truth</span></div>
    <div class="kpi-value">{family_count}</div>
    <div class="kpi-label">Source Image Families</div>
    <div class="kpi-desc">Distinct original scenes in image_labels.csv</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Action Controls: Start Image Analysis & Clear All Images
# ---------------------------------------------------------------------------
signature = tuple((n, hashlib.sha256(b).hexdigest()) for n, b in items)

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
run_col, clear_col, hint_col = st.columns([2.2, 1.8, 5], gap="medium")
start = run_col.button(
    "Start Image Analysis",
    type="primary",
    use_container_width=True,
    disabled=not (2 <= len(items) <= 40),
)
clear_col.button(
    "Clear All Images",
    on_click=clear_images,
    type="secondary",
    use_container_width=True,
)
with hint_col:
    if 2 <= len(items) <= 40:
        st.markdown(
            f"<div style='padding-top:12px;font-size:0.84rem;color:#94a3b8;'>Ready to evaluate <strong style='color:#e2e8f0;'>{len(items)} images</strong> ({len(items)*(len(items)-1)//2} pairs) using multi-scale verification.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='padding-top:12px;font-size:0.84rem;color:#fbbf24;'>Select between 2 and 40 supported images to enable analysis.</div>",
            unsafe_allow_html=True,
        )

if mode != "Upload images":
    with st.expander("Preview Benchmark Image Gallery", expanded=False):
        st.caption("All images below will be analyzed. Edited versions of the same source share a family label.")
        bench_cards = []
        for idx_i, (name, raw_bytes) in enumerate(items):
            b64 = _encode_thumb_b64(raw_bytes, max_size=(300, 210))
            safe_name = html.escape(name)
            size_str = _format_bytes(len(raw_bytes))
            bench_cards.append(
                f'<div class="thumb-card">'
                f'<div class="thumb-frame"><img src="data:image/jpeg;base64,{b64}" alt="{safe_name}" loading="lazy"/></div>'
                f'<div class="thumb-meta"><div class="thumb-name" title="{safe_name}">{safe_name}</div>'
                f'<div class="thumb-size">{size_str}</div></div></div>'
            )
        st.markdown(f'<div class="thumb-grid">{"".join(bench_cards)}</div>', unsafe_allow_html=True)
    st.caption("Evaluation metrics (Accuracy, Precision, Recall, F1-Score, Confusion Matrix) will unlock in Evaluation & Report after analysis.")

if len(items) < 2 or len(items) > 40:
    st.stop()

# ---------------------------------------------------------------------------
# Real-Time Image Analysis Pipeline (Strictly Identical ML Logic)
# ---------------------------------------------------------------------------
if start:
    st.session_state.pop("scan", None)
    scanner_slot = st.empty()
    t0 = time.perf_counter()
    try:
        total_images = len(items)
        indices = list(combinations(range(total_images), 2))
        total_pairs = len(indices)

        # Stage 1: Feature Extraction (describe)
        desc = []
        for img_idx, (img_name, b) in enumerate(items):
            elapsed = time.perf_counter() - t0
            pct_stage1 = int(((img_idx + 1) / max(total_images, 1)) * 25)
            scanner_slot.markdown(
                f"""
<div class="scanner-panel">
  <div class="scanner-laser"></div>
  <div class="scanner-header">
    <div class="scanner-title"><span class="status-dot-live"></span> Stage 1/2 · Extracting Perceptual & Multi-Scale Descriptors</div>
    <div class="scanner-pct">{pct_stage1}%</div>
  </div>
  <div class="scanner-track"><div class="scanner-fill" style="width:{pct_stage1}%;"></div></div>
  <div class="scanner-meta">
    <span>Image {img_idx + 1} of {total_images}: {html.escape(img_name)}</span>
    <span>Pairs queued: {total_pairs}</span>
    <span>Elapsed: {elapsed:.2f}s</span>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
            desc.append(describe(b))

        # Stage 2: Pairwise KNN & Multi-Scale Verification (pair + decision)
        rows = []
        for t, (i, j) in enumerate(indices):
            a, b = desc[i], desc[j]
            x = pair(a, b)
            pred, vote, score = decision(clf, a, b, x)
            exact = a[-1] == b[-1]
            rows.append(
                dict(
                    i=i,
                    j=j,
                    Image_A=items[i][0],
                    Image_B=items[j][0],
                    Prediction="Exact duplicate" if exact else "Near duplicate" if pred else "Different",
                    Hash_agreement=round(100 * (1 - x[0]), 2),
                    KNN_vote=round(100 * vote, 2),
                )
            )
            if (t + 1) % max(1, total_pairs // 30) == 0 or (t + 1) == total_pairs:
                elapsed = time.perf_counter() - t0
                pct_total = 25 + int(((t + 1) / total_pairs) * 75)
                scanner_slot.markdown(
                    f"""
<div class="scanner-panel">
  <div class="scanner-laser"></div>
  <div class="scanner-header">
    <div class="scanner-title"><span class="status-dot-live"></span> Stage 2/2 · KNN Inference & Multi-Scale Geometric Verification</div>
    <div class="scanner-pct">{pct_total}%</div>
  </div>
  <div class="scanner-track"><div class="scanner-fill" style="width:{pct_total}%;"></div></div>
  <div class="scanner-meta">
    <span>Pairs analyzed: {t + 1} / {total_pairs}</span>
    <span>Active pair: {html.escape(items[i][0])} ↔ {html.escape(items[j][0])}</span>
    <span>Elapsed: {elapsed:.2f}s</span>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

        total_elapsed = time.perf_counter() - t0
        st.session_state["scan"] = (signature, pd.DataFrame(rows))
        st.session_state["scan_elapsed"] = total_elapsed
        scanner_slot.empty()
    except Exception as e:
        scanner_slot.empty()
        st.error(f"Analysis failed: {e}")
        st.stop()

if "scan" not in st.session_state or st.session_state["scan"][0] != signature:
    st.stop()

df = st.session_state["scan"][1]
elapsed_display = st.session_state.get("scan_elapsed", None)

# ---------------------------------------------------------------------------
# Connected Components Grouping (Unmodified Algorithm)
# ---------------------------------------------------------------------------
parent = list(range(len(items)))


def root(i):
    while parent[i] != i:
        i = parent[i]
    return i


for r in df.itertuples():
    if r.Prediction != "Different":
        parent[root(r.i)] = root(r.j)

groups = {}
for i in range(len(items)):
    groups.setdefault(root(i), []).append(i)
groups = [g for g in groups.values() if len(g) > 1]

# ---------------------------------------------------------------------------
# Analysis Complete Banner & 6-Card Animated Results Dashboard
# ---------------------------------------------------------------------------
exact_count = int((df.Prediction == "Exact duplicate").sum())
near_count = int((df.Prediction == "Near duplicate").sum())
diff_count = int((df.Prediction == "Different").sum())
total_pairs_count = len(df)
group_count = len(groups)

time_badge = f" · Completed in {elapsed_display:.2f}s" if elapsed_display is not None else ""
st.markdown(
    f"""
<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;padding:14px 20px;border-radius:16px;background:linear-gradient(90deg,rgba(52,211,153,0.14),rgba(34,211,238,0.1));border:1px solid rgba(52,211,153,0.38);margin:14px 0 8px 0;animation:cardRise 0.45s ease both;">
  <div style="display:flex;align-items:center;gap:10px;">
    <span class="status-dot-live"></span>
    <strong style="color:#ecfdf5;font-size:0.95rem;">Image Analysis Complete</strong>
    <span style="color:#a7f3d0;font-size:0.84rem;">All {total_pairs_count} image pairs verified{time_badge}</span>
  </div>
  <span style="font-family:'JetBrains Mono',monospace;font-size:0.76rem;color:#6ee7b7;">NO SOURCE FILES MODIFIED</span>
</div>
""",
    unsafe_allow_html=True,
)

kpi_specs = [
    ("Total Images", len(items), "Uploaded / loaded files", "images", "#38bdf8", "rgba(56,189,248,0.22)", "Input"),
    ("Comparisons", total_pairs_count, "Unique pairwise checks", "pairs", "#94a3b8", "rgba(148,163,184,0.2)", "Matrix"),
    ("Exact Duplicates", exact_count, "Byte-identical matches", "exact", "#34d399", "rgba(52,211,153,0.25)", "Exact"),
    ("Near Duplicates", near_count, "Cropped / edited matches", "near", "#a78bfa", "rgba(167,139,250,0.25)", "Near"),
    ("Different Pairs", diff_count, "Distinct unrelated images", "diff", "#fbbf24", "rgba(251,191,36,0.22)", "Unique"),
    ("Duplicate Groups", group_count, "Connected match clusters", "groups", "#22d3ee", "rgba(34,211,238,0.25)", "Clusters"),
]

kpi_html_items = []
for idx_k, (k_label, k_val, k_desc, k_icon, k_color, k_glow, k_tag) in enumerate(kpi_specs):
    delay = idx_k * 0.05
    kpi_html_items.append(
        f'<div class="kpi-card" style="--accent-color:{k_color};--accent-glow:{k_glow};animation-delay:{delay:.2f}s;">'
        f'<div class="kpi-top"><div class="kpi-icon-box">{_svg_icon(k_icon, k_color)}</div><span class="kpi-tag">{k_tag}</span></div>'
        f'<div class="kpi-value">{k_val}</div>'
        f'<div class="kpi-label">{k_label}</div>'
        f'<div class="kpi-desc">{k_desc}</div>'
        f"</div>"
    )
st.markdown(f'<div class="kpi-grid">{"".join(kpi_html_items)}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Two-Column Visual Intelligence: Analysis Summary + Interactive Donut Chart
# ---------------------------------------------------------------------------
st.markdown(
    """
<div style="margin:6px 0 12px 0;">
  <div class="section-eyebrow">Visual Intelligence Overview</div>
  <h3 class="section-title">Results at a Glance</h3>
</div>
""",
    unsafe_allow_html=True,
)

classes = ["Exact duplicate", "Near duplicate", "Different"]
colors = ["#34d399", "#a78bfa", "#fbbf24"]
counts = [exact_count, near_count, diff_count]
total = max(total_pairs_count, 1)

left, right = st.columns([1.18, 1], gap="large")

with left:
    descriptions = [
        "Identical file contents (exact cryptographic match)",
        "Same underlying photo with crops, resizes, or tonal edits",
        "Distinct scenes — no duplicate relationship detected",
    ]
    matching_total = exact_count + near_count
    interpretation = (
        "No duplicate or near-duplicate pairs were detected — every image in this set appears visually distinct."
        if matching_total == 0
        else f"DUPLIX AI uncovered <strong>{matching_total} matching pair(s)</strong> organized into <strong>{group_count} duplicate group(s)</strong>. Inspect the Pair Explorer and Duplicate Groups tabs below before removing any redundant files."
    )
    legend_rows = "".join(
        f'<div class="legend-row">'
        f'<span class="legend-dot" style="background:{color};box-shadow:0 0 10px {color}88;"></span>'
        f'<div><div style="font-weight:600;color:#f1f5f9;font-size:0.9rem;">{label}</div>'
        f'<div style="font-size:0.78rem;color:#94a3b8;">{desc}</div></div>'
        f'<span class="legend-stat">{count} <span style="color:#64748b;font-weight:400;">({count / total:.1%})</span></span>'
        f"</div>"
        for label, color, desc, count in zip(classes, colors, descriptions, counts)
    )
    st.markdown(
        f"""
<div class="glass-card" style="height:100%;">
  <div class="section-eyebrow">Analysis Summary</div>
  <h3 class="section-title">{matching_total} Matching Pair{"s" if matching_total != 1 else ""} Discovered</h3>
  <p class="section-sub" style="margin-bottom:14px;">
    Evaluated <strong>{len(items)} images</strong> across <strong>{total_pairs_count} unique pairs</strong>, identifying <strong>{diff_count} different pair{"s" if diff_count != 1 else ""}</strong> and <strong>{group_count} connected group{"s" if group_count != 1 else ""}</strong>. {interpretation}
  </p>
  {legend_rows}
</div>
""",
        unsafe_allow_html=True,
    )

with right:
    st.markdown(
        """
<div class="glass-card" style="padding-bottom:12px;">
  <div class="section-eyebrow">Prediction Distribution</div>
  <h3 class="section-title">Pairwise Classification Breakdown</h3>
""",
        unsafe_allow_html=True,
    )
    # Keep zero-count categories visible with minimal slice weight for tooltip accessibility while reporting exact 0 counts
    chartdata = pd.DataFrame(
        {
            "Category": classes,
            "Pairs": counts,
            "DisplayArc": [c if c > 0 else 0.0001 for c in counts],
            "Share": [v / total for v in counts],
        }
    )
    ring = (
        alt.Chart(chartdata)
        .mark_arc(innerRadius=78, outerRadius=116, cornerRadius=6, stroke="#0a1020", strokeWidth=2)
        .encode(
            theta=alt.Theta("DisplayArc:Q"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(domain=classes, range=colors),
                legend=alt.Legend(
                    orient="bottom",
                    title=None,
                    labelColor="#cbd5e1",
                    labelFontSize=12,
                    symbolType="circle",
                ),
            ),
            tooltip=[
                alt.Tooltip("Category:N", title="Classification"),
                alt.Tooltip("Pairs:Q", title="Actual Pairs"),
                alt.Tooltip("Share:Q", title="Share of Pairs", format=".1%"),
            ],
        )
    )
    center_num = (
        alt.Chart(pd.DataFrame({"label": [str(total_pairs_count)]}))
        .mark_text(fontSize=34, fontWeight="bold", color="#f8fafc", dy=-6)
        .encode(text="label:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame({"label": ["total pairs"]}))
        .mark_text(dy=20, fontSize=12, color="#94a3b8")
        .encode(text="label:N")
    )
    st.altair_chart(
        (ring + center_num + center_sub)
        .properties(height=280)
        .configure_view(stroke=None)
        .configure(background="transparent"),
        use_container_width=True,
        theme=None,
    )
    st.markdown(
        '<p style="font-size:0.76rem;color:#64748b;margin:4px 0 0 0;">Distribution of predicted pair categories (not model accuracy). Hover slices for exact counts and percentages.</p></div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Interactive Exploration Tabs
# ---------------------------------------------------------------------------
st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
tab_explorer, tab_groups, tab_eval = st.tabs(
    ["Pair Explorer", f"Duplicate Groups ({group_count})", "Evaluation & Report"]
)

# === TAB 1: PAIR EXPLORER ===
with tab_explorer:
    filt = st.multiselect(
        "Filter pairs by classification",
        list(df.Prediction.unique()),
        default=list(df.Prediction.unique()),
        key="pair_filter_" + str(hash(signature)),
    )
    view = df[df.Prediction.isin(filt)]
    st.dataframe(
        view.drop(columns=["i", "j"]),
        hide_index=True,
        use_container_width=True,
        column_config={
            "Image_A": st.column_config.TextColumn("Image A"),
            "Image_B": st.column_config.TextColumn("Image B"),
            "Prediction": st.column_config.TextColumn("Classification"),
            "Hash_agreement": st.column_config.ProgressColumn(
                "Perceptual Hash Agreement", min_value=0, max_value=100, format="%.2f%%"
            ),
            "KNN_vote": st.column_config.ProgressColumn(
                "KNN Duplicate Vote", min_value=0, max_value=100, format="%.2f%%"
            ),
        },
    )

    if len(view):
        idx = st.selectbox(
            "Select an image pair for side-by-side inspection",
            view.index,
            format_func=lambda i: f'{df.loc[i, "Image_A"]}  ↔  {df.loc[i, "Image_B"]}   [{df.loc[i, "Prediction"]}]',
            key="pair_inspect_" + str(hash(signature)),
        )
        r = df.loc[idx]
        verdict_color = colors[classes.index(r.Prediction)]
        verdict_desc = descriptions[classes.index(r.Prediction)]

        st.markdown(
            f"""
<div class="verdict-banner" style="--verdict-color:{verdict_color};">
  <div>
    <div style="font-size:0.74rem;font-family:'JetBrains Mono',monospace;color:#94a3b8;text-transform:uppercase;letter-spacing:0.1em;">Pairwise Verdict</div>
    <div style="font-size:1.18rem;font-weight:700;color:#f8fafc;margin-top:2px;">{html.escape(r.Prediction)}</div>
    <div style="font-size:0.86rem;color:#cbd5e1;margin-top:2px;">{verdict_desc}</div>
  </div>
  <span class="verdict-pill">{html.escape(r.Prediction)}</span>
</div>
""",
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2, gap="large")
        for col, slot_label, img_idx in zip([col_a, col_b], ["IMAGE A", "IMAGE B"], [r.i, r.j]):
            raw_b = items[img_idx][1]
            fname = items[img_idx][0]
            with Image.open(BytesIO(raw_b)) as im_dim:
                w_px, h_px = im_dim.size
            b64_preview = _encode_thumb_b64(raw_b, max_size=(760, 560))
            with col:
                st.markdown(
                    f"""
<div class="compare-card">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
    <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#38bdf8;font-weight:600;">{slot_label}</span>
    <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#64748b;">{w_px}×{h_px}px · {_format_bytes(len(raw_b))}</span>
  </div>
  <div class="compare-img-box">
    <img src="data:image/jpeg;base64,{b64_preview}" alt="{html.escape(fname)}"/>
  </div>
  <div style="margin-top:10px;font-size:0.86rem;font-weight:600;color:#e2e8f0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="{html.escape(fname)}">
    {html.escape(fname)}
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        m_left, m_right = st.columns(2, gap="large")
        with m_left:
            st.markdown(
                f"""
<div class="signal-card">
  <div style="display:flex;justify-content:space-between;align-items:baseline;">
    <span style="font-size:0.88rem;font-weight:600;color:#e2e8f0;">Perceptual Hash Agreement</span>
    <span style="font-family:'JetBrains Mono',monospace;font-size:1.25rem;font-weight:700;color:#22d3ee;">{r.Hash_agreement:.2f}%</span>
  </div>
  <div class="signal-track"><div class="signal-fill" style="width:{min(max(r.Hash_agreement, 0), 100)}%;background:linear-gradient(90deg,#0284c7,#22d3ee);"></div></div>
  <p style="font-size:0.8rem;color:#94a3b8;margin:0;line-height:1.45;">
    Measures similarity between compact visual fingerprints. Heavy cropping or rotation can lower this score even when images share a source.
  </p>
</div>
""",
                unsafe_allow_html=True,
            )
        with m_right:
            st.markdown(
                f"""
<div class="signal-card">
  <div style="display:flex;justify-content:space-between;align-items:baseline;">
    <span style="font-size:0.88rem;font-weight:600;color:#e2e8f0;">KNN Duplicate Vote</span>
    <span style="font-family:'JetBrains Mono',monospace;font-size:1.25rem;font-weight:700;color:#a78bfa;">{r.KNN_vote:.2f}%</span>
  </div>
  <div class="signal-track"><div class="signal-fill" style="width:{min(max(r.KNN_vote, 0), 100)}%;background:linear-gradient(90deg,#6366f1,#a78bfa);"></div></div>
  <p style="font-size:0.8rem;color:#94a3b8;margin:0;line-height:1.45;">
    Proportion of nearest neighbors voting duplicate in feature space. Multi-scale geometric verification can override this vote for the final decision.
  </p>
</div>
""",
                unsafe_allow_html=True,
            )

        st.markdown(
            """
<div style="margin-top:10px;padding:11px 16px;border-radius:12px;background:rgba(15,23,42,0.65);border:1px solid rgba(148,163,184,0.16);font-size:0.8rem;color:#94a3b8;">
  <strong style="color:#cbd5e1;">Note on Metric Interpretation:</strong> Perceptual hash agreement and KNN duplicate vote are independent diagnostic indicators, not calibrated prediction probabilities.
</div>
""",
            unsafe_allow_html=True,
        )

# === TAB 2: DUPLICATE GROUPS ===
with tab_groups:
    st.markdown(
        """
<div class="glass-card" style="margin-bottom:14px;">
  <div class="section-eyebrow">Connected Component Clusters</div>
  <h3 class="section-title">Grouped Duplicate & Near-Duplicate Collections</h3>
  <p class="section-sub">
    Groups link images connected by one or more Exact or Near Duplicate matches. Because grouping uses connected components, transitive links can connect images that were not directly paired. No files are ever deleted automatically.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )

    if not groups:
        st.info("No duplicate groups were formed — all analyzed images appear distinct.")
    else:
        for k, g in enumerate(groups):
            group_names = [items[idx_g][0] for idx_g in g]
            group_subdf = df[(df.i.isin(g)) & (df.j.isin(g)) & (df.Prediction != "Different")]
            exact_in_grp = int((group_subdf.Prediction == "Exact duplicate").sum())
            near_in_grp = int((group_subdf.Prediction == "Near duplicate").sum())

            cards_g = []
            for img_idx in g:
                fname = items[img_idx][0]
                raw_b = items[img_idx][1]
                b64 = _encode_thumb_b64(raw_b, max_size=(340, 240))
                cards_g.append(
                    f'<div class="thumb-card">'
                    f'<div class="thumb-frame"><img src="data:image/jpeg;base64,{b64}" alt="{html.escape(fname)}" loading="lazy"/></div>'
                    f'<div class="thumb-meta"><div class="thumb-name" title="{html.escape(fname)}">{html.escape(fname)}</div>'
                    f'<div class="thumb-size">{_format_bytes(len(raw_b))}</div></div></div>'
                )

            st.markdown(
                f"""
<div class="glass-card" style="margin-bottom:14px;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:8px;">
    <div>
      <span class="section-eyebrow">Cluster #{k + 1}</span>
      <h4 style="margin:0;font-size:1.12rem;color:#f8fafc;">Group {k + 1} · {len(g)} Linked Images</h4>
    </div>
    <div style="display:flex;gap:8px;font-family:'JetBrains Mono',monospace;font-size:0.75rem;">
      <span style="padding:4px 10px;border-radius:999px;background:rgba(52,211,153,0.14);color:#34d399;border:1px solid rgba(52,211,153,0.35);">{exact_in_grp} Exact Links</span>
      <span style="padding:4px 10px;border-radius:999px;background:rgba(167,139,250,0.14);color:#a78bfa;border:1px solid rgba(167,139,250,0.35);">{near_in_grp} Near Links</span>
    </div>
  </div>
  <div class="thumb-grid">{"".join(cards_g)}</div>
</div>
""",
                unsafe_allow_html=True,
            )
            with st.expander(f"Group {k + 1} Pairwise Link Details ({len(group_subdf)} matching edges)"):
                st.caption(f"Member files: {', '.join(group_names)}")
                if len(group_subdf):
                    st.dataframe(
                        group_subdf[["Image_A", "Image_B", "Prediction", "Hash_agreement", "KNN_vote"]],
                        hide_index=True,
                        use_container_width=True,
                    )

# === TAB 3: EVALUATION & REPORT ===
with tab_eval:
    st.markdown(
        """
<div class="glass-card" style="margin-bottom:14px;">
  <div class="section-eyebrow">Model Validation & Export</div>
  <h3 class="section-title">Evaluation Metrics & Downloadable Report</h3>
  <p class="section-sub">
    Export the full pairwise prediction table as CSV. When ground-truth labels are available (automatically in Benchmark modes, or via manual annotation for personal uploads), classification metrics and the confusion matrix appear below.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.download_button(
        "Download Pairwise Predictions (CSV)",
        df.to_csv(index=False),
        "predictions.csv",
        "text/csv",
        type="primary",
    )

    if mode != "Upload images":
        labels = pd.read_csv(folder / "image_labels.csv").set_index("filename").family
        actual = [int(labels[x] == labels[y]) for x, y in zip(df.Image_A, df.Image_B)]
        evaldf = df.assign(Actual=actual)
    else:
        st.caption(
            "Personal uploads do not have ground-truth labels by default. Optionally label any pairs below to compute real evaluation metrics."
        )
        edit = df[["Image_A", "Image_B", "Prediction"]].copy()
        edit["Actual"] = "Unknown"
        edit = st.data_editor(
            edit,
            disabled=["Image_A", "Image_B", "Prediction"],
            column_config={
                "Actual": st.column_config.SelectboxColumn(options=["Unknown", "Duplicate", "Different"])
            },
            hide_index=True,
            use_container_width=True,
            key="truth_" + str(hash(signature)),
        )
        evaldf = edit[edit.Actual != "Unknown"].copy()
        evaldf["Actual"] = (evaldf.Actual == "Duplicate").astype(int)

    if len(evaldf):
        y = evaldf.Actual
        p = (evaldf.Prediction != "Different").astype(int)

        acc = accuracy_score(y, p)
        prec = precision_score(y, p, zero_division=0)
        rec = recall_score(y, p, zero_division=0)
        f1 = f1_score(y, p, zero_division=0)
        bal_acc = balanced_accuracy_score(y, p) if len(set(y)) > 1 else acc

        cm = confusion_matrix(y, p, labels=[1, 0])
        tp, fn = int(cm[0, 0]), int(cm[0, 1])
        fp, tn = int(cm[1, 0]), int(cm[1, 1])
        correct_total = tp + tn
        incorrect_total = fp + fn

        metric_cards = [
            ("Accuracy", acc, "#22d3ee", "Share of all labeled pairs classified correctly."),
            ("Precision", prec, "#34d399", "When DUPLIX flags a duplicate, how often it is truly a duplicate."),
            ("Recall", rec, "#a78bfa", "Share of all true duplicate pairs successfully caught."),
            ("F1-Score", f1, "#38bdf8", "Harmonic balance between Precision and Recall."),
            ("Balanced Accuracy", bal_acc, "#fbbf24", "Average recall across both duplicate and different classes."),
        ]

        ring_html = []
        for m_name, m_val, m_col, m_tip in metric_cards:
            pct_num = m_val * 100
            ring_html.append(
                f'<div class="kpi-card" style="--accent-color:{m_col};">'
                f'<div style="display:flex;align-items:center;gap:14px;">'
                f'<div style="width:58px;height:58px;border-radius:50%;background:conic-gradient({m_col} {pct_num:.1f}%, rgba(148,163,184,0.15) 0);display:flex;align-items:center;justify-content:center;flex-shrink:0;">'
                f'<div style="width:44px;height:44px;border-radius:50%;background:#0b1224;display:flex;align-items:center;justify-content:center;font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;font-weight:700;color:#f8fafc;">{pct_num:.0f}%</div>'
                f"</div>"
                f'<div><div style="font-size:1.25rem;font-weight:800;color:#f8fafc;">{m_val:.1%}</div>'
                f'<div style="font-size:0.84rem;font-weight:600;color:{m_col};">{m_name}</div></div>'
                f"</div>"
                f'<div style="font-size:0.75rem;color:#94a3b8;margin-top:10px;line-height:1.4;">{m_tip}</div>'
                f"</div>"
            )
        st.markdown(
            f'<div class="kpi-grid" style="grid-template-columns:repeat(5,minmax(0,1fr));">{"".join(ring_html)}</div>',
            unsafe_allow_html=True,
        )

        cm_col, detail_col = st.columns([1, 1.35], gap="large")
        with cm_col:
            st.markdown(
                f"""
<div class="glass-card">
  <div class="section-eyebrow">Error Breakdown ({len(y)} Labeled Pairs)</div>
  <h4 style="margin:0 0 12px 0;color:#f8fafc;">Confusion Matrix</h4>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
    <div style="padding:14px;border-radius:12px;background:rgba(52,211,153,0.12);border:1px solid rgba(52,211,153,0.35);">
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#6ee7b7;">TRUE POSITIVE</div>
      <div style="font-size:1.65rem;font-weight:800;color:#ecfdf5;">{tp}</div>
      <div style="font-size:0.74rem;color:#a7f3d0;">Duplicates correctly detected</div>
    </div>
    <div style="padding:14px;border-radius:12px;background:rgba(251,113,133,0.12);border:1px solid rgba(251,113,133,0.35);">
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#fda4af;">FALSE NEGATIVE</div>
      <div style="font-size:1.65rem;font-weight:800;color:#fff1f2;">{fn}</div>
      <div style="font-size:0.74rem;color:#fecdd3;">Duplicates missed</div>
    </div>
    <div style="padding:14px;border-radius:12px;background:rgba(251,191,36,0.12);border:1px solid rgba(251,191,36,0.35);">
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#fde68a;">FALSE POSITIVE</div>
      <div style="font-size:1.65rem;font-weight:800;color:#fffbeb;">{fp}</div>
      <div style="font-size:0.74rem;color:#fef3c7;">Different pairs flagged</div>
    </div>
    <div style="padding:14px;border-radius:12px;background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.35);">
      <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#7dd3fc;">TRUE NEGATIVE</div>
      <div style="font-size:1.65rem;font-weight:800;color:#f0f9ff;">{tn}</div>
      <div style="font-size:0.74rem;color:#bae6fd;">Different pairs cleared</div>
    </div>
  </div>
  <div style="display:flex;justify-content:space-between;margin-top:12px;padding-top:10px;border-top:1px solid rgba(148,163,184,0.15);font-size:0.82rem;">
    <span style="color:#34d399;"><strong>{correct_total}</strong> Correct predictions</span>
    <span style="color:#fb7185;"><strong>{incorrect_total}</strong> Incorrect predictions</span>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )

        with detail_col:
            st.markdown(
                """
<div class="glass-card" style="margin-bottom:10px;">
  <div class="section-eyebrow">Pair-Level Audit</div>
  <h4 style="margin:0;color:#f8fafc;">Ground-Truth Comparison Table</h4>
</div>
""",
                unsafe_allow_html=True,
            )
            st.dataframe(
                evaldf.assign(Correct=np.asarray(y) == np.asarray(p)),
                hide_index=True,
                use_container_width=True,
            )
