import base64
import csv
import hashlib
import html
import io
import json
import os

from pathlib import Path
from time import perf_counter

import streamlit as st
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT / "models" / "checkpoints" / "efficientnet_b0_best.pth"
)

CLASS_MAPPING_PATH = (
    PROJECT_ROOT / "results" / "class_mapping.json"
)

# Ganti lokasi ini jika dataset berada di luar folder project.
FULL_DATASET_DIR = PROJECT_ROOT / "dataset" / "kvasir-dataset-v2"

DEMO_DATASET_DIR = PROJECT_ROOT / "assets" / "demo_dataset"

DATASET_DIR = (
    FULL_DATASET_DIR
    if FULL_DATASET_DIR.exists()
    else DEMO_DATASET_DIR
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

st.set_page_config(
    page_title="EndoAI | Endoscopy Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. HTML HELPERS
# ============================================================

def markup(content):
    clean = " ".join(
        line.strip()
        for line in content.splitlines()
        if line.strip()
    )
    st.markdown(clean, unsafe_allow_html=True)


def esc(value):
    return html.escape(str(value), quote=True)


def label(name):
    return (
        str(name)
        .replace("_", " ")
        .replace("-", " ")
        .title()
    )


def title(heading, sub):
    markup(
        f'<div class="panel-title">{esc(heading)}</div>'
        f'<div class="panel-sub">{esc(sub)}</div>'
    )


def empty(heading, sub, icon="+"):
    markup(
        f'<div class="empty">'
        f'<div class="empty-icon">{esc(icon)}</div>'
        f'<b>{esc(heading)}</b>'
        f'<small>{esc(sub)}</small>'
        f'</div>'
    )


# ============================================================
# 3. PREMIUM MEDICAL WEBSITE CSS
# ============================================================

markup("""
<style>

:root {
    --ink: #17394b;
    --muted: #597688;
    --blue: #2697d5;
    --teal: #007b8c;
    --green: #77d36c;
    --line: #dcebf1;
    --soft: #f3f9fc;
}


/* ============================================================
   GLOBAL BACKGROUND
   ============================================================ */

.stApp {
    color: var(--ink);
    font-family: "Segoe UI", Arial, sans-serif;

    background:
        radial-gradient(
            circle at 0% 5%,
            rgba(38,151,213,.13),
            transparent 30%
        ),
        radial-gradient(
            circle at 100% 30%,
            rgba(21,184,170,.09),
            transparent 35%
        ),
        radial-gradient(
            circle at 10% 75%,
            rgba(119,211,108,.08),
            transparent 40%
        ),
        linear-gradient(
            145deg,
            #f4faff,
            #ffffff 45%,
            #edf7fb
        );

    background-attachment: fixed;
}

[data-testid="stHeader"] {
    background: #ffffffdf;
    backdrop-filter: blur(12px);
}

[data-testid="stMain"],
[data-testid="stAppViewContainer"] {
    scroll-behavior: smooth;
}

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1480px;
    padding: 1.4rem 2.3rem 2rem;
}

.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,
.stApp [data-testid="stWidgetLabel"] p {
    color: var(--ink);
}

.stApp [data-testid="stCaptionContainer"] p {
    color: var(--muted);
}

[data-testid="stMarkdownContainer"] a {
    text-decoration: none;
}


/* ============================================================
   WHITE HEADER
   ============================================================ */

.brandbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    padding: 22px 25px;
    background: rgba(255,255,255,.95);
    border: 1px solid #e0eef4;
    border-radius: 20px 20px 0 0;
    backdrop-filter: blur(16px);
    box-shadow: 0 8px 28px rgba(19,81,112,.07);
}

.brand {
    display: flex;
    align-items: center;
    gap: 11px;
    font-size: 32px;
    font-weight: 850;
    letter-spacing: -1.7px;
    color: #218fd2;
}

.brand span {
    color: #58b96b;
}

.brand-icon {
    background: linear-gradient(135deg,#299fda,#70d17b);
    color: white;
    border-radius: 13px;
    width: 45px;
    height: 45px;
    display: grid;
    place-items: center;
    font-size: 25px;
    letter-spacing: 0;
    box-shadow:
        0 8px 22px rgba(38,151,213,.28),
        inset 0 1px 5px rgba(255,255,255,.4);
}

.brand-info {
    display: flex;
    gap: 15px;
    align-items: center;
    color: var(--muted);
    font-size: 13px;
}

.status {
    background: #edf8ee;
    border: 1px solid #d7efda;
    border-radius: 30px;
    color: #26783f;
    font-size: 12px;
    font-weight: 700;
    padding: 9px 13px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.status.warn {
    background: #fff8e7;
    color: #8b601a;
    border-color: #f4e2b8;
}

.dot {
    width: 9px;
    height: 9px;
    background: #62c96b;
    border-radius: 50%;
    display: inline-block;
    box-shadow: 0 0 0 0 #62c96b50;
    animation: pulse 2s infinite;
}

.status.warn .dot {
    background: #dfa34f;
    animation: none;
}


/* ============================================================
   BLUE NAVIGATION
   ============================================================ */

.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 15px;
    background: linear-gradient(
        110deg,#157bbb,#2697d5,#28a8d8
    );
    background-size: 200% 200%;
    padding: 12px 24px;
    min-height: 58px;
    box-shadow: 0 6px 20px #17638815;
    animation: moving-gradient 12s ease infinite;
}

.navlinks {
    display: flex;
    flex-wrap: wrap;
    gap: 23px;
    align-items: center;
}

.navlinks a {
    font-size: 13px;
    color: white !important;
    font-weight: 650;
    transition: opacity .2s;
}

.navlinks a:hover {
    opacity: .7;
}

.nav-cta {
    background: #75d16b;
    color: #164d32 !important;
    padding: 11px 18px;
    border-radius: 30px;
    font-size: 13px;
    font-weight: 800;
    flex-shrink: 0;
    box-shadow: 0 5px 15px rgba(0,0,0,.12);
    transition: transform .3s;
}

.nav-cta:hover {
    transform: translateY(-3px);
}


/* ============================================================
   ANIMATED HERO SECTION
   ============================================================ */

.hero {
    position: relative;
    overflow: hidden;
    isolation: isolate;
    min-height: 540px;
    display: grid;
    grid-template-columns: 1fr .95fr;
    gap: 30px;
    align-items: center;
    padding: 50px 42px 55px;
    border-radius: 0 0 28px 28px;

    background:
        linear-gradient(
            90deg,
            rgba(255,255,255,.025) 1px,
            transparent 1px
        ),
        linear-gradient(
            0deg,
            rgba(255,255,255,.025) 1px,
            transparent 1px
        ),
        linear-gradient(
            120deg,
            #064455 0%,
            #006f88 48%,
            #12a4ae 100%
        );

    background-size: 35px 35px,35px 35px,100% 100%;

    box-shadow: 0 25px 60px rgba(6,68,85,.18);
}

.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    z-index: -1;
    background:
        radial-gradient(
            circle at 75% 20%,
            #65e4d250,
            transparent 40%
        ),
        radial-gradient(
            circle at 15% 90%,
            #2697d550,
            transparent 35%
        );
    animation: glow 7s ease-in-out infinite alternate;
    pointer-events: none;
}

.hero::after {
    content: "";
    position: absolute;
    width: 530px;
    height: 530px;
    border: 1px solid #ffffff25;
    border-radius: 50%;
    right: -180px;
    top: -160px;
    box-shadow:
        0 0 0 40px #ffffff08,
        0 0 0 85px #ffffff06,
        0 0 0 130px #ffffff04;
    z-index: -1;
    pointer-events: none;
    animation: orbit-pulse 9s ease-in-out infinite;
}

.hero-copy {
    position: relative;
    z-index: 2;
    animation: appear .85s ease-out both;
}

.eyebrow {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #bdece5;
    font-size: 12px;
    letter-spacing: 1.6px;
    font-weight: 750;
    text-transform: uppercase;
    margin-bottom: 14px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: clamp(34px,4.9vw,66px) !important;
    letter-spacing: -2px;
    font-weight: 850 !important;
    line-height: 1.07 !important;
    margin: 0 0 16px !important;
}

.hero h1 span {
    color: #a9f0ac;
    background: linear-gradient(
        90deg,#c7f7b6,#83ebca,#e2ffcf,#83ebca
    );
    background-size: 300% 300%;
    background-clip: text;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: moving-gradient 6s ease infinite;
}

.hero p {
    color: #e0f4f7 !important;
    font-size: 16px;
    line-height: 1.7;
    margin: 0 0 27px !important;
    max-width: 540px;
}

.actions {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    align-items: center;
}

.cta,
.secondary {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 14px 22px;
    border-radius: 30px;
    font-weight: 750;
    font-size: 14px;
    transition: transform .25s,box-shadow .25s;
}

.cta {
    position: relative;
    overflow: hidden;
    background: linear-gradient(95deg,#8de37a,#66c971);
    color: #164b30 !important;
    box-shadow: 0 9px 24px #003b4d38;
}

.cta::after {
    content: "";
    position: absolute;
    top: -25%;
    left: -70%;
    height: 150%;
    width: 35%;
    background: linear-gradient(
        90deg,transparent,#ffffffa6,transparent
    );
    transform: skewX(-22deg);
    animation: button-shine 5s ease infinite;
    pointer-events: none;
}

.secondary {
    background: #ffffff13;
    border: 1px solid #ffffff65;
    color: white !important;
}

.cta:hover,
.secondary:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 25px #003b4d38;
}

.hero-note {
    color: #cbebef;
    font-size: 12px;
    margin-top: 21px;
}


/* ============================================================
   HERO IMAGE & AUTOMATIC CAROUSEL
   ============================================================ */

.hero-art {
    position: relative;
    min-height: 400px;
    animation: appear 1s .15s ease both;
}

.photo {
    position: absolute;
    inset: 4px 24px 26px 20px;
    background: #e8f5f5;
    border: 6px solid #ffffffbf;
    border-radius: 30px;
    overflow: hidden;
    box-shadow:
        0 30px 60px rgba(0,36,47,.35),
        0 0 40px rgba(62,232,215,.13);
}

.photo img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    animation: zoom 15s ease-in-out infinite alternate;
}

.photo-tag {
    position: absolute;
    bottom: 13px;
    left: 13px;
    right: 13px;
    background: #003544b0;
    color: white;
    border-radius: 12px;
    padding: 9px 12px;
    font-size: 12px;
    backdrop-filter: blur(12px);
}

.hero-slides {
    position: relative;
    height: 100%;
    width: 100%;
    overflow: hidden;
}

.hero-slide {
    position: absolute;
    inset: 0;
    opacity: 0;
    animation: dataset-carousel 20s linear infinite;
}

.hero-slide img {
    height: 100%;
    width: 100%;
    object-fit: cover;
    animation: slow-image-zoom 20s ease-in-out infinite;
}

.carousel-backdrop {
    width: 100%;
    height: 100%;
    object-fit: cover;
}

.slide-description {
    position: absolute;
    bottom: 48px;
    right: 13px;
    left: 13px;
    padding: 13px 16px;
    background: rgba(5,47,61,.75);
    color: white;
    border: 1px solid #ffffff30;
    border-radius: 13px;
    backdrop-filter: blur(14px);
    font-size: 14px;
    font-weight: 750;
}

.hero-slides:hover .hero-slide,
.hero-slides:hover .hero-slide img {
    animation-play-state: paused;
}


/* ============================================================
   FLOATING MEMORY CARD & ANIMATED SCANNER
   ============================================================ */

.floating {
    position: absolute;
    right: 0;
    top: 15px;
    padding: 14px 17px;
    background: #fffffff0;
    border: 1px solid #e2f1f3;
    border-radius: 16px;
    color: #17394b;
    backdrop-filter: blur(18px);
    box-shadow: 0 15px 40px rgba(0,49,66,.22);
    animation: float 5s ease-in-out infinite;
}

.floating small {
    display: block;
    color: #587888;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: .9px;
}

.floating strong {
    font-size: 18px;
}

.scan-card {
    position: absolute;
    bottom: -6px;
    left: 0;
    width: 184px;
    background: #fffffff0;
    padding: 9px;
    border-radius: 18px;
    backdrop-filter: blur(18px);
    box-shadow: 0 15px 40px rgba(0,49,66,.22);
    animation: float 6s .45s ease-in-out infinite;
}

.scan-image {
    height: 116px;
    border-radius: 11px;
    overflow: hidden;
    position: relative;
    background: #e9f6fa;
}

.scan-image img {
    height: 100%;
    width: 100%;
    object-fit: cover;
    display: block;
}

.scan-image::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    top: 4%;
    height: 3px;
    background: #93ff90;
    box-shadow: 0 0 12px 3px #9aff9b80;
    animation: scan 3.7s ease-in-out infinite;
}

.scan-caption {
    font-size: 11px;
    color: #326173;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 6px;
    margin: 8px 2px 2px;
}

.placeholder {
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    color: #396a78;
    padding: 20px;
    font-size: 14px;
}


/* ============================================================
   STATISTICS CARDS
   ============================================================ */

.stats {
    margin: 18px 0 20px;
    display: grid;
    grid-template-columns: repeat(4,minmax(0,1fr));
    gap: 12px;
    padding: 12px 0;
}

.stat {
    position: relative;
    overflow: hidden;
    background: #ffffff;
    border: 1px solid #e1edf2;
    border-top: 3px solid #36a4d8;
    border-radius: 17px;
    padding: 20px;
    box-shadow: 0 7px 25px rgba(16,91,130,.07);
    transition: transform .3s,box-shadow .3s;
}

.stat:nth-child(2) {
    border-top-color: #13aaa8;
}

.stat:nth-child(3) {
    border-top-color: #55bfd9;
}

.stat:last-child {
    border-top-color: #76c96b;
}

.stat:hover {
    transform: translateY(-6px);
    box-shadow: 0 15px 32px rgba(16,91,130,.13);
}

.stat::before {
    content: "";
    position: absolute;
    width: 80px;
    height: 100%;
    left: -100px;
    top: 0;
    background: linear-gradient(
        90deg,transparent,#69cfea20,transparent
    );
    transform: skewX(-20deg);
    transition: left .7s;
    pointer-events: none;
}

.stat:hover::before {
    left: 110%;
}

.stat span {
    display: block;
    color: var(--muted);
    font-size: 12px;
    font-weight: 650;
}

.stat strong {
    display: block;
    color: #176388;
    font-size: clamp(18px,2.3vw,29px);
    font-weight: 850;
    letter-spacing: -.7px;
    margin: 5px 0;
    overflow-wrap: anywhere;
}

.stat small {
    color: var(--muted);
    font-size: 11px;
}


/* ============================================================
   DATASET CLASS SHOWCASE
   ============================================================ */

.class-showcase {
    background: rgba(255,255,255,.90);
    border: 1px solid #e1edf3;
    border-radius: 26px;
    padding: 24px;
    margin-top: 15px;
    backdrop-filter: blur(20px);
    box-shadow: 0 10px 35px rgba(19,81,112,.06);
}

.showcase-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 15px;
    margin-bottom: 20px;
}

.showcase-header h2 {
    color: #17394b !important;
    font-size: 29px !important;
    font-weight: 850 !important;
    letter-spacing: -.9px;
    margin: 0 0 5px !important;
}

.showcase-header p {
    color: #69899a !important;
    font-size: 13px;
    margin: 0 !important;
}

.showcase-link {
    color: #137db9 !important;
    background: #eaf6fd;
    font-size: 13px;
    font-weight: 700;
    padding: 11px 16px;
    border-radius: 10px;
    flex-shrink: 0;
    transition: background .25s;
}

.showcase-link:hover {
    background: #d4edfb;
}

.class-grid {
    display: grid;
    grid-template-columns: repeat(4,minmax(0,1fr));
    gap: 15px;
}

.class-card {
    background: white;
    border: 1px solid #e1edf3;
    border-radius: 17px;
    overflow: hidden;
    box-shadow: 0 6px 18px rgba(20,91,130,.06);
    transition: transform .3s,box-shadow .3s,border-color .3s;
}

.class-card:hover {
    transform: translateY(-6px);
    border-color: #94d9e5;
    box-shadow: 0 15px 32px rgba(20,91,130,.13);
}

.class-picture {
    position: relative;
    overflow: hidden;
    width: 100%;
    aspect-ratio: 16/9;
    background: #eaf6fc;
}

.class-picture img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform .6s ease;
}

.class-card:hover .class-picture img {
    transform: scale(1.09);
}

.class-picture::after {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(transparent 50%,#003b4d25);
    pointer-events: none;
}

.class-content {
    padding: 14px 15px 16px;
}

.class-content b {
    display: block;
    color: #17455c;
    font-size: 14px;
    line-height: 1.5;
    overflow-wrap: anywhere;
}

.class-content small {
    display: block;
    margin-top: 4px;
    color: #7492a0;
    font-size: 12px;
}

.local-data-note {
    color: #6b8797;
    font-size: 11px;
    line-height: 1.6;
    margin-top: 15px;
}


/* ============================================================
   SECTION HEADINGS
   ============================================================ */

.section {
    padding: 35px 0 15px;
    scroll-margin-top: 80px;
}

.section h2 {
    color: #17394b !important;
    font-size: clamp(25px,3.1vw,39px) !important;
    font-weight: 850 !important;
    letter-spacing: -1px;
    margin: 0 0 6px !important;
}

.section p {
    color: var(--muted) !important;
    font-size: 15px;
    line-height: 1.55;
    margin: 0 !important;
}


/* ============================================================
   WORKFLOW CARDS
   ============================================================ */

.step-grid {
    display: grid;
    grid-template-columns: repeat(3,minmax(0,1fr));
    gap: 14px;
}

.step {
    position: relative;
    overflow: hidden;
    background: linear-gradient(145deg,#ffffff,#f4fbff);
    border: 1px solid #dfeef5;
    padding: 22px;
    border-radius: 19px;
    box-shadow: 0 8px 28px rgba(19,81,112,.06);
    transition: transform .25s,box-shadow .25s;
}

.step::after {
    content: "";
    position: absolute;
    width: 120px;
    height: 120px;
    right: -60px;
    bottom: -65px;
    background: #e1f5fb;
    border-radius: 50%;
    pointer-events: none;
}

.step:hover {
    transform: translateY(-7px);
    box-shadow: 0 16px 35px rgba(19,81,112,.12);
}

.step span {
    display: grid;
    place-items: center;
    width: 45px;
    height: 45px;
    border-radius: 13px;
    background: #e7f5ff;
    color: #198ac7;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 15px;
}

.step b {
    display: block;
    color: var(--ink);
    font-size: 18px;
    margin-bottom: 6px;
}

.step small {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
    display: block;
}


/* ============================================================
   CLASSIFICATION PANEL
   ============================================================ */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg,#ffffff,#fcfeff);
    border-color: #dcebf2 !important;
    border-radius: 24px !important;
    box-shadow: 0 10px 28px rgba(20,91,130,.07);
}

[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 4px;
}

.panel-title {
    font-size: 23px;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -.7px;
    margin-bottom: 5px;
}

.panel-sub {
    font-size: 13px;
    color: #7290a0;
    line-height: 1.6;
    margin-bottom: 12px;
}

[data-testid="stFileUploader"] section {
    background: #f1f9ff !important;
    border: 1.5px dashed #91c8e6 !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploader"] section *,
[data-testid="stFileUploaderFile"] * {
    color: var(--ink) !important;
}

[data-testid="stFileUploader"] section button {
    background: #ffffff !important;
    border: 1px solid #c9e1ef !important;
}

.stButton button[kind="primary"],
.stButton button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(
        100deg,#238cd0,#0395a7
    ) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 13px !important;
    min-height: 48px;
    font-weight: 750;
    box-shadow: 0 7px 19px #1b8caf24;
}

.stButton button[kind="primary"] p,
.stButton button[data-testid="stBaseButton-primary"] p {
    color: #ffffff !important;
}

.stButton button:disabled {
    opacity: .55;
    box-shadow: none !important;
}

.stDownloadButton button {
    background: #f4fbff !important;
    border: 1px solid #d4e9f4 !important;
    border-radius: 11px !important;
}

.stDownloadButton button p {
    color: #176388 !important;
}

[data-testid="stImage"] img {
    border-radius: 14px;
}


/* ============================================================
   EMPTY STATE & IMAGE DETAILS
   ============================================================ */

.empty {
    min-height: 250px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;

    background:
        radial-gradient(
            circle at 50% 30%,
            #d9effa,
            transparent 70%
        ),
        #f4faff;

    border: 1px dashed #d4e8ee;
    border-radius: 18px;
    padding: 20px;
}

.empty-icon {
    width: 58px;
    height: 58px;
    border-radius: 18px;
    background: #e0f0fb;
    color: #238dcd;
    display: grid;
    place-items: center;
    font-size: 28px;
    font-weight: 800;
    margin-bottom: 12px;
    box-shadow: 0 7px 22px rgba(36,141,200,.15);
}

.empty b {
    color: var(--ink);
    font-size: 16px;
}

.empty small {
    color: var(--muted);
    font-size: 13px;
    max-width: 270px;
    line-height: 1.6;
    margin-top: 7px;
}

.file-meta {
    background: #f2f9fd;
    border-radius: 12px;
    padding: 12px;
    font-size: 12px;
    color: var(--muted);
    overflow-wrap: anywhere;
}

.file-meta b {
    display: block;
    color: var(--ink);
    font-size: 13px;
    margin-bottom: 4px;
}


/* ============================================================
   PREDICTION RESULT
   ============================================================ */

.result {
    background: linear-gradient(135deg,#e9f6ff,#e1f8ed);
    border: 1px solid #cce9ee;
    border-radius: 20px;
    padding: 24px;
    box-shadow: 0 7px 22px rgba(20,91,130,.06);
    animation: appear .6s ease;
}

.result small {
    color: #26768d;
    font-size: 11px;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-weight: 800;
}

.result h3 {
    font-size: clamp(24px,3vw,36px) !important;
    color: #145b76 !important;
    line-height: 1.2;
    letter-spacing: -.8px;
    margin: 9px 0 3px !important;
    overflow-wrap: anywhere;
}

.raw-label {
    color: #587788;
    font-size: 12px;
}

.conf {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    color: #246d83;
    font-size: 14px;
    margin-top: 19px;
    gap: 10px;
}

.conf strong {
    color: #1486b7;
    font-size: 32px;
}

.track {
    height: 10px;
    background: #dbe9ef;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 8px;
}

.fill {
    height: 100%;
    background: linear-gradient(
        90deg,#2296db,#12aaae,#83d16d
    );
    border-radius: 20px;
    transform-origin: left;
    animation: grow .85s cubic-bezier(.16,1,.3,1) both;
}

.mini {
    display: grid;
    grid-template-columns: repeat(2,minmax(0,1fr));
    gap: 10px;
    margin-top: 12px;
}

.mini div {
    border: 1px solid var(--line);
    border-radius: 13px;
    padding: 12px;
    background: #fafeff;
}

.mini small {
    display: block;
    color: var(--muted);
    font-size: 12px;
}

.mini strong {
    font-size: 20px;
    color: var(--ink);
}

.prob {
    margin: 0 0 13px;
}

.prob-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    color: var(--ink);
    font-size: 13px;
}

.prob-head span {
    overflow-wrap: anywhere;
    min-width: 0;
}

.prob-head b {
    color: #1787ba;
    flex-shrink: 0;
}

.prob:not(.top) .fill {
    background: linear-gradient(
        90deg,#91c5e9,#89d4c7
    );
}

.note {
    background: #f1f8fc;
    color: #456c80;
    border: 1px solid #dbeaf2;
    padding: 13px 15px;
    border-radius: 12px;
    line-height: 1.6;
    font-size: 12px;
}


/* ============================================================
   INTERACTIVE PREPROCESSING LABORATORY
   ============================================================ */

.lab-banner {
    position: relative;
    overflow: hidden;
    padding: 27px;
    border-radius: 24px;
    margin-top: 25px;
    margin-bottom: 13px;
    scroll-margin-top: 80px;

    background:
        radial-gradient(
            circle at 90% 20%,
            rgba(100,223,209,.4),
            transparent 40%
        ),
        linear-gradient(
            110deg,#104f68,#007d8f
        );

    color: white;
    box-shadow: 0 12px 30px rgba(16,91,130,.12);
}

.lab-banner h2 {
    color: white !important;
    font-size: 32px !important;
    letter-spacing: -.9px;
    font-weight: 850 !important;
    margin: 0 0 8px !important;
}

.lab-banner p {
    color: #d7f1f5 !important;
    font-size: 14px;
    line-height: 1.7;
    max-width: 650px;
}

.lab-banner::after {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    right: -65px;
    bottom: -140px;
    border: 1px solid #ffffff35;
    border-radius: 50%;
    box-shadow:
        0 0 0 25px #ffffff0a,
        0 0 0 55px #ffffff08;
    animation: orbit-pulse 7s ease-in-out infinite;
}

.lab-process {
    display: grid;
    grid-template-columns: repeat(3,minmax(0,1fr));
    align-items: center;
    gap: 15px;
    padding: 15px 0;
}

.process-node {
    position: relative;
    padding: 17px;
    background: linear-gradient(135deg,#ffffff,#edf8ff);
    border: 1px solid #dcebf3;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0 8px 22px rgba(16,91,130,.07);
    animation: node-glow 6s ease infinite;
}

.process-node:nth-child(2) {
    animation-delay: 2s;
}

.process-node:nth-child(3) {
    animation-delay: 4s;
}

.process-node b {
    display: block;
    color: #16789f;
    font-size: 15px;
    margin-bottom: 5px;
}

.process-node small {
    color: #6a8999;
    font-size: 12px;
}

.image-label {
    text-align: center;
    background: #f0f9ff;
    color: #247da3;
    font-size: 13px;
    font-weight: 700;
    border-radius: 10px;
    padding: 9px 12px;
    margin-bottom: 8px;
}


/* ============================================================
   TENSOR INSPECTOR
   ============================================================ */

.tensor-grid {
    display: grid;
    grid-template-columns: repeat(3,minmax(0,1fr));
    gap: 12px;
    margin: 12px 0;
}

.tensor-card {
    padding: 18px 15px;
    border: 1px solid #deedf5;
    border-radius: 16px;
    background: #ffffff;
    box-shadow: 0 6px 22px rgba(16,91,130,.06);
    transition: transform .3s;
}

.tensor-card:hover {
    transform: translateY(-4px);
}

.tensor-card.red {
    border-top: 3px solid #ee7777;
}

.tensor-card.green {
    border-top: 3px solid #6acb8b;
}

.tensor-card.blue {
    border-top: 3px solid #54a7e6;
}

.tensor-card small {
    display: block;
    font-size: 12px;
    color: #708a9b;
}

.tensor-card strong {
    display: block;
    font-size: 25px;
    color: #17455a;
    font-weight: 850;
    margin: 6px 0;
    animation: appear .7s ease-out both;
}


/* ============================================================
   MODEL METHODOLOGY
   ============================================================ */

.method {
    border: 1px solid var(--line);
    background: #f4fafd;
    border-radius: 14px;
    padding: 15px;
    min-height: 110px;
}

.method b {
    display: block;
    color: #1685b8;
    font-size: 14px;
    margin-bottom: 7px;
}

.method small {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.55;
}


/* ============================================================
   PERSONAL FOOTER
   ============================================================ */

.footer {
    background:
        radial-gradient(
            circle at 85% 0%,
            #26b3bc40,
            transparent 55%
        ),
        linear-gradient(120deg,#103b50,#006f83);

    border-radius: 22px;
    border-top: 4px solid #79d374;
    padding: 36px 32px;
    display: flex;
    justify-content: space-between;
    gap: 24px;
    align-items: center;
    flex-wrap: wrap;
    margin-top: 34px;
    color: #d9f1f4;
    box-shadow: 0 12px 35px rgba(20,91,112,.12);
}

.footer strong {
    display: block;
    font-size: 19px;
    color: #ffffff;
    line-height: 1.4;
}

.footer small {
    display: block;
    font-size: 12px;
    line-height: 1.6;
    color: #d9f1f4;
}

.footer a {
    color: #b6efa8 !important;
    font-size: 13px;
}


/* ============================================================
   ALL ANIMATIONS
   ============================================================ */

@keyframes appear {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes float {
    0%,100% {
        transform: translateY(0);
    }
    50% {
        transform: translateY(-10px);
    }
}

@keyframes pulse {
    70% {
        box-shadow: 0 0 0 8px #62c96b00;
    }
    100% {
        box-shadow: 0 0 0 0 #62c96b00;
    }
}

@keyframes scan {
    0%,100% {top:4%;}
    50% {top:94%;}
}

@keyframes zoom {
    from {transform:scale(1);}
    to {transform:scale(1.08);}
}

@keyframes glow {
    from {
        transform:scale(1);
        opacity:.7;
    }
    to {
        transform:scale(1.15);
        opacity:1;
    }
}

@keyframes grow {
    from {transform:scaleX(0);}
    to {transform:scaleX(1);}
}

@keyframes moving-gradient {
    0%,100% {background-position:0% 50%;}
    50% {background-position:100% 50%;}
}

@keyframes orbit-pulse {
    0%,100% {
        transform:scale(.94);
        opacity:.7;
    }
    50% {
        transform:scale(1.05);
        opacity:1;
    }
}

@keyframes dataset-carousel {
    0% {opacity:0;}
    4% {opacity:1;}
    24% {opacity:1;}
    29%,100% {opacity:0;}
}

@keyframes slow-image-zoom {
    0%,100% {transform:scale(1);}
    50% {transform:scale(1.08);}
}

@keyframes button-shine {
    0%,50% {left:-70%;}
    75%,100% {left:150%;}
}

@keyframes node-glow {
    0%,100% {
        border-color:#dcebf3;
        box-shadow:0 8px 22px rgba(16,91,130,.07);
    }
    30% {
        border-color:#4ecbba;
        box-shadow:0 0 24px rgba(78,203,186,.20);
    }
}


/* ============================================================
   SCROLL REVEAL
   ============================================================ */

@supports(animation-timeline:view()) {

    .step,
    .class-card {
        animation: appear .7s ease both;
        animation-timeline: view();
        animation-range: entry 0% cover 22%;
    }

}


/* ============================================================
   RESPONSIVE TABLET
   ============================================================ */

@media(max-width:1050px) {

    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 1.5rem 1.8rem;
    }

    .hero {
        padding: 35px 28px;
        gap: 20px;
    }

    .hero-art {
        min-height: 360px;
    }

    .class-grid {
        grid-template-columns: repeat(2,minmax(0,1fr));
    }

}


/* ============================================================
   RESPONSIVE MOBILE
   ============================================================ */

@media(max-width:760px) {

    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding: 3rem 1rem 1.5rem;
    }

    .brandbar {
        padding: 14px;
        flex-wrap: wrap;
    }

    .brand {
        font-size: 27px;
    }

    .navbar {
        padding: 13px;
        align-items: flex-start;
        flex-wrap: wrap;
    }

    .navlinks {
        gap: 12px;
    }

    .navlinks a {
        font-size: 12px;
    }

    .hero {
        grid-template-columns: 1fr;
        padding: 27px 18px;
        min-height: 0;
    }

    .hero h1 {
        font-size: 42px !important;
        letter-spacing: -1px;
    }

    .hero-art {
        min-height: 330px;
    }

    .scan-card {
        width: 141px;
    }

    .scan-image {
        height: 90px;
    }

    .floating {
        padding: 10px;
    }

    .floating strong {
        font-size: 14px;
    }

    .stats {
        grid-template-columns: 1fr 1fr;
        padding: 12px 4px;
    }

    .stat {
        padding: 14px;
    }

    .showcase-header {
        flex-wrap: wrap;
    }

    .class-showcase {
        padding: 15px;
    }

    .class-grid {
        grid-template-columns: repeat(2,minmax(0,1fr));
        gap: 10px;
    }

    .step-grid,
    .lab-process {
        grid-template-columns: 1fr;
    }

    .tensor-grid {
        gap: 7px;
    }

    .tensor-card {
        padding: 10px;
    }

    .tensor-card strong {
        font-size: 18px;
    }

    .footer {
        padding: 23px;
    }

}


/* ACCESSIBILITY */

@media(prefers-reduced-motion:reduce) {

    .hero-slide {
        display: none;
    }

    *,
    *::after,
    *::before {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
        transition: none !important;
    }

}

</style>
""")


# ============================================================
# 4. LOAD ORIGINAL CLASS MAPPING
# ============================================================

@st.cache_data
def load_class_mapping():
    with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# 5. LOAD ORIGINAL MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    class_mapping = load_class_mapping()

    model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        len(class_mapping)
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# 6. ORIGINAL PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(MEAN, STD)

])


# ============================================================
# 7. ORIGINAL PREDICTION
# ============================================================

def predict_image(image, model, class_mapping):

    image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(outputs, dim=1)

    index_to_class = {
        int(index): name
        for name, index in class_mapping.items()
    }

    scores = probabilities[0].cpu().tolist()

    ranked = sorted(
        [
            (index_to_class[i], scores[i] * 100)
            for i in range(len(scores))
        ],
        key=lambda x: x[1],
        reverse=True
    )

    return ranked


# ============================================================
# 8. MODEL STATUS
# ============================================================

try:

    mapping = load_class_mapping()

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Class mapping tidak valid.")

    class_names = tuple(
        sorted(
            mapping,
            key=lambda name: int(mapping[name])
        )
    )

    mapping_error = None

except Exception as error:

    mapping = {}

    class_names = ()

    mapping_error = str(error)


ready = (
    MODEL_PATH.is_file()
    and mapping_error is None
)

device = (
    "GPU (CUDA)"
    if DEVICE.type == "cuda"
    else "CPU"
)


# ============================================================
# 9. AUTOMATIC LOCAL DATASET INDEXING
# ============================================================

def normalize_name(name):

    return "".join(
        ch for ch in str(name).lower()
        if ch.isalnum()
    )


@st.cache_data(show_spinner=False)
def index_dataset(root, names):

    grouped = {
        name: []
        for name in names
    }

    lookup = {
        normalize_name(name): name
        for name in names
    }

    skip = {
        "models",
        "results",
        "checkpoints",
        "venv",
        ".venv",
        "__pycache__",
        "node_modules"
    }

    if not names or not Path(root).is_dir():
        return grouped

    for directory, dirs, files in os.walk(root):

        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".")
            and d.lower() not in skip
        )

        match = next(
            (
                lookup[normalize_name(part)]
                for part in reversed(Path(directory).parts)
                if normalize_name(part) in lookup
            ),
            None
        )

        if match is None:
            continue

        for filename in sorted(files):

            if Path(filename).suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".webp", ".bmp"
            }:
                grouped[match].append(
                    str(Path(directory) / filename)
                )

    return grouped


grouped = index_dataset(
    str(DATASET_DIR),
    class_names
)

dataset_classes = [
    name
    for name in class_names
    if grouped.get(name)
]

local_count = sum(
    len(paths)
    for paths in grouped.values()
)


# ============================================================
# 10. DATASET IMAGE ASSETS
# ============================================================

@st.cache_data(show_spinner=False)
def image_uri(path):

    with Image.open(path) as img:

        copy = img.convert("RGB")

        copy.thumbnail((1080, 760))

        buffer = io.BytesIO()

        copy.save(
            buffer,
            format="JPEG",
            quality=88
        )

    return (
        "data:image/jpeg;base64,"
        + base64.b64encode(buffer.getvalue()).decode()
    )


@st.cache_data(show_spinner=False)
def class_preview_uri(path):

    with Image.open(path) as img:

        preview = img.convert("RGB")

        preview.thumbnail((400, 280))

        buffer = io.BytesIO()

        preview.save(
            buffer,
            format="JPEG",
            quality=85
        )

    return (
        "data:image/jpeg;base64,"
        + base64.b64encode(buffer.getvalue()).decode()
    )


def choose_image(wanted):

    for name in [wanted] + dataset_classes:

        for path in grouped.get(name, [])[:5]:

            try:
                return image_uri(path), name

            except Exception:
                continue

    return None, None


hero_uri, hero_class = choose_image("polyps")

scan_uri, scan_class = choose_image("normal-pylorus")


hero_image = (

    f'<img src="{esc(hero_uri)}" '
    f'alt="Citra dataset {esc(label(hero_class))}">'

    if hero_uri

    else '<div class="placeholder">Dataset lokal belum ditemukan</div>'

)


scan_image = (

    f'<img src="{esc(scan_uri)}" '
    f'alt="Citra contoh {esc(label(scan_class))}">'

    if scan_uri

    else '<div class="placeholder">Belum ada citra</div>'

)


status_class = "" if ready else " warn"

status_label = (
    "File model tersedia"
    if ready
    else "Periksa file model"
)


# ============================================================
# 11. AUTOMATIC HERO CAROUSEL
# ============================================================

carousel_images = []

preferred_classes = [
    "polyps",
    "normal-pylorus",
    "esophagitis",
    "normal-cecum"
]

selected_classes = list(
    dict.fromkeys(
        preferred_classes + dataset_classes
    )
)

for class_name in selected_classes:

    for path in grouped.get(class_name, [])[:5]:

        try:

            uri = image_uri(path)

            carousel_images.append({
                "uri": uri,
                "class": class_name
            })

            break

        except Exception:
            continue

    if len(carousel_images) == 4:
        break


if len(carousel_images) == 4:

    slide_html = []

    for i, item in enumerate(carousel_images):

        slide_html.append(

            f'<div class="hero-slide" '
            f'style="animation-delay:{i * 5}s">'

            f'<img src="{esc(item["uri"])}" '
            f'alt="{esc(label(item["class"]))}">'

            f'<div class="slide-description">'
            f'{esc(label(item["class"]))}'
            f'</div>'

            f'</div>'

        )

    hero_image = (

        f'<div class="hero-slides">'

        f'<img class="carousel-backdrop" '
        f'src="{esc(carousel_images[0]["uri"])}" '
        f'alt="Citra dataset endoskopi">'

        f'{"".join(slide_html)}'

        f'</div>'

    )


# ============================================================
# 12. MAIN HEADER & LANDING PAGE
# ============================================================

markup(f"""

<header class="brandbar" id="home">

    <div class="brand">

        <div class="brand-icon">E+</div>

        <div>Endo<span>AI</span></div>

    </div>

    <div class="brand-info">

        <span>Endoscopy Image Classification</span>

        <div class="status{status_class}">

            <span class="dot"></span>

            {esc(status_label)}

        </div>

    </div>

</header>


<nav class="navbar">

    <div class="navlinks">

        <a href="#home">Beranda</a>

        <a href="#workflow">Cara kerja</a>

        <a href="#analysis">Analisis</a>

        <a href="#dataset">Dataset</a>

        <a href="#lab">Laboratory</a>

        <a href="#method">Model</a>

        <a href="#contact">Tentang</a>

    </div>

    <a class="nav-cta" href="#analysis">

        Mulai analisis ↗

    </a>

</nav>


<section class="hero">

    <div class="hero-copy">

        <div class="eyebrow">

            <span class="dot"></span>

            Medical image intelligence

        </div>

        <h1>

            Eksplorasi citra.<br>

            <span>Kenali kelasnya.</span>

        </h1>

        <p>

            EndoAI mengklasifikasikan citra endoskopi
            saluran pencernaan menggunakan EfficientNetB0.

            Temukan hasil prediksi, eksplorasi dataset,
            dan analisis preprocessing dalam satu
            medical intelligence workspace.

        </p>

        <div class="actions">

            <a class="cta" href="#analysis">

                Mulai analisis sekarang ↓

            </a>

            <a class="secondary" href="#dataset">

                Eksplorasi dataset

            </a>

        </div>

        <div class="hero-note">

            UAP Machine Learning ·
            Penggunaan akademik, bukan alat diagnosis.

        </div>

    </div>


    <div class="hero-art">

        <div class="photo">

            {hero_image}

            <div class="photo-tag">

                {"Galeri citra dataset asli"
                if hero_class
                else "Atur DATASET_DIR untuk menampilkan citra"}

            </div>

        </div>

        <div class="floating">

            <small>Model inferensi</small>

            <strong>EfficientNetB0</strong>

        </div>

        <div class="scan-card">

            <div class="scan-image">

                {scan_image}

            </div>

            <div class="scan-caption">

                <span class="dot"></span>

                Visualisasi pemindaian

            </div>

        </div>

    </div>

</section>


<div class="stats">

    <div class="stat">

        <span>Arsitektur</span>

        <strong>EfficientNetB0</strong>

        <small>PyTorch</small>

    </div>

    <div class="stat">

        <span>Kelas target</span>

        <strong>
            {len(class_names) if class_names else "—"}
        </strong>

        <small>Class mapping asli</small>

    </div>

    <div class="stat">

        <span>Gambar lokal terdeteksi</span>

        <strong>{local_count:,}</strong>

        <small>Folder berlabel yang terbaca</small>

    </div>

    <div class="stat">

        <span>Perangkat</span>

        <strong>{esc(device)}</strong>

        <small>Input {IMAGE_SIZE} × {IMAGE_SIZE} px</small>

    </div>

</div>

""")


st.caption(
    "Citra landing page berasal dari dataset lokal. "
    "Efek scanning merupakan animasi visual, bukan Grad-CAM."
)


# ============================================================
# 13. EIGHT-CLASS DATASET SHOWCASE
# ============================================================

class_cards = []

for class_name in class_names:

    paths = grouped.get(class_name, [])

    thumbnail = None

    for path in paths[:5]:

        try:

            thumbnail = class_preview_uri(path)

            break

        except Exception:

            continue

    if thumbnail:

        image_html = (
            f'<img src="{esc(thumbnail)}" '
            f'alt="{esc(label(class_name))}">'
        )

    else:

        image_html = (
            '<div class="placeholder">'
            'Citra tidak tersedia'
            '</div>'
        )

    class_cards.append(

        f'<div class="class-card">'

        f'<div class="class-picture">'
        f'{image_html}'
        f'</div>'

        f'<div class="class-content">'

        f'<b>{esc(label(class_name))}</b>'

        f'<small>{len(paths):,} gambar lokal</small>'

        f'</div>'

        f'</div>'

    )


markup(f"""

<section class="class-showcase">

    <div class="showcase-header">

        <div>

            <h2>Kenali kelas endoskopi</h2>

            <p>

                Eksplorasi {len(class_names)} kategori
                citra yang dipelajari oleh EfficientNetB0.

            </p>

        </div>

        <a class="showcase-link" href="#dataset">

            Buka galeri lengkap ↗

        </a>

    </div>


    <div class="class-grid">

        {"".join(class_cards)}

    </div>


    <div class="local-data-note">

        Gambar dan jumlah file diambil langsung dari
        folder dataset lokal. Jumlah file yang ditampilkan
        bukan metrik evaluasi model.

    </div>

</section>

""")


# ============================================================
# 14. ANIMATED WORKFLOW
# ============================================================

markup("""

<section class="section" id="workflow">

    <h2>Dari citra hingga hasil.</h2>

    <p>Tiga tahap untuk mencoba sistem klasifikasi.</p>

</section>


<div class="step-grid">

    <div class="step">

        <span>↑</span>

        <b>Masukkan gambar</b>

        <small>

            Unggah citra sendiri atau pilih
            salah satu kelas dataset lokal.

        </small>

    </div>


    <div class="step">

        <span>◎</span>

        <b>Proses dengan AI</b>

        <small>

            Gambar dinormalisasi, diproses oleh
            model terlatih, lalu dikonversi menjadi probabilitas.

        </small>

    </div>


    <div class="step">

        <span>↗</span>

        <b>Eksplorasi hasil</b>

        <small>

            Lihat kelas utama, probabilitas,
            waktu prediksi, dan unduh CSV.

        </small>

    </div>

</div>

""")


# ============================================================
# 15. CLASSIFICATION WORKSPACE
# ============================================================

markup("""

<section class="section" id="analysis">

    <h2>Ruang analisis citra</h2>

    <p>

        Uji model menggunakan gambar unggahan
        atau gambar dari dataset.

    </p>

</section>

""")


if not ready:

    with st.expander("Periksa konfigurasi model"):

        st.code(str(MODEL_PATH))

        st.code(str(CLASS_MAPPING_PATH))

        if mapping_error:

            st.caption(mapping_error)


left, right = st.columns(
    [1, 1.05],
    gap="large"
)

image = None

image_key = None

filename = ""

reference = None


# ============================================================
# 16. IMAGE UPLOAD & DATASET PICKER
# ============================================================

with left:

    with st.container(border=True):

        title(
            "Citra masukan",
            "Pilih sumber gambar yang ingin dianalisis."
        )

        options = ["Unggah gambar"] + (
            ["Contoh dataset"]
            if dataset_classes
            else []
        )

        source = st.radio(
            "Sumber gambar",
            options,
            horizontal=True,
            key="source"
        )

        raw = None


        try:

            if source == "Unggah gambar":

                uploaded = st.file_uploader(
                    "Pilih gambar",
                    type=["jpg", "jpeg", "png"],
                    key="upload"
                )

                if uploaded is not None:

                    raw = uploaded.getvalue()

                    filename = uploaded.name


            else:

                reference = st.selectbox(
                    "Kelas dataset",
                    dataset_classes,
                    format_func=label
                )

                paths = grouped[reference]

                if len(paths) > 1:

                    index = st.number_input(
                        "Nomor citra",
                        min_value=1,
                        max_value=len(paths),
                        value=1,
                        step=1,
                        key=f"index_{reference}"
                    )

                else:
                    index = 1

                path = Path(paths[int(index)-1])

                filename = path.name

                raw = path.read_bytes()

                st.caption(
                    f"Label folder: {label(reference)}"
                )


            if raw is not None:

                image_key = hashlib.sha256(
                    raw
                ).hexdigest()

                image = Image.open(
                    io.BytesIO(raw)
                ).convert("RGB")

                image.load()

                st.image(
                    image,
                    caption="Preview citra",
                    use_container_width=True
                )

                markup(

                    f'<div class="file-meta">'

                    f'<b>{esc(filename)}</b>'

                    f'{image.width} × {image.height} px · '

                    f'{len(raw)/1024:,.1f} KB'

                    f'</div>'

                )

            else:

                empty(
                    "Belum ada gambar",
                    "Pilih file atau contoh dataset "
                    "untuk menampilkan preview."
                )


        except Exception as error:

            st.error(
                f"Gambar tidak dapat dibaca: {error}"
            )

            image = None

            image_key = None


        result_key = (
            image_key,
            source,
            reference
        )


        if (

            image is None

            or st.session_state
            .get("endo_result", {})
            .get("key") != result_key

        ):

            st.session_state.pop(
                "endo_result",
                None
            )


        if st.button(

            "Analisis gambar",

            type="primary",

            use_container_width=True,

            disabled=image is None or not ready

        ):

            try:

                with st.spinner(
                    "EfficientNetB0 sedang menganalisis gambar..."
                ):

                    model = load_model()

                    started = perf_counter()

                    ranked = predict_image(
                        image,
                        model,
                        load_class_mapping()
                    )

                    elapsed = (
                        perf_counter() - started
                    ) * 1000


                st.session_state["endo_result"] = {

                    "key": result_key,

                    "ranked": ranked,

                    "ms": elapsed

                }


            except Exception as error:

                st.session_state.pop(
                    "endo_result",
                    None
                )

                st.error(
                    f"Analisis gagal: {error}"
                )


# ============================================================
# 17. PREDICTION RESULT PANEL
# ============================================================

result = st.session_state.get(
    "endo_result"
)

with right:

    with st.container(border=True):

        title(
            "Hasil analisis",
            "Prediksi model terhadap kelas yang dipelajari."
        )


        if not result:

            empty(
                "Menunggu analisis",
                "Tekan Analisis gambar untuk menampilkan hasil.",
                "◎"
            )


        else:

            ranked = result["ranked"]

            predicted, confidence = ranked[0]

            width = max(
                0,
                min(100, confidence)
            )


            markup(f"""

            <div class="result">

                <small>Prediksi utama</small>

                <h3>{esc(label(predicted))}</h3>

                <div class="raw-label">

                    {esc(predicted)}

                </div>

                <div class="conf">

                    <span>Probabilitas softmax</span>

                    <strong>{confidence:.2f}%</strong>

                </div>

                <div class="track">

                    <div
                        class="fill"
                        style="width:{width:.5f}%"
                    ></div>

                </div>

            </div>


            <div class="mini">

                <div>

                    <small>Waktu prediksi</small>

                    <strong>{result["ms"]:.1f} ms</strong>

                </div>

                <div>

                    <small>Kelas dievaluasi</small>

                    <strong>{len(ranked)}</strong>

                </div>

            </div>

            """)


            st.caption(
                "Waktu preprocessing dan inferensi, "
                "tanpa pemuatan checkpoint."
            )


            if reference is not None:

                if predicted == reference:

                    st.success(
                        f"Prediksi sesuai label folder: "
                        f"{label(reference)}"
                    )

                else:

                    st.info(
                        f"Label folder: {label(reference)}. "
                        "Prediksi berbeda dari label folder."
                    )


            st.markdown("#### Tiga prediksi teratas")


            for rank, (name, score) in enumerate(
                ranked[:3],
                1
            ):

                st.write(
                    f"{rank}. **{label(name)}** — {score:.2f}%"
                )


            markup("""

            <div class="note">

                <strong>Catatan:</strong>

                Probabilitas softmax bukan
                akurasi pengujian atau kepastian diagnosis.

            </div>

            """)


# ============================================================
# 18. ANIMATED CHART FUNCTION
# ============================================================

def draw_bars(values, total=100, percent=True):

    rows = []

    for i, (name, val) in enumerate(values):

        score = max(
            0,
            min(
                100,
                val / max(total, 1) * 100
            )
        )

        display = (
            f"{val:.2f}%"
            if percent
            else f"{int(val):,} gambar"
        )

        rows.append(

            f'<div class="prob{" top" if i == 0 else ""}">'

            f'<div class="prob-head">'

            f'<span>{esc(label(name))}</span>'

            f'<b>{display}</b>'

            f'</div>'

            f'<div class="track">'

            f'<div class="fill" '
            f'style="width:{score:.4f}%"></div>'

            f'</div>'

            f'</div>'

        )

    markup("".join(rows))


# ============================================================
# 19. PROBABILITY DISTRIBUTION & EXPORT
# ============================================================

if result:

    ranked = result["ranked"]

    with st.container(border=True):

        title(
            "Distribusi probabilitas",
            "Atur jumlah kelas yang ditampilkan. "
            "CSV selalu berisi seluruh kelas."
        )

        limit = (

            st.slider(
                "Jumlah kelas",
                1,
                len(ranked),
                len(ranked),
                key="topn"
            )

            if len(ranked) > 1

            else 1

        )

        draw_bars(ranked[:limit])

        buffer = io.StringIO()

        writer = csv.writer(buffer)

        writer.writerow([
            "rank",
            "class",
            "probability_percent"
        ])

        for rank, (name, score) in enumerate(
            ranked,
            1
        ):

            writer.writerow([
                rank,
                name,
                f"{score:.6f}"
            ])

        st.download_button(

            "Unduh seluruh hasil (CSV)",

            buffer.getvalue().encode("utf-8-sig"),

            file_name="endoai_prediction.csv",

            mime="text/csv",

            use_container_width=True

        )


# ============================================================
# 20. DATASET EXPLORER
# ============================================================

markup("""

<section class="section" id="dataset">

    <h2>Eksplorasi dataset</h2>

    <p>

        Distribusi file gambar lokal berdasarkan nama
        folder kelas yang sesuai class mapping.

    </p>

</section>

""")


with st.container(border=True):

    if not local_count:

        st.warning(
            "Dataset lokal belum ditemukan. "
            "Sesuaikan DATASET_DIR pada bagian konfigurasi. "
            "Upload gambar tetap dapat digunakan."
        )

        st.code(
            str(DATASET_DIR),
            language=None
        )

    else:

        title(
            "Distribusi gambar per kelas",
            f"{local_count:,} file terdeteksi pada "
            f"{len(dataset_classes)} kelas lokal."
        )

        counts = sorted(

            [
                (name, len(grouped[name]))
                for name in class_names
            ],

            key=lambda x: x[1],

            reverse=True

        )

        draw_bars(

            counts,

            total=max(
                count
                for _, count in counts
            ),

            percent=False

        )

        st.caption(
            "Panjang batang relatif terhadap kelas terbanyak. "
            "Jumlah ini adalah file lokal terdeteksi, "
            "bukan metrik dataset uji atau data unik."
        )

        st.divider()

        gallery_class = st.selectbox(
            "Lihat galeri kelas",
            dataset_classes,
            format_func=label,
            key="gallery"
        )

        paths = grouped[gallery_class]

        page_size = 4

        max_page = (
            (len(paths)-1)//page_size + 1
        )

        page = (

            st.number_input(
                "Halaman galeri",
                min_value=1,
                max_value=max_page,
                value=1,
                step=1,
                key=f"gallery_page_{gallery_class}"
            )

            if max_page > 1

            else 1

        )

        batch = paths[
            (int(page)-1)*page_size
            :
            int(page)*page_size
        ]

        for col, path in zip(
            st.columns(4),
            batch
        ):

            with col:

                try:

                    with Image.open(path) as img:

                        preview = img.convert("RGB")

                        preview.thumbnail((500, 400))

                    st.image(
                        preview,
                        caption=Path(path).name,
                        use_container_width=True
                    )

                except Exception:

                    st.caption("Citra tidak dapat dibaca.")


# ============================================================
# 21. INTERACTIVE PREPROCESSING LABORATORY
# ============================================================

markup("""

<section class="lab-banner" id="lab">

    <h2>Preprocessing Laboratory</h2>

    <p>

        Bandingkan citra asli dengan masukan model
        dan periksa statistik tensor hasil normalisasi.

    </p>

</section>


<div class="lab-process">

    <div class="process-node">

        <b>Original Image</b>

        <small>RGB image</small>

    </div>

    <div class="process-node">

        <b>Resize</b>

        <small>224 × 224 pixels</small>

    </div>

    <div class="process-node">

        <b>Normalization</b>

        <small>3-channel tensor</small>

    </div>

</div>

""")


with st.container(border=True):

    title(

        "Eksperimen citra",

        "Gunakan gambar dataset atau gambar yang sedang dianalisis."

    )


    lab_sources = []


    if image is not None:

        lab_sources.append(
            "Gambar yang sedang dianalisis"
        )


    if dataset_classes:

        lab_sources.append(
            "Citra dataset"
        )


    if not lab_sources:

        st.info(
            "Unggah gambar atau sesuaikan lokasi DATASET_DIR."
        )


    else:

        lab_source = st.radio(

            "Sumber gambar laboratory",

            lab_sources,

            horizontal=True,

            key="lab_source"

        )


        try:


            if lab_source == "Gambar yang sedang dianalisis":

                lab_image = image.copy()


            else:

                lab_class = st.selectbox(

                    "Pilih kelas laboratory",

                    dataset_classes,

                    format_func=label,

                    key="lab_class"

                )

                lab_paths = grouped[lab_class]

                lab_index = (

                    st.number_input(

                        "Nomor gambar laboratory",

                        min_value=1,

                        max_value=len(lab_paths),

                        value=1,

                        step=1,

                        key=f"lab_index_{lab_class}"

                    )

                    if len(lab_paths) > 1

                    else 1

                )

                with Image.open(

                    lab_paths[int(lab_index)-1]

                ) as selected_image:

                    lab_image = selected_image.convert("RGB")


            resized_image = transforms.Resize(

                (IMAGE_SIZE, IMAGE_SIZE)

            )(lab_image)


            lab_tensor = transform(lab_image)


            original_col, resized_col = st.columns(2)


            with original_col:

                markup(
                    '<div class="image-label">Original Image</div>'
                )

                st.image(

                    lab_image,

                    use_container_width=True

                )

                st.caption(

                    f"Resolusi asli: "

                    f"{lab_image.width} × {lab_image.height} px"

                )


            with resized_col:

                markup(
                    '<div class="image-label">Model Input</div>'
                )

                st.image(

                    resized_image,

                    use_container_width=True

                )

                st.caption(

                    f"Resolusi model: "

                    f"{IMAGE_SIZE} × {IMAGE_SIZE} px"

                )


            st.divider()


            # ==================================================
            # TENSOR INSPECTOR
            # ==================================================

            st.markdown("#### Tensor Inspector")

            st.write(
                f"**Tensor shape:** {tuple(lab_tensor.shape)}"
            )

            show_tensor = st.checkbox(

                "Tampilkan statistik tensor hasil normalisasi",

                value=True,

                key="tensor_inspector"

            )


            if show_tensor:

                channel_mean = lab_tensor.mean(

                    dim=(1, 2)

                ).tolist()


                channel_std = lab_tensor.std(

                    dim=(1, 2)

                ).tolist()


                colors = ["Red", "Green", "Blue"]

                cards = []


                for idx, color in enumerate(colors):

                    cards.append(

                        f'<div class="tensor-card {color.lower()}">'

                        f'<small>{color} channel mean</small>'

                        f'<strong>{channel_mean[idx]:.4f}</strong>'

                        f'<small>STD: {channel_std[idx]:.4f}</small>'

                        f'</div>'

                    )


                markup(

                    '<div class="tensor-grid">'

                    + "".join(cards)

                    + '</div>'

                )


                st.caption(

                    "Statistik tensor gambar pilihan setelah "
                    "normalisasi, bukan statistik seluruh dataset."

                )


        except Exception as error:

            st.error(

                f"Gagal menampilkan preprocessing: {error}"

            )


# ============================================================
# 22. MODEL METHODOLOGY
# ============================================================

markup("""

<section class="section" id="method">

    <h2>Di balik EfficientNetB0</h2>

    <p>

        Konfigurasi model dan preprocessing
        yang dipakai oleh kode asli.

    </p>

</section>

""")


with st.container(border=True):

    title(

        "Alur inferensi",

        "Checkpoint terlatih dimuat untuk "
        "melakukan klasifikasi satu citra."

    )


    steps = [

        (

            "RGB",

            "Citra dikonversi menjadi tiga kanal."

        ),

        (

            "Preprocessing",

            f"Resize {IMAGE_SIZE} × {IMAGE_SIZE}, "
            "tensor, normalisasi."

        ),

        (

            "EfficientNetB0",

            "Forward pass dalam mode evaluasi."

        ),

        (

            "Softmax",

            "Probabilitas seluruh kelas dihitung dan diurutkan."

        )

    ]


    for col, (name, detail) in zip(

        st.columns(4),

        steps

    ):

        with col:

            markup(

                f'<div class="method">'

                f'<b>{esc(name)}</b>'

                f'<small>{esc(detail)}</small>'

                f'</div>'

            )


    with st.expander(

        "Konfigurasi preprocessing dan artefak"

    ):

        st.table({

            "Parameter": [

                "Warna",

                "Input",

                "Mean RGB",

                "Std RGB",

                "Output"

            ],

            "Nilai": [

                "RGB",

                f"{IMAGE_SIZE} × {IMAGE_SIZE}",

                str(MEAN),

                str(STD),

                "Softmax"

            ]

        })

        st.write("Checkpoint model")

        st.code(str(MODEL_PATH))

        st.write("Class mapping")

        st.code(str(CLASS_MAPPING_PATH))


    st.caption(

        "Akurasi dan F1-score tidak ditampilkan karena "
        "hasil evaluasi asli dan checkpoint model pembanding "
        "belum disertakan."

    )


# ============================================================
# 23. FAQ
# ============================================================

markup("""

<section class="section" id="contact">

    <h2>Tentang EndoAI</h2>

    <p>Aplikasi demonstrasi UAP Machine Learning.</p>

</section>

""")


with st.expander("Apa arti probabilitas model?"):

    st.write(

        "Probabilitas softmax menunjukkan skor relatif "
        "model untuk setiap kelas. Ini bukan nilai akurasi "
        "penelitian atau kepastian diagnosis medis."

    )


with st.expander("Bagaimana jika dataset tidak muncul?"):

    st.write(

        "Sesuaikan DATASET_DIR di bagian konfigurasi "
        "dengan folder yang berisi subfolder nama kelas "
        "sesuai class_mapping.json. Kemudian restart Streamlit."

    )


with st.expander("Apakah model dilatih ulang saat analisis?"):

    st.write(

        "Tidak. Aplikasi hanya memuat checkpoint "
        "yang sudah dilatih, kemudian menjalankan inferensi."

    )


with st.expander("Apa fungsi Preprocessing Laboratory?"):

    st.write(

        "Laboratory memperlihatkan gambar asli, "
        "hasil resize yang menjadi input model, "
        "dan statistik tensor setelah normalisasi. "
        "Fitur ini tidak mengubah pipeline inferensi."

    )


with st.expander("Apakah efek scanning merupakan Grad-CAM?"):

    st.write(

        "Tidak. Efek scanning pada landing page "
        "merupakan animasi dekoratif antarmuka. "
        "Efek tersebut tidak merepresentasikan heatmap "
        "atau lokasi perhatian model."

    )


# ============================================================
# 24. PERSONAL FOOTER
# ============================================================

markup("""

<footer class="footer">

    <div>

        <strong>EndoAI</strong>

        <small>

            Endoscopy Image Classification ·
            UAP Machine Learning

        </small>

        <small>

            Untuk pembelajaran dan penelitian,
            bukan keputusan klinis.

        </small>

    </div>


    <div>

        <strong>

            Rizqullah Zuhayr Alfito Khan

        </strong>

        <small>

            NIM: 202310370311124

        </small>

        <small>

            Program Studi Informatika

        </small>

        <small>

            Universitas Muhammadiyah Malang

        </small>

    </div>


    <div>

        <a href="#home">

            Kembali ke atas ↑

        </a>

        <small>2026</small>

    </div>

</footer>

""")