import os
import io
import re
import html
import base64
import mimetypes
import numpy as np
import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps
from scipy import ndimage as ndi

# --- Optional heavy imports with safe fallback ---
try:
    import spacy
    from spacy.language import Language
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    BYT5_AVAILABLE = True
except ImportError:
    BYT5_AVAILABLE = False

try:
    import cv2
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False

try:
    import pytesseract
    from pytesseract import Output as TessOutput
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# 如果把模型传到 Hugging Face Hub，把这里改成 "你的用户名/仓库名"
BYT5_MODEL_PATH = "VickyGohhh/byt5-rojak-lemmatizer"
CURRENT_USER = "jiemin_10"


# ==============================================================================
# 1. PAGE CONFIG (Real Instagram Logo Icon) & AUTHENTIC INSTAGRAM LIGHT MODE CSS
# ==============================================================================
IG_ICON_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48">
  <defs>
    <radialGradient id="igGrad" cx="19.38" cy="42.035" r="44.899" gradientUnits="userSpaceOnUse">
      <stop offset="0" stop-color="#fd5"/>
      <stop offset=".328" stop-color="#ff543f"/>
      <stop offset=".348" stop-color="#fc5245"/>
      <stop offset=".504" stop-color="#e64771"/>
      <stop offset=".643" stop-color="#d53e91"/>
      <stop offset=".761" stop-color="#cc39a4"/>
      <stop offset=".841" stop-color="#c837ab"/>
    </radialGradient>
  </defs>
  <path fill="url(#igGrad)" d="M34.017,41.99l-20,0.019c-4.4,0.004-8.003-3.592-8.008-7.992l-0.019-20c-0.004-4.4,3.592-8.003,7.992-8.008l20-0.019c4.4-0.004,8.003,3.592,8.008,7.992l0.019,20C42.014,38.383,38.417,41.986,34.017,41.99z"/>
  <path fill="#fff" d="M24,31c-3.859,0-7-3.14-7-7s3.141-7,7-7s7,3.14,7,7S27.859,31,24,31z M24,19c-2.757,0-5,2.243-5,5s2.243,5,5,5s5-2.243,5-5S26.757,19,24,19z"/>
  <circle cx="31.5" cy="16.5" r="1.5" fill="#fff"/>
  <path fill="#fff" d="M30,37H18c-3.859,0-7-3.14-7-7V18c0-3.86,3.141-7,7-7h12c3.859,0,7,3.14,7,7v12C37,33.86,33.859,37,30,37z M18,13c-2.757,0-5,2.243-5,5v12c0,2.757,2.243,5,5,5h12c2.757,0,5-2.243,5-5V18c0-2.757-2.243-5-5-5H18z"/>
</svg>
""".strip()
IG_PAGE_ICON = "data:image/svg+xml;base64," + base64.b64encode(IG_ICON_SVG.encode("utf-8")).decode("utf-8")

st.set_page_config(
    page_title="Instagram",
    page_icon=IG_PAGE_ICON,
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Grand+Hotel&display=swap');

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.stApp {
    background-color: #EFEFEF;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

/* Mobile Phone Frame (430px centered) */
.block-container {
    max-width: 430px !important;
    min-height: calc(100vh - 40px) !important;
    height: auto !important;
    flex: 0 0 auto !important;
    background-color: #FFFFFF;
    border: 1px solid #DBDBDB;
    border-radius: 30px;
    box-shadow: 0 12px 35px rgba(0, 0, 0, 0.08);
    padding: 12px 14px 16px 14px !important;
    margin-top: 16px !important;
    margin-bottom: 24px !important;
}
div[data-testid="stHorizontalBlock"] {
    gap: 0.12rem !important;
    align-items: center !important;
}

/* Instagram Top Header */
.ig-logo {
    font-family: 'Grand Hotel', cursive;
    font-size: 32px;
    font-weight: 400;
    color: #000000;
    text-align: center;
    line-height: 1.2;
    margin-top: 2px;
    margin-bottom: 12px;
}

/* Slightly Larger, Tighter Story Circle Buttons (66px) */
div[class*="st-key-story_btn_"],
div[class*="st-key-story_btn_"] div[data-testid="stButton"] {
    display: flex !important;
    justify-content: center !important;
    width: 100% !important;
}
div[class*="st-key-story_btn_"] button[data-testid="stBaseButton-secondary"] {
    width: 66px !important;
    height: 66px !important;
    min-width: 66px !important;
    min-height: 66px !important;
    max-width: 66px !important;
    max-height: 66px !important;
    aspect-ratio: 1 / 1 !important;
    border-radius: 50% !important;
    padding: 0 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    color: #333333 !important;
    background: linear-gradient(#F4F4F4, #F4F4F4) padding-box,
                linear-gradient(45deg, #f09433 0%, #e6683c 25%, #dc2743 50%, #cc2366 75%, #bc1888 100%) border-box !important;
    border: 2.8px solid transparent !important;
    box-shadow: inset 0 0 0 2.8px #FFFFFF !important;
    position: relative !important;
    overflow: visible !important;
    transition: transform 0.15s ease;
}
div[class*="st-key-story_btn_"] button:hover {
    transform: scale(1.04);
}
div.st-key-story_btn_0 button[data-testid="stBaseButton-secondary"] {
    background: linear-gradient(#F4F4F4, #F4F4F4) padding-box,
                linear-gradient(#D8D8D8, #D8D8D8) border-box !important;
}
div.st-key-story_btn_0 button::after {
    content: "+";
    position: absolute;
    bottom: -1px;
    right: -1px;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background-color: #000000;
    color: #FFFFFF;
    border: 2px solid #FFFFFF;
    font-size: 13px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    line-height: 1;
}

.story-name {
    font-size: 11px !important;
    line-height: 1.4 !important;
    color: #262626 !important;
    text-align: center !important;
    width: 100% !important;
    margin-top: -4px !important;
    margin-bottom: 0px !important;
    padding-bottom: 4px !important;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.stories-divider {
    border-bottom: 1px solid #EFEFEF;
    margin: 6px 0 10px 0;
}
div.st-key-story_scroll_bar div[data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    gap: 8px !important;
    padding-bottom: 10px !important;
    scrollbar-width: none !important;
    -webkit-overflow-scrolling: touch !important;
}
div.st-key-story_scroll_bar div[data-testid="stHorizontalBlock"]::-webkit-scrollbar {
    display: none !important;
}
div.st-key-story_scroll_bar div[data-testid="stColumn"] {
    flex: 0 0 74px !important;
    min-width: 74px !important;
    max-width: 74px !important;
}
/* Clean Single-Row Upload Bar for Your Story */
div[data-testid="stFileUploader"] {
    margin-bottom: 4px !important;
}
div[data-testid="stFileUploader"] section[data-testid="stFileUploaderDropzone"] {
    min-height: 0px !important;
    height: 42px !important;
    padding: 4px 12px !important;
    border-radius: 12px !important;
    background-color: #F7F8FA !important;
    border: 1px solid #E4E6EB !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 8px !important;
    overflow: hidden !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 6px !important;
    margin: 0 !important;
    min-width: 0 !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] > div {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 6px !important;
    white-space: nowrap !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] span {
    font-size: 12px !important;
    font-weight: 600 !important;
    color: #262626 !important;
    white-space: nowrap !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] small {
    font-size: 10.5px !important;
    color: #8E8E8E !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
div[data-testid="stFileUploaderDropzone"] button {
    padding: 3px 10px !important;
    font-size: 11.5px !important;
    border-radius: 8px !important;
    background-color: #FFFFFF !important;
    border: 1px solid #DBDBDB !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
}

/* 10-Second Animated Story Progress Bar */
@keyframes storyTimer10s {
    from { width: 0%; }
    to   { width: 100%; }
}
.story-progress-bg {
    width: 100%;
    height: 3px;
    background-color: rgba(0, 0, 0, 0.14);
    border-radius: 2px;
    margin: 2px 0 8px 0;
    overflow: hidden;
}
.story-progress-fill {
    width: 0%;
    height: 100%;
    background-color: #111111;
    animation: storyTimer10s 10s linear forwards;
}

/* Google Lens AR Scan Beam Animation */
@keyframes scanBeamSweep {
    0%   { top: -6%; opacity: 0; }
    12%  { opacity: 0.95; }
    88%  { opacity: 0.95; }
    100% { top: 104%; opacity: 0; }
}
.scan-beam {
    position: absolute;
    left: 0;
    width: 100%;
    height: 4px;
    background: linear-gradient(90deg, transparent, #4DA3FF, #FFFFFF, #4DA3FF, transparent);
    box-shadow: 0 0 18px 6px rgba(77, 163, 255, 0.75);
    z-index: 20;
    pointer-events: none;
    animation: scanBeamSweep 1.5s ease-in-out 1 forwards;
}

/* Full-Screen Tall 9:16 Story Canvas */
.story-tall-frame {
    width: 100%;
    height: 550px;
    background: #111114;
    border-radius: 20px;
    overflow: hidden;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 4px 0 8px 0;
    user-select: none;
    -webkit-user-select: none;
    cursor: pointer;
    touch-action: pan-y;
}
.story-media-wrap {
    position: relative;
    display: inline-block;
    max-width: 100%;
    line-height: 0;
}
.story-media-wrap img {
    display: block;
    width: auto;
    height: auto;
    max-width: 100%;
    max-height: 550px;
    pointer-events: none;
    user-select: none;
    -webkit-user-drag: none;
}
.story-pause-pill {
    position: absolute;
    top: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(0, 0, 0, 0.65);
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 14px;
    z-index: 30;
    display: none;
    pointer-events: none;
}

div[data-testid="InputInstructions"] {
    display: none !important;
}

div[class*="st-key-story_bar_in_"] div[data-baseweb="input"] {
    border-radius: 22px !important;
    border: 1.5px solid #D8D8D8 !important;
    background-color: #FFFFFF !important;
    height: 40px !important;
    padding-left: 6px !important;
}
div[class*="st-key-story_bar_in_"] input {
    font-size: 13px !important;
    padding: 0 10px !important;
    height: 38px !important;
    color: #111111 !important;
}
div[class*="st-key-story_liked_"] button,
div[class*="st-key-story_unliked_"] button,
div[class*="st-key-story_cm_open_"] button,
div[class*="st-key-story_share_"] button {
    height: 40px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 0 !important;
}
.story-share-icon {
    height: 40px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 !important;
    padding: 0 !important;
    opacity: 0.85;
}

/* Action Bar Icons & Numbers 统一水平对齐 */
div[class*="st-key-liked_"] button,
div[class*="st-key-unliked_"] button,
div[class*="st-key-cm_btn_"] button,
div[class*="st-key-repost_"] button,
div[class*="st-key-share_"] button,
div[class*="st-key-saved_"] button,
div[class*="st-key-unsaved_"] button {
    height: 32px !important;
    min-height: 32px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    line-height: 1 !important;
    padding: 0 2px !important;
}
div[class*="st-key-liked_"] button p,
div[class*="st-key-unliked_"] button p,
div[class*="st-key-cm_btn_"] button p,
div[class*="st-key-repost_"] button p,
div[class*="st-key-share_"] button p {
    margin: 0 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
}
div.stButton > button span[data-testid="stIconMaterial"] {
    font-size: 22px !important;
    font-weight: 300 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
}

.ig-media-wrap {
    position: relative;
    user-select: none;
    -webkit-user-select: none;
}
@keyframes igHeartPop {
    0%   { opacity: 0; transform: translate(-50%, -50%) scale(0.2); }
    22%  { opacity: 0.96; transform: translate(-50%, -50%) scale(1.18); }
    42%  { opacity: 0.96; transform: translate(-50%, -50%) scale(0.95); }
    70%  { opacity: 0.96; transform: translate(-50%, -50%) scale(1.0); }
    100% { opacity: 0; transform: translate(-50%, -50%) scale(1.25); }
}
.dbltap-heart {
    position: absolute;
    top: 50%;
    left: 50%;
    width: 88px;
    height: 88px;
    transform: translate(-50%, -50%) scale(0);
    opacity: 0;
    pointer-events: none;
    z-index: 25;
    filter: drop-shadow(0 6px 18px rgba(0, 0, 0, 0.35));
    background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23FF3040'%3E%3Cpath d='M12 21.35l-1.45-1.32C5.4 15.36 2 12.28 2 8.5 2 5.42 4.42 3 7.5 3c1.74 0 3.41.81 4.5 2.09C13.09 3.81 14.76 3 16.5 3 19.58 3 22 5.42 22 8.5c0 3.78-3.4 6.86-8.55 11.54L12 21.35z'/%3E%3C/svg%3E") center/contain no-repeat;
}
.dbltap-heart.pop {
    animation: igHeartPop 0.78s ease-out forwards;
}

/* Google Lens Style AR Overlay Pill */
.ar-lemma-pill {
    position: absolute;
    box-sizing: border-box;
    border-radius: 10px;
    padding: 4px 8px;
    font-weight: 700;
    line-height: 1.22;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    z-index: 15;
    box-shadow: 0 3px 12px rgba(0, 0, 0, 0.40);
    overflow: hidden;
    word-break: break-word;
}
.ar-lemma-pill.dark-pill {
    background: #141416;
    color: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.22);
}
.ar-lemma-pill.light-pill {
    background: #FFFFFF;
    color: #141416;
    border: 1px solid rgba(0, 0, 0, 0.12);
}
.story-ar-badge {
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(18, 18, 22, 0.80);
    backdrop-filter: blur(8px);
    color: #FFFFFF;
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 20px;
    padding: 5px 12px;
    font-size: 11px;
    font-weight: 600;
    z-index: 25;
    white-space: nowrap;
}
.story-placeholder-inner {
    padding: 28px 20px;
    text-align: center;
    color: #EAEAEA;
    width: 100%;
}
.story-quote-card {
    background: rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 14px;
    padding: 18px 16px;
    font-size: 16px;
    font-weight: 600;
    line-height: 1.5;
    color: #FFFFFF;
    margin-bottom: 12px;
}

/* Adaptive Post Image Frame */
.ig-carousel {
    display: flex;
    overflow-x: auto;
    scroll-snap-type: x mandatory;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
    border-radius: 4px;
    margin-bottom: 6px;
    background-color: #F6F6F6;
}
.ig-carousel::-webkit-scrollbar {
    display: none;
}
.ig-slide {
    flex: 0 0 100%;
    width: 100%;
    height: 400px;
    scroll-snap-align: start;
    position: relative;
    background-color: #F6F6F6;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border-radius: 4px;
}
.ig-slide img {
    max-width: 100%;
    max-height: 100%;
    width: auto;
    height: auto;
    object-fit: contain;
    display: block;
}
.ig-slide-badge {
    position: absolute;
    top: 10px;
    right: 10px;
    background: rgba(18, 18, 18, 0.72);
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 12px;
}
.ig-dots {
    display: flex;
    justify-content: center;
    gap: 5px;
    margin: 2px 0 4px 0;
}
.ig-dot {
    width: 5.5px;
    height: 5.5px;
    border-radius: 50%;
    background-color: #D0D0D0;
}
.ig-dot.active {
    background-color: #0095F6;
}

/* Post Header & Real Avatar Photos */
.post-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 2px 8px 2px;
}
.post-user-info { display: flex; align-items: center; }
.post-avatar {
    width: 34px;
    height: 34px;
    min-width: 34px;
    border-radius: 50%;
    padding: 2px;
    background: linear-gradient(45deg, #f09433, #dc2743, #bc1888);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 12px;
    margin-right: 10px;
    overflow: hidden;
}
.post-avatar.grey-ring {
    background: linear-gradient(#D8D8D8, #D8D8D8) !important;
}
.post-avatar.no-ring {
    background: transparent !important;
    padding: 0 !important;
}
.post-avatar.no-ring img {
    border: none !important;
}
.post-avatar img {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    object-fit: cover;
    display: block;
    border: 1.5px solid #FFFFFF;
}
.post-username {
    font-weight: 600;
    font-size: 13.5px;
    color: #000000;
    line-height: 1.2;
    white-space: nowrap;
}
.post-location { font-size: 11.5px; color: #737373; white-space: nowrap; }
.model-pill {
    font-size: 10px;
    font-weight: 600;
    color: #555555;
    background-color: #F2F3F5;
    border: 1px solid #E4E6EB;
    border-radius: 12px;
    padding: 2px 8px;
    white-space: nowrap;
}
.model-pill-rule {
    font-size: 10px;
    font-weight: 600;
    color: #0369A1;
    background-color: #E0F2FE;
    border: 1px solid #BAE6FD;
    border-radius: 12px;
    padding: 2px 8px;
    white-space: nowrap;
}
.model-pill-spacy {
    font-size: 10px;
    font-weight: 600;
    color: #15803D;
    background-color: #DCFCE7;
    border: 1px solid #BBF7D0;
    border-radius: 12px;
    padding: 2px 8px;
    white-space: nowrap;
}
.model-pill-byt5 {
    font-size: 10px;
    font-weight: 600;
    color: #5B21B6;
    background-color: #F3E8FF;
    border: 1px solid #DDD6FE;
    border-radius: 12px;
    padding: 2px 8px;
    white-space: nowrap;
}

/* Missing Photo Placeholder */
.img-placeholder {
    width: 100%;
    height: 360px;
    background-color: #F7F7F7;
    border: 1.5px dashed #CCCCCC;
    border-radius: 6px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: #8E8E8E;
    font-size: 13px;
    text-align: center;
    margin-bottom: 6px;
    padding: 16px;
}

/* Caption & Plain-Text Lemmatise Output */
.post-caption {
    font-size: 13.5px;
    line-height: 1.45;
    color: #000000;
    margin: 2px 0 2px 0;
    padding: 3px 2px;
    cursor: context-menu;
    border-radius: 4px;
}
.lemma-output {
    background-color: transparent;
    border: none;
    padding: 2px 0 4px 0;
    margin: 0;
    font-size: 13px;
    line-height: 1.45;
    color: #555555;
    cursor: context-menu;
}
.lemma-model-hint {
    font-size: 10.5px;
    color: #8E8E8E;
    margin-top: 2px;
}
.lemma-tag {
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    color: #737373;
    letter-spacing: 0.4px;
    margin-bottom: 2px;
}
.post-divider {
    border-bottom: 1px solid #EFEFEF;
    margin: 8px 0 12px 0;
}

/* ================= PROFILE PAGE STYLING (Matching Real IG) ================= */
.prof-topbar-title {
    font-size: 18px;
    font-weight: 700;
    color: #000000;
    text-align: center;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
}
.prof-header-wrap {
    display: flex;
    align-items: center;
    gap: 28px;
    padding: 10px 6px 8px 6px;
}
.prof-avatar-box {
    position: relative;
    width: 78px;
    height: 78px;
    min-width: 78px;
}
.prof-avatar-circle {
    width: 78px;
    height: 78px;
    border-radius: 50%;
    overflow: hidden;
    background: #F0F0F0;
    border: 1.5px solid #E5E5E5;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    font-weight: 700;
    color: #444;
}
.prof-avatar-circle img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.prof-avatar-plus {
    position: absolute;
    bottom: 0;
    right: 0;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: #000000;
    color: #FFFFFF;
    border: 2px solid #FFFFFF;
    font-size: 14px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    line-height: 1;
}
.prof-stats-col {
    flex: 1;
    padding-left: 6px;
}
.prof-display-name {
    font-size: 14px;
    font-weight: 700;
    color: #000000;
    margin-bottom: 6px;
}
.prof-stats-row {
    display: flex;
    justify-content: space-between;
    max-width: 235px;
    padding-right: 4px;
}
.prof-stat-num {
    font-size: 16px;
    font-weight: 700;
    color: #000000;
    line-height: 1.15;
}
.prof-stat-lbl {
    font-size: 12px;
    color: #262626;
}
.prof-bio {
    font-size: 13px;
    color: #262626;
    padding: 2px 6px 10px 6px;
}
.prof-highlights {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 10px 10px 10px;
    overflow-x: auto;
}
.prof-hl-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 68px;
    flex-shrink: 0;
}
.prof-hl-circle {
    width: 60px;
    height: 60px;
    border-radius: 50%;
    border: 1.5px solid #DBDBDB;
    padding: 2px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #FFFFFF;
    font-size: 24px;
    color: #262626;
    overflow: hidden;
}
.prof-hl-circle img {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    object-fit: cover;
}
.prof-hl-label {
    font-size: 11px;
    color: #262626;
    margin-top: 4px;
    text-align: center;
    white-space: nowrap;
}
.prof-tabs-bar {
    display: flex;
    border-top: 1px solid #EFEFEF;
    border-bottom: 1px solid #EFEFEF;
    margin: 4px 0 8px 0;
}
.prof-tab-item {
    flex: 1;
    text-align: center;
    padding: 8px 0;
    font-size: 12px;
    font-weight: 600;
    color: #8E8E8E;
}
.prof-tab-item.active {
    color: #000000;
    border-bottom: 2px solid #000000;
}
.prof-grid-thumb {
    width: 100%;
    aspect-ratio: 1 / 1;
    border-radius: 4px;
    overflow: hidden;
    background: #F4F4F4;
    position: relative;
    border: 1px solid #EFEFEF;
    display: flex;
    align-items: center;
    justify-content: center;
}
.prof-grid-thumb img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.prof-grid-badge {
    position: absolute;
    bottom: 4px;
    left: 4px;
    background: rgba(0,0,0,0.68);
    color: #FFFFFF;
    font-size: 9px;
    font-weight: 600;
    padding: 1px 5px;
    border-radius: 6px;
}
div[class*="st-key-prof_open_"] button {
    font-size: 11px !important;
    color: #555555 !important;
    padding: 2px 0 8px 0 !important;
    width: 100% !important;
}

/* Force ALL Streamlit buttons & popovers to be borderless & transparent */
div.stButton > button,
button[data-testid="stBaseButton-secondary"],
div[data-testid="stPopover"] > button {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    color: #000000 !important;
    padding: 2px 2px !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
    min-height: 0px !important;
    height: auto !important;
    gap: 3px !important;
}
div.stButton > button:hover,
button[data-testid="stBaseButton-secondary"]:hover,
div.stButton > button:focus,
button[data-testid="stBaseButton-secondary"]:focus,
div[data-testid="stPopover"] > button:hover {
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #737373 !important;
}

/* Uniform Symmetrical Profile Action Row (Edit profile / Share profile / + Post) */
div.st-key-prof_actions_row div[data-testid="stHorizontalBlock"] {
    gap: 6px !important;
}
div.st-key-prof_actions_row button,
div.st-key-prof_actions_row button[data-testid="stBaseButton-secondary"],
div.st-key-prof_actions_row div[data-testid="stPopover"] > button {
    background-color: #EFEFEF !important;
    color: #000000 !important;
    border: none !important;
    border-radius: 8px !important;
    height: 32px !important;
    min-height: 32px !important;
    padding: 0 8px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}
div.st-key-prof_actions_row button:hover,
div.st-key-prof_actions_row button[data-testid="stBaseButton-secondary"]:hover,
div.st-key-prof_actions_row div[data-testid="stPopover"] > button:hover {
    background-color: #E2E2E2 !important;
    color: #000000 !important;
}

/* Sleek Popover Menu Styling */
div[data-testid="stPopoverBody"] {
    border-radius: 18px !important;
    padding: 14px 16px !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.14) !important;
    border: 1px solid #EFEFEF !important;
    min-width: 230px !important;
}
div[class*="st-key-pop_scan_"] button {
    background-color: #111111 !important;
    color: #FFFFFF !important;
    border-radius: 12px !important;
    padding: 9px 14px !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    width: 100% !important;
    margin-top: 4px !important;
}
div[class*="st-key-pop_scan_"] button:hover {
    background-color: #333333 !important;
    color: #FFFFFF !important;
}
div[class*="st-key-pop_reset_"] button {
    background-color: #F2F3F5 !important;
    color: #262626 !important;
    border-radius: 12px !important;
    padding: 7px 14px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    width: 100% !important;
    margin-top: 4px !important;
}
div[class*="st-key-pop_del_story_"] button,
div[class*="st-key-del_post_"] button {
    background-color: #FCE8E6 !important;
    color: #C5221F !important;
    border-radius: 12px !important;
    padding: 7px 14px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    width: 100% !important;
    margin-top: 6px !important;
}

/* Subtle Story Prev / Next Arrows */
div[class*="st-key-story_prev_"] button,
div[class*="st-key-story_next_"] button {
    font-size: 18px !important;
    font-weight: 400 !important;
    color: #737373 !important;
    padding: 0 4px !important;
}
div[class*="st-key-story_prev_"] button:hover,
div[class*="st-key-story_next_"] button:hover {
    color: #000000 !important;
}

/* Action Bar Icons & Numbers 统一水平对齐 */
div[class*="st-key-liked_"] button,
div[class*="st-key-unliked_"] button,
div[class*="st-key-cm_btn_"] button,
div[class*="st-key-repost_"] button,
div[class*="st-key-share_"] button,
div[class*="st-key-saved_"] button,
div[class*="st-key-unsaved_"] button {
    height: 32px !important;
    min-height: 32px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    line-height: 1 !important;
    padding: 0 2px !important;
}
div[class*="st-key-liked_"] button p,
div[class*="st-key-unliked_"] button p,
div[class*="st-key-cm_btn_"] button p,
div[class*="st-key-repost_"] button p,
div[class*="st-key-share_"] button p {
    margin: 0 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
}
div.stButton > button span[data-testid="stIconMaterial"] {
    font-size: 22px !important;
    font-weight: 300 !important;
    line-height: 1 !important;
    display: inline-flex !important;
    align-items: center !important;
}

/* Timestamp + Lemmatise Inline Link */
div[class*="st-key-lemma_post_"] button,
div[class*="st-key-modal_cm_lem_"] button,
div[class*="st-key-story_modal_lem_"] button {
    font-size: 12px !important;
    font-weight: 400 !important;
    color: #737373 !important;
    padding: 0px !important;
    justify-content: flex-start !important;
}
div[class*="st-key-lemma_post_"] button:hover,
div[class*="st-key-modal_cm_lem_"] button:hover,
div[class*="st-key-story_modal_lem_"] button:hover {
    color: #262626 !important;
}
div[class*="st-key-modal_cm_lem_"],
div[class*="st-key-story_modal_lem_"] {
    margin-left: 42px !important;
    margin-top: -4px !important;
}
div[class*="st-key-modal_cm_del_"] button,
div[class*="st-key-story_modal_del_"] button {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: #C5221F !important;
    padding: 0px !important;
    justify-content: flex-start !important;
}
div[class*="st-key-modal_cm_del_"] button:hover,
div[class*="st-key-story_modal_del_"] button:hover {
    color: #991B1B !important;
}
div[class*="st-key-modal_cm_del_"],
div[class*="st-key-story_modal_del_"] {
    margin-top: -4px !important;
}
div[class*="st-key-modal_cm_send_"] button,
div[class*="st-key-story_modal_send_"] button {
    color: #0095F6 !important;
    font-weight: 700 !important;
    font-size: 13.5px !important;
    padding: 6px 8px !important;
}

/* Bottom Navigation Bar */
.bottom-nav-line {
    border-top: 1px solid #DBDBDB;
    margin-top: 8px;
    padding-top: 8px;
}
div.st-key-ig_bottom_nav {
    border-top: 1px solid #DBDBDB !important;
    margin-top: 12px !important;
    padding-top: 8px !important;
    width: 100% !important;
}
div.st-key-ig_bottom_nav div[data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-direction: row !important;
    justify-content: space-around !important;
    align-items: center !important;
    gap: 0 !important;
    width: 100% !important;
}
div.st-key-ig_bottom_nav div[data-testid="stColumn"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
}
div[class*="st-key-nav_"] button {
    width: 100% !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    padding: 4px 0 !important;
}
div[class*="st-key-nav_"] button span[data-testid="stIconMaterial"] {
    font-size: 26px !important;
    color: #000000 !important;
}

/* Instagram Bottom-Sheet Style Comment Modal */
div[data-testid="stDialog"] div[role="dialog"] {
    max-width: 430px !important;
    width: 100% !important;
    border-radius: 24px 24px 0 0 !important;
    position: fixed !important;
    bottom: 0 !important;
    left: 50% !important;
    transform: translateX(-50%) !important;
    margin: 0 !important;
    max-height: 75vh !important;
    overflow-y: auto !important;
    padding: 12px 16px 20px 16px !important;
    background-color: #FFFFFF !important;
}
.sheet-handle {
    width: 38px;
    height: 4px;
    background-color: #DBDBDB;
    border-radius: 2px;
    margin: 0 auto 10px auto;
}
.sheet-title {
    text-align: center;
    font-size: 15px;
    font-weight: 700;
    color: #000000;
    padding-bottom: 10px;
    border-bottom: 1px solid #EFEFEF;
    margin-bottom: 12px;
}
.cm-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    margin-bottom: 4px;
    cursor: context-menu;
    border-radius: 6px;
    padding: 4px 4px;
}
.cm-avatar {
    width: 32px;
    height: 32px;
    min-width: 32px;
    border-radius: 50%;
    background: linear-gradient(45deg, #f09433, #dc2743, #bc1888);
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.cm-avatar img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
div.st-key-ig_js_host {
    height: 1px !important;
    overflow: hidden !important;
    margin: -14px 0 0 0 !important;
    padding: 0 !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
/* Instagram Right-Side Drawer Menu */
div.st-key-prof_right_drawer {
    background: #FFFFFF !important;
    border: 1px solid #EAEAEA !important;
    border-radius: 20px !important;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.14) !important;
    padding: 12px 14px 14px 14px !important;
    margin: 4px 0 12px auto !important;
    width: 78% !important;
    animation: slideInRightDrawer 0.22s ease-out forwards;
}
@keyframes slideInRightDrawer {
    from { opacity: 0; transform: translateX(24px); }
    to   { opacity: 1; transform: translateX(0); }
}
div.st-key-prof_right_drawer button {
    background: #F8F9FA !important;
    border: 1px solid #EFEFEF !important;
    border-radius: 12px !important;
    padding: 9px 12px !important;
    margin-bottom: 6px !important;
    width: 100% !important;
    justify-content: flex-start !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #111111 !important;
}
div.st-key-prof_right_drawer button:hover {
    background: linear-gradient(90deg, rgba(131,58,180,0.08), rgba(225,48,108,0.08)) !important;
    border-color: #E1306C !important;
    color: #E1306C !important;
}

/* IG Winner Highlight Card */
.ig-winner-card {
    background: linear-gradient(135deg, rgba(131,58,180,0.08) 0%, rgba(225,48,108,0.09) 55%, rgba(247,119,55,0.09) 100%);
    border: 1px solid rgba(225, 48, 108, 0.24);
    border-radius: 14px;
    padding: 11px 13px;
    margin-top: 10px;
    display: flex;
    align-items: flex-start;
    gap: 10px;
}
.ig-winner-trophy {
    font-size: 22px;
    line-height: 1.1;
    flex-shrink: 0;
}
.ig-winner-title {
    font-size: 12.5px;
    font-weight: 700;
    color: #111111;
    margin-bottom: 2px;
}
.ig-winner-desc {
    font-size: 11.5px;
    line-height: 1.45;
    color: #444444;
}
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. NLP BACKEND FROM IPYNB (Dict+Rule+NLTK, spaCy, Fine-Tuned ByT5-small, Sentiment, OCR)
# ==============================================================================
PARTICLES = {"lah", "la", "meh", "lor", "hor", "weh", "kan"}

MODEL_LABELS = {
    "rule_dict": "Rule + Dict",
    "spacy": "spaCy",
    "byt5": "ByT5-small",
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_nlp_resources():
    english_map, rojak_map = {}, {}
    if os.path.exists("english_word_lemma.xlsx"):
        df_eng = pd.read_excel("english_word_lemma.xlsx")
        english_map = dict(zip(
            df_eng["original"].astype(str).str.lower().str.strip(),
            df_eng["lemma"].astype(str).str.lower().str.strip()
        ))
    if os.path.exists("rojak_word_lemma.xlsx"):
        df_roj = pd.read_excel("rojak_word_lemma.xlsx")
        rojak_map = dict(zip(
            df_roj["original"].astype(str).str.lower().str.strip(),
            df_roj["lemma"].astype(str).str.lower().str.strip()
        ))
    rojak_map.update({
        "aku": "aku", "pun": "pun", "la": "lah", "macam": "macam",
        "orang": "orang", "kat": "dekat", "kau": "kau", "masa": "masa",
        "mak": "mak", "suka": "suka", "semangat": "semangat"
    })
    english_map.update({"and": "and", "so": "so", "i": "i"})

    wnl = None
    try:
        nltk.data.find("corpora/wordnet")
        wnl = WordNetLemmatizer()
    except LookupError:
        try:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            wnl = WordNetLemmatizer()
        except Exception:
            wnl = None
    return english_map, rojak_map, wnl


english_map, rojak_map, wnl = load_nlp_resources()


def get_nltk_lemma(word: str) -> str:
    if wnl is None:
        return word
    try:
        for pos in ["v", "n", "a"]:
            lemma = wnl.lemmatize(word, pos=pos)
            if lemma != word:
                return lemma
    except Exception:
        pass
    return word


def stem_malay_word(word: str, dictionary: dict = None) -> str:
    if len(word) <= 3:
        return word
    def check_dict(w):
        return dictionary.get(w, None) if dictionary else None

    match = check_dict(word)
    if match:
        return match

    prefixes = [
        ("meny", "s"), ("mem", "p"), ("men", "t"), ("meng", "k"),
        ("peny", "s"), ("pem", "p"), ("pen", "t"), ("peng", "k"),
        ("mem", ""),   ("men", ""),   ("meng", ""),  ("pem", ""),
        ("pen", ""),   ("peng", ""),  ("ber", ""),   ("ter", ""),
        ("di", ""),    ("ke", ""),    ("se", ""),    ("me", ""),    ("pe", "")
    ]
    suffixes = ["kan", "an", "i"]

    for sfx in suffixes:
        if word.endswith(sfx) and len(word) - len(sfx) >= 3:
            match = check_dict(word[:-len(sfx)])
            if match:
                return match
    for pfx, replacement in prefixes:
        if word.startswith(pfx) and len(word) - len(pfx) >= 2:
            match = check_dict(replacement + word[len(pfx):])
            if match:
                return match
    for sfx in suffixes:
        if word.endswith(sfx) and len(word) - len(sfx) >= 3:
            stem_sfx = word[:-len(sfx)]
            for pfx, replacement in prefixes:
                if stem_sfx.startswith(pfx) and len(stem_sfx) - len(pfx) >= 2:
                    match = check_dict(replacement + stem_sfx[len(pfx):])
                    if match:
                        return match
    return word


def lemmatize_token_instrumented(token: str):
    token_lower = token.lower().strip()
    if token_lower in PARTICLES:
        return token_lower, "Standalone Particle"
    if token_lower in rojak_map:
        return rojak_map[token_lower], "Rojak Dict Lookup"
    if token_lower in english_map:
        return english_map[token_lower], "English Dict Lookup"

    collapsed = re.sub(r"(.)\1{2,}", r"\1", token_lower)
    if collapsed in rojak_map:
        return rojak_map[collapsed], "Elongation + Rojak Map"
    if collapsed in english_map:
        return english_map[collapsed], "Elongation + English Map"

    stemmed_malay = stem_malay_word(collapsed, rojak_map)
    if stemmed_malay != collapsed:
        return stemmed_malay, "Malay Stemmer"

    nltk_res = get_nltk_lemma(collapsed)
    if nltk_res != collapsed:
        return nltk_res, "NLTK WordNet Fallback"
    return collapsed, "OOV Fallback"


def lemmatise_rule_based(text: str) -> str:
    tokens = clean_text(text).split()
    return " ".join(lemmatize_token_instrumented(t)[0] for t in tokens)


@st.cache_resource
def load_spacy_rojak_model():
    if not SPACY_AVAILABLE:
        return None
    try:
        if not Language.has_factory("rojak_malay_lemmatizer"):
            @Language.component("rojak_malay_lemmatizer")
            def rojak_malay_lemmatizer(doc):
                for token in doc:
                    token_lower = token.text.lower()
                    if token_lower in PARTICLES:
                        token.lemma_ = token_lower
                        continue
                    if token_lower in rojak_map:
                        token.lemma_ = rojak_map[token_lower]
                        continue
                    collapsed = re.sub(r"(.)\1+", r"\1", token_lower)
                    if collapsed in rojak_map:
                        token.lemma_ = rojak_map[collapsed]
                        continue
                    stemmed_malay = stem_malay_word(collapsed, rojak_map)
                    if stemmed_malay != collapsed:
                        token.lemma_ = stemmed_malay
                        continue
                return doc
        nlp_model = spacy.load("en_core_web_sm")
        nlp_model.add_pipe("rojak_malay_lemmatizer", last=True)
        return nlp_model
    except Exception:
        return None


spacy_rojak_nlp = load_spacy_rojak_model()


def lemmatise_spacy(text: str) -> str:
    if spacy_rojak_nlp is None:
        return lemmatise_rule_based(text)
    doc = spacy_rojak_nlp(str(text))
    return " ".join(token.lemma_ for token in doc if not token.is_punct and not token.is_space)


# --- MODEL 3: FINE-TUNED ByT5-small (Loads local folder or Hugging Face Hub) ---
@st.cache_resource(show_spinner=False)
def load_byt5_model(model_path: str = BYT5_MODEL_PATH):
    if not BYT5_AVAILABLE:
        st.warning("ByT5 missing packages: please install torch, transformers, sentencepiece.")
        return None, None, None
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(model_path)
        mdl = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
        mdl.eval()
        return tok, mdl, device
    except Exception as e:
        st.warning(f"ByT5 load failed: {type(e).__name__}: {e}")
        return None, None, None

byt5_tokenizer, byt5_model, byt5_device = load_byt5_model()


def lemmatise_byt5(text: str) -> str:
    if byt5_model is None or byt5_tokenizer is None:
        return f"{lemmatise_spacy(text)}  [ByT5 fallback: put model files in '{BYT5_MODEL_PATH}/']"
    try:
        prefixed = "lemmatize: " + str(text).strip()
        inputs = byt5_tokenizer(
            prefixed,
            return_tensors="pt",
            truncation=True,
            max_length=192,
        ).to(byt5_device)
        with torch.no_grad():
            outputs = byt5_model.generate(
                **inputs,
                max_new_tokens=192,
                num_beams=4,
            )
        return byt5_tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    except Exception:
        return lemmatise_spacy(text)


def lemmatise_by_model(text: str, model_type: str = "rule_dict") -> str:
    if model_type == "spacy":
        return lemmatise_spacy(text)
    if model_type == "byt5":
        return lemmatise_byt5(text)
    return lemmatise_rule_based(text)


# --- SENTIMENT ANALYSIS MODELS (TF-IDF + LinearSVC & Logistic Regression from ipynb) ---
POS_EMOJIS = set("😂🤣😊😍🥰😏🥳❤️👍🔥✨🙌👏🎉😆😁")
NEG_EMOJIS = set("😞😢😭😡😤💔😔😩😫😣😒🙄🥶")

IG_DOMAIN_SAMPLES = [
    ("crazy nice lah view best gila awesome trip emojipos", "Positive"),
    ("sedap gila crispy food nice love it emojipos", "Positive"),
    ("cantik sangat lights nice photos best gila emojipos", "Positive"),
    ("funny gila steal the show legend terbaik proud emojipos", "Positive"),
    ("congrats team berbaloi sangat lega nice demo emojipos", "Positive"),
    ("morning vibes tenang nice happy sangat berangin emojipos", "Positive"),
    ("matcha kaw gila fresh pastries best cafe emojipos", "Positive"),
    ("otak bukan calang calang legend frame gambar emojipos", "Positive"),
    ("penat gila stress assignment tired stuck debugging emojineg", "Negative"),
    ("queue super long service slow lah bad experience emojineg", "Negative"),
    ("scary high afraid heights takut lah emojineg", "Negative"),
    ("jealous lah stuck doing work tired stressed emojineg", "Negative"),
    ("study mati mati pun tak dapat sedih haih emojineg", "Negative"),
    ("mahal sangat parking susah cari pening kepala emojineg", "Negative"),
    ("nice lah tapi scary high takut heights", "Mixed"),
    ("food great tasty lah cuma oily expensive for students", "Mixed"),
    ("funny gila emojipos tapi kenapa tak ada kawan support emojineg", "Mixed"),
    ("best gila tapi hotel sekarang mahal sangat kan", "Mixed"),
    ("penat gila tapi mood terus happy sangat lah", "Mixed"),
    ("matcha sedap fresh cuma parking susah cari lah", "Mixed"),
    ("which company did you visit kat trx is it uni module", "Neutral"),
    ("what camera is that how much is the platter kat there", "Neutral"),
    ("photo ni ambil kat padang ke ada parking tak kat situ", "Neutral"),
    ("drop the cafe name pls nak pergi try weekend ni", "Neutral"),
    ("next time naik lrt je lah tak payah cari parking", "Neutral"),
    ("happy gila badan fit strong tapi angkat heavy weights penat susah tiring mixed feelings", "Mixed"),
    ("harga sewa mahal sikit tapi ok lah sebab include utilities cleaning service", "Mixed"),
    ("tergelincir jatuh lutut tercedera kaki terseliuh sakit gila mood down ubat painkiller emojineg", "Negative"),
    ("lift waktu pagi selalu jammed tunggu lama sangat stress pergi kelas emojineg", "Negative"),
    ("pv15 setapak room for rent bilik available student wifi included cleaning service utilities bus stop dm viewing", "Neutral"),
    ("hi master room medium room available monthly rental berapa ada parking lot deposit berapa bulan", "Neutral"),
]


def prep_sentiment_text(text: str) -> str:
    s = str(text)
    pos_tags = " ".join(["emojipos"] * sum(1 for ch in s if ch in POS_EMOJIS))
    neg_tags = " ".join(["emojineg"] * sum(1 for ch in s if ch in NEG_EMOJIS))
    lemma_txt = lemmatise_rule_based(s)
    return f"{lemma_txt} {pos_tags} {neg_tags}".strip()


@st.cache_resource
def load_sentiment_models():
    if os.path.exists("combined_sentiment_dataset.csv"):
        df_sent = pd.read_csv("combined_sentiment_dataset.csv")
        text_col = "cleaned_text" if "cleaned_text" in df_sent.columns else "raw_text"
        df_sent = df_sent.dropna(subset=[text_col, "sentiment"]).copy()
        df_sent["clean"] = df_sent[text_col].astype(str).apply(prep_sentiment_text)

        df_ig = pd.DataFrame(IG_DOMAIN_SAMPLES * 2, columns=["raw", "sentiment"])
        df_ig["clean"] = df_ig["raw"].apply(prep_sentiment_text)

        df_all = pd.concat([df_sent[["clean", "sentiment"]], df_ig[["clean", "sentiment"]]], ignore_index=True)

        svc_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("classifier", LinearSVC(C=0.5, class_weight="balanced", random_state=42)),
        ])
        lr_pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("classifier", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42)),
        ])

        svc_pipe.fit(df_all["clean"], df_all["sentiment"])
        lr_pipe.fit(df_all["clean"], df_all["sentiment"])
        return svc_pipe, lr_pipe, "TF-IDF + LinearSVC & LogReg (Lemmatised)"
    return None, None, "Lexicon Fallback (Put combined_sentiment_dataset.csv in folder)"


svc_model, lr_model, sentiment_model_name = load_sentiment_models()

SENTIMENT_META = {
    "Positive": {"emoji": "😊", "bg": "#E8F8F0", "color": "#137333", "border": "#A8DAB5"},
    "Negative": {"emoji": "😞", "bg": "#FCE8E6", "color": "#C5221F", "border": "#F6AEA9"},
    "Neutral":  {"emoji": "😐", "bg": "#F1F3F4", "color": "#3C4043", "border": "#DADCE0"},
    "Mixed":    {"emoji": "🤔", "bg": "#FEF7E0", "color": "#B06000", "border": "#FDE293"},
}


def predict_sentiment_both(text: str):
    cleaned = prep_sentiment_text(text)
    if svc_model is not None and lr_model is not None and cleaned:
        svc_pred = str(svc_model.predict([cleaned])[0])
        lr_pred = str(lr_model.predict([cleaned])[0])
        lr_prob = float(np.max(lr_model.predict_proba([cleaned])[0])) * 100
        return svc_pred, f"{lr_pred} ({lr_prob:.0f}%)", lr_pred, sentiment_model_name

    toks = set(cleaned.split())
    p = len(toks & {"nice", "fun", "enjoy", "best", "sedap", "happy", "love", "crispy", "berbaloi", "great", "cantik", "awesome", "terbaik", "legend", "funny", "emojipos"})
    n = len(toks & {"scary", "takut", "stress", "expensive", "penat", "malas", "mahal", "bad", "sad", "susah", "tired", "jealous", "slow", "queue", "oily", "haih", "emojineg"})
    fb = "Mixed" if (p > 0 and n > 0) else ("Positive" if p > n else ("Negative" if n > p else "Neutral"))
    return fb, fb, fb, sentiment_model_name


def predict_sentiment(text: str):
    svc_pred, _, _, model_name = predict_sentiment_both(text)
    return svc_pred, model_name


# --- IMAGE TEXT EXTRACTOR (Clean Pill-Masked Tesseract OCR) ---
def load_upright_rgb(source) -> Image.Image:
    if isinstance(source, str) and source.startswith("data:image/"):
        _, b64_data = source.split(",", 1)
        img = Image.open(io.BytesIO(base64.b64decode(b64_data)))
    else:
        img = Image.open(source)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def find_caption_boxes(pil_img: Image.Image, max_side=640):
    W, H = pil_img.size
    scale = min(1.0, max_side / max(W, H))
    small = pil_img.resize((max(1, int(W * scale)), max(1, int(H * scale))), Image.Resampling.BILINEAR)
    arr = np.asarray(small).astype(np.int16)
    sh, sw = arr.shape[:2]
    mn, mx = arr.min(axis=2), arr.max(axis=2)
    sat = mx - mn
    bright = (mn + mx) / 2.0

    masks = {
        "light": mn > 220,
        "dark":  mx < 55,
        "color": (sat > 55) & (bright > 70) & (bright < 235),
    }
    boxes = []
    for kind, m in masks.items():
        m = ndi.binary_closing(m, structure=np.ones((3, 3)), iterations=1)
        m = ndi.binary_fill_holes(m)
        lab, _n = ndi.label(m)
        for i, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None:
                continue
            ys, xs = sl
            bh, bw = ys.stop - ys.start, xs.stop - xs.start
            area = (lab[sl] == i).sum()
            fill = area / float(bw * bh)
            touches_edge = xs.start <= 1 or ys.start <= 1 or xs.stop >= sw - 1 or ys.stop >= sh - 1
            if (bw >= 0.20 * sw and 0.025 * sh <= bh <= 0.35 * sh and bw / bh >= 1.5
                    and fill >= 0.65 and not touches_edge):
                boxes.append((int(xs.start / scale), int(ys.start / scale),
                              int(xs.stop / scale), int(ys.stop / scale), kind))
    return boxes


def _clean_ocr_text(t: str) -> str:
    t = re.sub(r"(?<![A-Za-z0-9])\|(?![A-Za-z0-9])", " I ", t)
    t = re.sub(r"[^A-Za-z0-9'\s]", " ", t)
    toks = [w for w in t.split() if len(w) > 1 or w.lower() in {"i", "a"}]
    return " ".join(toks)


def _otsu(a: np.ndarray) -> int:
    hist = np.bincount(a.ravel(), minlength=256).astype(float)
    total, sum_all = a.size, float((np.arange(256) * hist).sum())
    sum_b = w_b = 0.0
    best, th = -1.0, 128
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best:
            best, th = var, t
    return th


def ocr_crop(crop: Image.Image, kind: str) -> str:
    g_raw = ImageOps.grayscale(crop)
    arr = np.asarray(g_raw)

    if kind == "dark":
        shell = np.pad(arr < 80, 2, mode="constant", constant_values=False)
        pill_mask = ndi.binary_fill_holes(ndi.binary_closing(shell, structure=np.ones((5, 5))))[2:-2, 2:-2]
        cleaned_arr = np.where(pill_mask, arr, 0).astype(np.uint8)
        g = ImageOps.invert(ImageOps.autocontrast(Image.fromarray(cleaned_arr)))
    elif kind == "light":
        shell = np.pad(arr > 205, 2, mode="constant", constant_values=False)
        pill_mask = ndi.binary_fill_holes(ndi.binary_closing(shell, structure=np.ones((5, 5))))[2:-2, 2:-2]
        cleaned_arr = np.where(pill_mask, arr, 255).astype(np.uint8)
        g = ImageOps.autocontrast(Image.fromarray(cleaned_arr))
    else:
        g = ImageOps.autocontrast(g_raw)
    best_txt, best_score = "", -1.0
    for sc in (2.5, 3.5):
        gg = g.resize((max(1, int(g.width * sc)), max(1, int(g.height * sc))), Image.Resampling.BICUBIC)
        th = _otsu(np.asarray(gg))
        gg_bin = gg.point(lambda p: 255 if p > th else 0)
        gg_bin = ImageOps.expand(gg_bin, border=35, fill=255)
        data = pytesseract.image_to_data(gg_bin, output_type=TessOutput.DICT, config="--oem 3 --psm 6")
        words = [(w, float(c)) for w, c in zip(data["text"], data["conf"]) if w.strip() and float(c) >= 25]
        if not words:
            continue
        txt = _clean_ocr_text(" ".join(w for w, _ in words))
        score = float(np.mean([c for _, c in words]))
        if txt and score > best_score:
            best_txt, best_score = txt, score
        if best_score >= 82:
            break
    return best_txt


def fit_font_px(text: str, box_w: float, box_h: float, pad=8, min_px=9, max_px=16):
    for fs in range(max_px, min_px - 1, -1):
        chars_per_line = max(1, int((box_w - 2 * pad) / (fs * 0.60)))
        lines = -(-len(text) // chars_per_line)
        if lines * fs * 1.28 <= box_h - 2 * pad + 2:
            return fs
    return min_px


TARGET_FRAME_W = 400
TARGET_FRAME_MAX_H = 550


def extract_ar_boxes_from_image(img_source, model_type="spacy", min_conf=50, upscale=1.0):
    if not TESSERACT_AVAILABLE:
        return [], "", "OCR Unavailable", "Add `pytesseract` to requirements.txt and `tesseract-ocr` to packages.txt."
    try:
        img = load_upright_rgb(img_source)
    except Exception as e:
        return [], "", "OCR Error", f"Cannot open image ({type(e).__name__})."

    W, H = img.size
    disp_h = min(TARGET_FRAME_MAX_H, TARGET_FRAME_W * H / W)
    disp_w = disp_h * W / H
    k = disp_w / W

    try:
        boxes = find_caption_boxes(img)
        overlays, texts = [], []
        for (x1, y1, x2, y2, kind) in sorted(boxes, key=lambda b: b[1]):
            bh_px = y2 - y1
            crop = img.crop((x1, y1, x2, y2))
            raw = ocr_crop(crop, kind)
            if len(raw) < 2:
                continue
            lemma = lemmatise_by_model(raw, model_type)
            if not lemma.strip():
                continue
            overlays.append({
                "left": round(x1 / W * 100, 2),
                "top": round(y1 / H * 100, 2),
                "width": round((x2 - x1) / W * 100, 2),
                "height": round(bh_px / H * 100, 2),
                "font_px": fit_font_px(lemma, (x2 - x1) * k, bh_px * k),
                "orig": raw,
                "lemma": lemma,
                "kind": kind,
            })
            texts.append(raw)
        if overlays:
            return overlays, " ".join(texts), "Tesseract (caption-box mode)", None

        fallback_raw = pytesseract.image_to_string(
            ImageOps.autocontrast(ImageOps.grayscale(img)),
            config="--oem 3 --psm 6",
        )
        cleaned_fb = _clean_ocr_text(fallback_raw)
        if len(cleaned_fb) >= 2:
            lemma_fb = lemmatise_by_model(cleaned_fb, model_type)
            return [{
                "left": 6, "top": 72, "width": 88, "height": 16,
                "font_px": 13, "kind": "dark",
                "orig": cleaned_fb, "lemma": lemma_fb,
            }], cleaned_fb, "Tesseract (full-image fallback)", None

        return [], "", "Tesseract", "No readable text found in image."
    except Exception as e:
        return [], "", "OCR Error", f"{type(e).__name__}: {e}"


# ==============================================================================
# 2.5 IMAGE, AVATAR & CAROUSEL HELPERS
# ==============================================================================
def resolve_image_path(base_path: str):
    if not base_path:
        return None
    if isinstance(base_path, str) and base_path.startswith("data:image/"):
        return base_path
    if os.path.exists(base_path):
        return base_path
    stem, _ = os.path.splitext(base_path)
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        if os.path.exists(stem + ext):
            return stem + ext
    return None


@st.cache_data(show_spinner=False)
def image_to_data_uri(path: str) -> str:
    if isinstance(path, str) and path.startswith("data:image/"):
        return path
    mime, _ = mimetypes.guess_type(path)
    mime = mime or "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def render_avatar_html(avatar_path: str, fallback_initials: str, css_class: str = "post-avatar") -> str:
    valid = resolve_image_path(avatar_path)
    if valid:
        uri = image_to_data_uri(valid)
        return f'<div class="{css_class}"><img src="{uri}" alt="{fallback_initials}"/></div>'
    return f'<div class="{css_class}">{html.escape(fallback_initials)}</div>'


def inject_story_avatar_css(stories, seen_ids):
    rules = []
    for s in stories:
        if s["id"] == 0:
            has_own_story = bool(s.get("image"))
            is_grey = (not has_own_story) or (0 in seen_ids)
        else:
            has_own_story = False
            is_grey = s["id"] in seen_ids

        ring = (
            "linear-gradient(#D8D8D8, #D8D8D8)"
            if is_grey
            else "linear-gradient(45deg, #f09433 0%, #e6683c 25%, #dc2743 50%, #cc2366 75%, #bc1888 100%)"
        )
        valid = resolve_image_path(s.get("avatar_img", ""))
        if valid:
            uri = image_to_data_uri(valid)
            rules.append(f"""
            div.st-key-story_btn_{s['id']} button[data-testid="stBaseButton-secondary"] {{
                background: url("{uri}") center/cover no-repeat padding-box, {ring} border-box !important;
                color: transparent !important;
            }}
            """)
        elif is_grey:
            rules.append(f"""
            div.st-key-story_btn_{s['id']} button[data-testid="stBaseButton-secondary"] {{
                background: linear-gradient(#F4F4F4, #F4F4F4) padding-box, {ring} border-box !important;
            }}
            """)
        if s["id"] == 0 and has_own_story:
            rules.append("""
            div.st-key-story_btn_0 button::after {
                display: none !important;
            }
            """)
    if rules:
        st.markdown(f"<style>{''.join(rules)}</style>", unsafe_allow_html=True)


def get_post_avatar_class(username: str) -> str:
    if username == CURRENT_USER:
        own_story = next((s for s in st.session_state.stories if s.get("is_you")), None)
        if not own_story or not own_story.get("image"):
            return "post-avatar no-ring"
        if 0 in st.session_state.seen_stories:
            return "post-avatar grey-ring"
        return "post-avatar"

    story = next(
        (s for s in st.session_state.stories if not s.get("is_you") and s["name"] == username),
        None,
    )
    if story is None:
        return "post-avatar no-ring"
    if story["id"] in st.session_state.seen_stories:
        return "post-avatar grey-ring"
    return "post-avatar"


def render_post_media(image_paths, pid=None):
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    valid_paths = [resolve_image_path(p) for p in image_paths]
    valid_paths = [p for p in valid_paths if p is not None]

    if not valid_paths:
        first_hint = image_paths[0] if image_paths else "images/post.jpg"
        st.markdown(
            f'<div class="img-placeholder">'
            f'<div style="font-size:14px; font-weight:600; color:#555;">Photo Placeholder</div>'
            f'<div style="font-size:11px; margin-top:4px;">Put your photo at: <code>{first_hint}</code></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        return

    heart_html = '<div class="dbltap-heart"></div>'
    if len(valid_paths) == 1:
        uri = image_to_data_uri(valid_paths[0])
        st.markdown(
            f'<div class="ig-media-wrap" data-pid="{pid}">'
            f'<div class="ig-slide" style="margin-bottom:6px;"><img src="{uri}" alt="post"/></div>'
            f'{heart_html}</div>',
            unsafe_allow_html=True,
        )
        return

    total = len(valid_paths)
    slides_html = []
    for idx, p in enumerate(valid_paths, start=1):
        uri = image_to_data_uri(p)
        slides_html.append(
            f'<div class="ig-slide">'
            f'<img src="{uri}" alt="slide {idx}"/>'
            f'<div class="ig-slide-badge">{idx}/{total}</div>'
            f'</div>'
        )
    dots_html = "".join(f'<span class="ig-dot {"active" if i == 0 else ""}"></span>' for i in range(total))
    st.markdown(
        f'<div class="ig-media-wrap" data-pid="{pid}">'
        f'<div class="ig-carousel">{"".join(slides_html)}</div>'
        f'{heart_html}</div>'
        f'<div class="ig-dots">{dots_html}</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# 2.6 JS INJECTORS (Right-Click Sentiment + Story Hold-to-Pause + Swipe/Auto-Next)
# ==============================================================================
def inject_interactive_js():
    with st.container(key="ig_js_host"):
        components.html("""
        <script>
        (function() {
            try {
                const doc = window.parent.document;

                let popup = doc.getElementById("ig-sentiment-popup");
                if (!popup) {
                    popup = doc.createElement("div");
                    popup.id = "ig-sentiment-popup";
                    popup.style.cssText = `
                        position: fixed;
                        z-index: 2147483647;
                        display: none;
                        min-width: 195px;
                        max-width: 265px;
                        background: #FFFFFF;
                        border: 1px solid #DBDBDB;
                        border-radius: 14px;
                        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.18);
                        padding: 10px 13px;
                        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                        pointer-events: auto;
                    `;
                    doc.body.appendChild(popup);
                }

                if (doc.__igCleanup) {
                    doc.__igCleanup();
                }

                const onContextMenu = function(e) {
                    const el = e.target && e.target.nodeType === 1 ? e.target : (e.target ? e.target.parentElement : null);
                    const target = el ? el.closest(".sentiment-target") : null;
                    if (!target) {
                        popup.style.display = "none";
                        return;
                    }
                    e.preventDefault();
                    e.stopPropagation();

                    if (!doc.body.contains(popup)) {
                        doc.body.appendChild(popup);
                    }

                    const label   = target.getAttribute("data-sentiment") || "Neutral";
                    const emoji   = target.getAttribute("data-emoji") || "😐";
                    const bg      = target.getAttribute("data-bg") || "#F1F3F4";
                    const color   = target.getAttribute("data-color") || "#3C4043";
                    const bdr     = target.getAttribute("data-border") || "#DADCE0";

                    const lrDisp  = target.getAttribute("data-lr-display") || label;
                    const lrEmoji = target.getAttribute("data-lr-emoji") || emoji;
                    const lrBg    = target.getAttribute("data-lr-bg") || bg;
                    const lrColor = target.getAttribute("data-lr-color") || color;
                    const lrBdr   = target.getAttribute("data-lr-border") || bdr;
                    const model   = target.getAttribute("data-model") || "TF-IDF + LinearSVC & LogReg";

                    popup.innerHTML = `
                        <div style="font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:0.6px; color:#8E8E8E; margin-bottom:7px;">
                            Sentiment Analysis
                        </div>
                        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:6px;">
                            <span style="font-size:11px; font-weight:600; color:#555;">LinearSVC</span>
                            <span style="display:inline-flex; align-items:center; gap:5px; background:${bg}; color:${color}; border:1px solid ${bdr}; border-radius:20px; padding:3px 10px; font-size:12.5px; font-weight:700;">
                                <span>${emoji}</span><span>${label}</span>
                            </span>
                        </div>
                        <div style="display:flex; align-items:center; justify-content:space-between; gap:8px;">
                            <span style="font-size:11px; font-weight:600; color:#555;">LogReg</span>
                            <span style="display:inline-flex; align-items:center; gap:5px; background:${lrBg}; color:${lrColor}; border:1px solid ${lrBdr}; border-radius:20px; padding:3px 10px; font-size:12.5px; font-weight:700;">
                                <span>${lrEmoji}</span><span>${lrDisp}</span>
                            </span>
                        </div>
                        <div style="font-size:9.5px; color:#8E8E8E; margin-top:7px; border-top:1px solid #F0F0F0; padding-top:5px;">
                            Backend: <b style="color:#555555;">${model}</b>
                        </div>
                    `;

                    popup.style.display = "block";
                    const rect = popup.getBoundingClientRect();
                    let left = e.clientX;
                    let top  = e.clientY;
                    if (left + rect.width > window.parent.innerWidth - 12) left = window.parent.innerWidth - rect.width - 12;
                    if (top + rect.height > window.parent.innerHeight - 12) top = window.parent.innerHeight - rect.height - 12;
                    popup.style.left = Math.max(8, left) + "px";
                    popup.style.top  = Math.max(8, top) + "px";
                };

                const hidePopup = () => { popup.style.display = "none"; };
                const onKeyDown = (e) => { if (e.key === "Escape") popup.style.display = "none"; };

                let startX = 0;
                let pressTime = 0;

                const isCommentActive = () => {
                    const ae = doc.activeElement;
                    const inInput = !!(ae && ae.closest && ae.closest('div[class*="st-key-story_bar_in_"]'));
                    const inDialog = !!doc.querySelector('div[data-testid="stDialog"]');
                    return inInput || inDialog;
                };

                const syncStoryPause = () => {
                    const bar = doc.querySelector(".story-progress-fill");
                    if (!bar) return;
                    bar.style.animationPlayState = isCommentActive() ? "paused" : "running";
                };

                const onFocusIn = () => syncStoryPause();
                const onFocusOut = () => setTimeout(syncStoryPause, 60);

                const dialogObserver = new MutationObserver(() => {
                    if (doc.querySelector(".story-progress-fill")) {
                        syncStoryPause();
                    }
                });
                dialogObserver.observe(doc.body, { childList: true, subtree: true });

                const pauseStory = (e) => {
                    const el = e.target && e.target.nodeType === 1 ? e.target : (e.target ? e.target.parentElement : null);
                    if (el && el.closest(".story-tall-frame")) {
                        startX = e.clientX;
                        pressTime = Date.now();
                        const bar = doc.querySelector(".story-progress-fill");
                        const pill = doc.querySelector(".story-pause-pill");
                        if (bar) bar.style.animationPlayState = "paused";
                        if (pill) pill.style.display = "block";
                    }
                };
                const resumeStory = (e) => {
                    const el = e.target && e.target.nodeType === 1 ? e.target : (e.target ? e.target.parentElement : null);
                    const frame = el ? el.closest(".story-tall-frame") : null;
                    const bar = doc.querySelector(".story-progress-fill");
                    const pill = doc.querySelector(".story-pause-pill");
                    if (bar && !isCommentActive()) bar.style.animationPlayState = "running";
                    if (pill) pill.style.display = "none";

                    if (frame) {
                        const dx = e.clientX - startX;
                        const heldMs = Date.now() - pressTime;
                        const nextBtn = doc.querySelector('div[class*="st-key-story_next_"] button');
                        const prevBtn = doc.querySelector('div[class*="st-key-story_prev_"] button');

                        if (dx < -30 && nextBtn) {
                            nextBtn.click();
                        } else if (dx > 30 && prevBtn) {
                            prevBtn.click();
                        } else if (heldMs < 240) {
                            const rect = frame.getBoundingClientRect();
                            const relX = e.clientX - rect.left;
                            if (relX > rect.width * 0.65 && nextBtn) {
                                nextBtn.click();
                            } else if (relX < rect.width * 0.35 && prevBtn) {
                                prevBtn.click();
                            }
                        }
                    }
                };
                const onAnimEnd = (e) => {
                    if (isCommentActive()) return;
                    if (e.target && e.target.classList && e.target.classList.contains("story-progress-fill")) {
                        const nextBtn = doc.querySelector('div[class*="st-key-story_next_"] button');
                        if (nextBtn) nextBtn.click();
                    }
                };

                const onDblClick = (e) => {
                    const el = e.target && e.target.nodeType === 1 ? e.target : (e.target ? e.target.parentElement : null);
                    const wrap = el ? el.closest(".ig-media-wrap") : null;
                    if (!wrap) return;
                    const heart = wrap.querySelector(".dbltap-heart");
                    if (heart) {
                        heart.classList.remove("pop");
                        void heart.offsetWidth;
                        heart.classList.add("pop");
                    }
                    const pid = wrap.getAttribute("data-pid");
                    if (pid) {
                        const unlikedBtn = doc.querySelector(`.st-key-unliked_${pid} button`);
                        if (unlikedBtn) {
                            setTimeout(() => unlikedBtn.click(), 420);
                        }
                    }
                };

                doc.addEventListener("contextmenu", onContextMenu, true);
                doc.addEventListener("click", hidePopup, true);
                doc.addEventListener("keydown", onKeyDown, true);
                doc.addEventListener("scroll", hidePopup, true);
                doc.addEventListener("focusin", onFocusIn, true);
                doc.addEventListener("focusout", onFocusOut, true);
                doc.addEventListener("pointerdown", pauseStory, true);
                doc.addEventListener("pointerup", resumeStory, true);
                doc.addEventListener("pointercancel", resumeStory, true);
                doc.addEventListener("animationend", onAnimEnd, true);
                doc.addEventListener("dblclick", onDblClick, true);

                doc.__igCleanup = () => {
                    dialogObserver.disconnect();
                    doc.removeEventListener("contextmenu", onContextMenu, true);
                    doc.removeEventListener("click", hidePopup, true);
                    doc.removeEventListener("keydown", onKeyDown, true);
                    doc.removeEventListener("scroll", hidePopup, true);
                    doc.removeEventListener("focusin", onFocusIn, true);
                    doc.removeEventListener("focusout", onFocusOut, true);
                    doc.removeEventListener("pointerdown", pauseStory, true);
                    doc.removeEventListener("pointerup", resumeStory, true);
                    doc.removeEventListener("pointercancel", resumeStory, true);
                    doc.removeEventListener("animationend", onAnimEnd, true);
                    doc.removeEventListener("dblclick", onDblClick, true);
                };
            } catch (err) {
                console.error("IG JS Error:", err);
            }
        })();
        </script>
        """, height=1)


def sentiment_attrs(text: str) -> str:
    svc_label, lr_display, lr_label, model_name = predict_sentiment_both(text)
    s_meta = SENTIMENT_META.get(svc_label, SENTIMENT_META["Neutral"])
    l_meta = SENTIMENT_META.get(lr_label, SENTIMENT_META["Neutral"])
    return (
        f'data-sentiment="{html.escape(svc_label, quote=True)}" '
        f'data-emoji="{s_meta["emoji"]}" '
        f'data-bg="{s_meta["bg"]}" '
        f'data-color="{s_meta["color"]}" '
        f'data-border="{s_meta["border"]}" '
        f'data-lr-display="{html.escape(lr_display, quote=True)}" '
        f'data-lr-emoji="{l_meta["emoji"]}" '
        f'data-lr-bg="{l_meta["bg"]}" '
        f'data-lr-color="{l_meta["color"]}" '
        f'data-lr-border="{l_meta["border"]}" '
        f'data-model="{html.escape(model_name, quote=True)}"'
    )


# ==============================================================================
# 3. SESSION STATE (Stories + 7 Posts)
# ==============================================================================
DEFAULT_STATE = {
    "active_tab": "home",
    "active_story_id": None,
    "story_scan_result": None,
    "seen_stories": set(),
    "profile_bio": "☆☆☆",
    "show_prof_drawer": False,
    "analytics_dialog": None,
}

for k, v in DEFAULT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v.copy() if isinstance(v, set) else v

if "stories" not in st.session_state or len(st.session_state.stories) < 7:
    st.session_state.stories = [
        {"id": 0, "name": "Your story", "initials": "JM", "avatar_img": "images/head1.jpeg", "is_you": True, "time": "Upload", "image": None, "fallback_text": "",
         "liked": False, "comments": []},
        {"id": 1, "name": "britnchan", "initials": "BC", "avatar_img": "images/head2.jpeg", "is_you": False, "time": "2h", "image": "images/story1.jpg",
         "fallback_text": "Promo arini je! Beli 2 kopi dapat free cake, mmg berbaloi gila!",
         "liked": False, "comments": [
             {"user": "jiemin_10", "avatar_img": "images/head1.jpeg", "text": "Wah looks so fun weh, running kat field with everyone!", "show_lemma": False},
             {"user": "bell_lh", "avatar_img": "images/head3.jpeg", "text": "The sky is sooo nice lah, tapi looks super tiring haha.", "show_lemma": False},
         ]},
        {"id": 2, "name": "stellang_0815", "initials": "SL", "avatar_img": "images/head12.jpeg", "is_you": False, "time": "4h", "image": "images/story2.jpg",
         "fallback_text": "Malam ini walking bawah Supertree, the lights memang cantik gilaaa!",
         "liked": False, "comments": [
             {"user": "britnchan", "avatar_img": "images/head2.jpeg", "text": "Supertree lights mmg cantik gila, enjoy your trip kat Singapore!", "show_lemma": False},
         ]},
        {"id": 3, "name": "rouen_17", "initials": "KF", "avatar_img": "images/head4.jpeg", "is_you": False, "time": "6h", "image": "images/story3.jpg",
         "fallback_text": "Bad day + hujan lebat = perfect combo Roti selamat, I yang tak selamat. Payung pun dah give up",
         "liked": False, "comments": [
             {"user": "g_weinie", "avatar_img": "images/head6.jpeg", "text": "Kat mana this cafe? Nak try their coffee also lah!", "show_lemma": False},
         ]},
        {"id": 4, "name": "jk2233", "initials": "TR", "avatar_img": "images/head9.jpeg", "is_you": False, "time": "9h", "image": "images/story5.jpeg",
         "fallback_text": "ssh syg tidur semalam",
         "liked": False, "comments": [
             {"user": "koweiwei4694", "avatar_img": "images/head11.jpeg", "text": "Alamak almost forgot to submit, stress gila!", "show_lemma": False},
         ]},
        {"id": 5, "name": "bell_lh", "initials": "BL", "avatar_img": "images/head3.jpeg", "is_you": False, "time": "11h", "image": "images/story4.jpeg",
         "fallback_text": "tertouched kakak2 belanja makanan",
         "liked": False, "comments": [
             {"user": "jiemin_10", "avatar_img": "images/head1.jpeg", "text": "Nampak sedap gila weh, ajak la next time!", "show_lemma": False},
         ]},
        {"id": 6, "name": "yuen1379", "initials": "JK", "avatar_img": "images/head18.jpg", "is_you": False, "time": "14h", "image": "images/story6.jpg",
         "fallback_text": "Bosn abg blum pulang",
         "liked": False, "comments": [
             {"user": "rouen_17", "avatar_img": "images/head4.jpeg", "text": "Fighting weh! Jangan lupa tidur cukup jugak.", "show_lemma": False},
         ]},
    ]
else:
    for _s in st.session_state.stories:
        _s.setdefault("liked", False)
        _s.setdefault("comments", [])

if "posts" not in st.session_state:
    st.session_state.posts = [
        # --- POST 1: MODEL 1 (Dict + Rule-Based) ---
        {
            "id": 1,
            "username": "jiemin_10",
            "avatar": "JM",
            "avatar_img": "images/head1.jpeg",
            "location": "The Exchange 106, TRX",
            "images": ["post1.jpeg", "images/post1_2.jpeg"],
            "model_type": "rule_dict",
            "model_label": MODEL_LABELS["rule_dict"],
            "caption": "Visited a fintech company on the 77th floor with the gang today! The KL view from up here is crazy nice lah, learned a lot from the sharing session too🙌😊.",
            "likes": 149,
            "liked": False,
            "reposts": 3,
            "shares": 34,
            "saved": False,
            "show_lemma": False,
            "time": "2 hours ago",
            "comments": [
                {"user": "jk2233", "avatar_img": "images/head9.jpeg", "text": "The view from 77th floor is insane weh, looks like such a fun and awesome trip! 😍", "show_lemma": False},
                {"user": "yandi_103", "avatar_img": "images/head7.jpeg", "text": "The KL view is sooo nice lah, tapi 77th floor looks scary high, I am afraid of heights!😰", "show_lemma": False},
                {"user": "koweiwei4694", "avatar_img": "images/head11.jpeg", "text": "Which fintech company did you guys visit kat TRX? Is it part of your uni module? 🤔", "show_lemma": False},
                {"user": "ballbala_10", "avatar_img": "images/head14.jpeg", "text": "So jealous lah😩😭, I stuck doing assignments all day, really tired and stressed already.", "show_lemma": False},
            ],
        },
        # --- POST 2: MODEL 2 (spaCy + Rojak Rules) ---
        {
            "id": 2,
            "username": "g_weinie",
            "avatar": "GW",
            "avatar_img": "images/head6.jpeg",
            "location": "Chasing Sunset Cafe, Malacca",
            "images": ["images/post2.jpg", "images/post2_2.jpg"],
            "model_type": "spacy",
            "model_label": MODEL_LABELS["spacy"],
            "caption": "Massive western platter sharing session dgn friends! Crispy fried chicken🍗, aglio olio🍝, cheesy wedges and iced drinks mmg sedap gila lah🤤❤️, brought my film camera too!",
            "likes": 182,
            "liked": False,
            "reposts": 6,
            "shares": 27,
            "saved": False,
            "show_lemma": False,
            "time": "5 hours ago",
            "comments": [
                {"user": "britnchan", "avatar_img": "images/head2.jpeg", "text": "Omg the platter looks soooo sedap and crispy! 😍😍😍 Love the cute heart ketchup on the fries!", "show_lemma": False},
                {"user": "bell_lh", "avatar_img": "images/head3.jpeg", "text": "Food looks great and tasty lah 😊, cuma looks a bit oily and expensive for students haha.😅💸", "show_lemma": False},
                {"user": "stellang0815", "avatar_img": "images/head12.jpeg", "text": "What Fujifilm disposable camera is that? And how much is the sharing platter kat there?", "show_lemma": False},
                {"user": "aisyah_my", "avatar_img": "images/head10.jpeg", "text": "Went there last weekend, the queue was super long and the service was quite slow lah. 😤🙄", "show_lemma": False},
            ],
        },
        # --- POST 3: MODEL 3 (ByT5-small Fine-Tuned) ---
        {
            "id": 3,
            "username": "koweiwei4694",
            "avatar": "BC",
            "avatar_img": "images/head11.jpeg",
            "location": "TAR UMT Setapak, Kuala Lumpur",
            "images": ["images/post3.jpeg", "images/post3_2.jpeg", "images/post3_3.jpeg"],
            "model_type": "byt5",
            "model_label": MODEL_LABELS["byt5"],
            "caption": "She got the degree, we got the bragging rights 😏 Banana pun boleh jadi supporter terbaik, tau tak? 🍌 #BookPrize #ProudSiblings",
            "likes": 126,
            "liked": False,
            "reposts": 4,
            "shares": 19,
            "saved": False,
            "show_lemma": False,
            "time": "Yesterday",
            "comments": [
                {"user": "jiemin_10", "avatar_img": "images/head1.jpeg", "text": "Eh banana tu siapa ah? Paling steal the show lah 🤣", "show_lemma": False},
                {"user": "rouen_17", "avatar_img": "images/head4.jpeg", "text": "Book Prize?! Wah otak dia memang bukan calang-calang", "show_lemma": False},
                {"user": "yandi_103", "avatar_img": "images/head7.jpeg", "text": "Haih, I wish I got the Book Prize too... study mati-mati pun tak dapat 😞", "show_lemma": False},
                {"user": "jk2233", "avatar_img": "images/head9.jpeg", "text": "Kena frame gambar ni, memang legend!!", "show_lemma": False},
                {"user": "enqi_103", "avatar_img": "images/head15.jpg", "text": "Banana squad funny gila 😂 tapi kenapa I tak ada kawan macam ni nak support graduation I 😢", "show_lemma": False},
                {"user": "wygan_313", "avatar_img": "images/head16.jpeg", "text": "Photo ni ambil kat padang ke? Ada parking tak kat situ?", "show_lemma": False},
            ],
        },
        # --- POST 4: MODEL 1 (Dict + Rule-Based) ---
        {
            "id": 4,
            "username": "stellang_0815",
            "avatar": "JM",
            "avatar_img": "images/head12.jpeg",
            "location": "Anytime Fitness, Setapak",
            "images": ["images/post4.jpeg", "images/post4_2.jpeg", "images/post4_3.jpg"],
            "model_type": "rule_dict",
            "model_label": MODEL_LABELS["rule_dict"],
            "caption": "Gym life update! 🏋️‍♀️✨ Happy gila tengok badan makin fit and strong sekarang, tapi angkat heavy weights mmg penat nak mati 😭 Nak maintain physique pun susah and tiring gila lah, mixed feelings betul 😅💪",
            "likes": 204,
            "liked": False,
            "reposts": 5,
            "shares": 41,
            "saved": False,
            "show_lemma": False,
            "time": "1 day ago",
            "comments": [
                {"user": "g_weinie", "avatar_img": "images/head6.jpeg", "text": "Wah makin fit and cantik lah! 😍 Keep going, result dia mmg berbaloi sangat! 🔥", "show_lemma": False},
                {"user": "britnchan", "avatar_img": "images/head2.jpeg", "text": "Respect weh 👏 tapi aku baru dengar heavy weights pun dah rasa penat and malas nak pergi gym 😂", "show_lemma": False},
                {"user": "yandi_103", "avatar_img": "images/head7.jpeg", "text": "Betul tu, nak jaga diet dgn workout tiap minggu mmg stress and tiring gila 😩", "show_lemma": False},
                {"user": "stellang0815", "avatar_img": "images/head12.jpeg", "text": "Ini gym kat mana ya? Monthly membership fee dia berapa ringgit? 🤔", "show_lemma": False},
                {"user": "jk2233", "avatar_img": "images/head9.jpeg", "text": "Mantap lah! 💪 Lepas ni boleh join TARCIAN Run sekali confirm laju gila! 🙌", "show_lemma": False},
                {"user": "ballbala_10", "avatar_img": "images/head14.jpeg", "text": "Sakit badan lepas leg day tu mmg tak tahan lah, jalan pun susah 😭", "show_lemma": False},
            ],
        },
        # --- POST 5: MODEL 2 (spaCy + Rojak Rules) ---
        {
            "id": 5,
            "username": "jiawenn_nn",
            "avatar": "RE",
            "avatar_img": "images/head17.jpeg",
            "location": "Kuang Eik Clinic, Muar",
            "images": ["images/post5.jpeg", "images/post5_2.jpeg"],
            "model_type": "spacy",
            "model_label": MODEL_LABELS["spacy"],
            "caption": "Sial betul hari ni 😭 Tengah jalan tadi tergelincir jatuh, lutut terus tercedera and kaki terseliuh teruk 🤕 Sekarang kena sapu ubat and makan painkiller je, sakit gila and mood terus down lah 😞💔",
            "likes": 95,
            "liked": False,
            "reposts": 2,
            "shares": 15,
            "saved": False,
            "show_lemma": False,
            "time": "2 days ago",
            "comments": [
                {"user": "jiemin_10", "avatar_img": "images/head1.jpeg", "text": "Alamak kesiannya! 😢 Cepat sembuh ya, jangan banyak jalan dulu rest kat rumah 🤍", "show_lemma": False},
                {"user": "bell_lh", "avatar_img": "images/head3.jpeg", "text": "Adui nampak sakit gila lutut tu 😭 Dah pergi klinik check x-ray ke belum?", "show_lemma": False},
                {"user": "aisyah_my", "avatar_img": "images/head10.jpeg", "text": "Ubat sapu tu beli kat pharmacy mana? Memang berkesan ke untuk terseliuh? 🤔", "show_lemma": False},
                {"user": "koweiwei4694", "avatar_img": "images/head11.jpeg", "text": "Take care weh! Nasib baik tak patah tulang, harap cepat baik and sihat balik soon 💪😊", "show_lemma": False},
                {"user": "enqi_103", "avatar_img": "images/head15.jpg", "text": "Aku pernah jatuh macam ni jugak dulu, memang pedih and susah nak tidur malam 😫", "show_lemma": False},
                {"user": "wygan_313", "avatar_img": "images/head16.jpeg", "text": "Get well soon! Nanti dah okay kita pergi makan sedap-sedap to cheer you up 🍜✨", "show_lemma": False},
            ],
        },
        # --- POST 6: MODEL 3 (ByT5-small Fine-Tuned) ---
        {
            "id": 6,
            "username": "rooms_kl",
            "avatar": "PV",
            "avatar_img": "images/head8.png",
            "location": "PV15 Platinum Lake Condo, Setapak",
            "images": ["images/post6.jpeg", "images/post6_2.jpeg", "images/post6_3.jpeg", "images/post6_4.jpeg"],
            "model_type": "byt5",
            "model_label": MODEL_LABELS["byt5"],
            "caption": "PV15 Setapak Room for Rent 🏢 Bilik available sekarang untuk student TAR UMT. High-speed Wi-Fi included, cleaning service 2 weeks sekali, and sewa dah termasuk bil air dan elektrik. Bawah condo ada banyak kedai makan dan sangat dekat dengan bus stop. DM for viewing.",
            "likes": 168,
            "liked": False,
            "reposts": 12,
            "shares": 45,
            "saved": False,
            "show_lemma": False,
            "time": "3 days ago",
            "comments": [
                {"user": "stellang0815", "avatar_img": "images/head12.jpeg", "text": "Hi, master room or medium room yang available? Monthly rental berapa ya? 🤔", "show_lemma": False},
                {"user": "koweiwei4694", "avatar_img": "images/head11.jpeg", "text": "Lokasi PV15 mmg best and convenient gila! 😍 Turun bawah je terus ada kedai makan dgn bus stop 👍", "show_lemma": False},
                {"user": "ballbala_10", "avatar_img": "images/head14.jpeg", "text": "Harga sewa kat sini biasanya mahal sikit, tapi ok lah sebab dah include utilities dgn cleaning service 😅", "show_lemma": False},
                {"user": "aisyah_my", "avatar_img": "images/head10.jpeg", "text": "Lift kat PV15 waktu pagi selalu jammed and tunggu lama sangat, stress nak pergi kelas 😤", "show_lemma": False},
                {"user": "wygan_313", "avatar_img": "images/head16.jpeg", "text": "Ada parking lot sekali tak? And deposit kena bayar berapa bulan?", "show_lemma": False},
                {"user": "britnchan", "avatar_img": "images/head2.jpeg", "text": "Bilik nampak bersih and luas lah! ✨ Sesuai sangat untuk student yang cari tempat selesa 😊", "show_lemma": False},
            ],
        },
        # --- POST 7: MODEL 1 (Rule + Dict) — 20th Birthday Celebration ---
        {
            "id": 7,
            "username": "g_weinie",
            "avatar": "GW",
            "avatar_img": "images/head6.jpeg",
            "location": "The Roof, Bandar Utama",
            "images": ["images/post7.jpeg", "images/post7_2.jpeg", "images/post7_3.jpeg"],
            "model_type": "rule_dict",
            "model_label": MODEL_LABELS["rule_dict"],
            "caption": "Officially 20! 🎂✨ Thank you semua my besties yg datang celebrate birthday dgn aku malam ni, cake sedap gila and vibes mmg best sangat lah 🥂🥳 Feeling so blessed entering my 20s! 💖🎈",
            "likes": 218,
            "liked": False,
            "reposts": 5,
            "shares": 39,
            "saved": False,
            "show_lemma": False,
            "time": "4 days ago",
            "comments": [
                {"user": "jiemin_10", "avatar_img": "images/head1.jpeg", "text": "Happy 20th birthday babe!! 🎂❤️ Stay pretty and happy selalu, love you lots! 🥰✨", "show_lemma": False},
                {"user": "stellang_0815", "avatar_img": "images/head12.jpeg", "text": "Cantik gila the birthday cake and outfit! 😍 Enjoy your 20s weh! 🥳🥂", "show_lemma": False},
                {"user": "britnchan", "avatar_img": "images/head2.jpeg", "text": "Happy birthday weinie! 🥳 Malam ni fun gila lah, tapi esok pagi ada 8am class confirm mengantuk nak mati 😅😭", "show_lemma": False},
                {"user": "koweiwei4694", "avatar_img": "images/head11.jpeg", "text": "Ini restaurant kat mana ya? Birthday cake tu order dari bakery mana? 🤔", "show_lemma": False},
                {"user": "ballbala_10", "avatar_img": "images/head14.jpeg", "text": "Jealous lah korang celebrate kat sana 😭 aku stuck kat rumah buat assignment sampai stress gila 😩", "show_lemma": False},
            ],
        },
    ]


# ==============================================================================
# 3.5 CALLBACKS & DIALOGS (Comments Sheet + Profile Post Detail Sheet)
# ==============================================================================
def _toggle_post_cm_lemma(post_id: int, idx: int):
    post = next((p for p in st.session_state.posts if p["id"] == post_id), None)
    if post and 0 <= idx < len(post["comments"]):
        post["comments"][idx]["show_lemma"] = not post["comments"][idx]["show_lemma"]


def _add_post_cm(post_id: int, input_key: str):
    txt = st.session_state.get(input_key, "").strip()
    if txt:
        post = next((p for p in st.session_state.posts if p["id"] == post_id), None)
        if post:
            post["comments"].append({
                "user": CURRENT_USER,
                "avatar_img": "images/head1.jpeg",
                "text": txt,
                "show_lemma": False,
            })
        st.session_state[input_key] = ""


def _delete_post_cm(post_id: int, idx: int):
    post = next((p for p in st.session_state.posts if p["id"] == post_id), None)
    if post and 0 <= idx < len(post["comments"]) and post["comments"][idx]["user"] == CURRENT_USER:
        post["comments"].pop(idx)


def _toggle_story_cm_lemma(story_id: int, idx: int):
    story = next((s for s in st.session_state.stories if s["id"] == story_id), None)
    if story and 0 <= idx < len(story["comments"]):
        story["comments"][idx]["show_lemma"] = not story["comments"][idx]["show_lemma"]


def _add_story_cm(story_id: int, input_key: str):
    txt = st.session_state.get(input_key, "").strip()
    if txt:
        story = next((s for s in st.session_state.stories if s["id"] == story_id), None)
        if story:
            story["comments"].append({
                "user": CURRENT_USER,
                "avatar_img": "images/head1.jpeg",
                "text": txt,
                "show_lemma": False,
            })
        st.session_state[input_key] = ""


def _delete_story_cm(story_id: int, idx: int):
    story = next((s for s in st.session_state.stories if s["id"] == story_id), None)
    if story and 0 <= idx < len(story["comments"]) and story["comments"][idx]["user"] == CURRENT_USER:
        story["comments"].pop(idx)


@st.dialog(" ", width="small")
def open_comments_sheet(post_id: int):
    post = next((p for p in st.session_state.posts if p["id"] == post_id), None)
    if not post:
        return

    st.markdown('<div class="sheet-handle"></div><div class="sheet-title">Comments</div>', unsafe_allow_html=True)

    if not post["comments"]:
        st.markdown(
            '<div style="text-align:center; color:#8E8E8E; font-size:13px; padding:18px 0;">No comments yet. Be the first to comment!</div>',
            unsafe_allow_html=True,
        )

    for idx, cm in enumerate(post["comments"]):
        avatar_html = render_avatar_html(cm.get("avatar_img", ""), cm["user"][:2].upper(), css_class="cm-avatar")
        attrs = sentiment_attrs(cm["text"])
        st.markdown(
            f'<div class="cm-row sentiment-target" {attrs}>'
            f'{avatar_html}'
            f'<div style="flex:1;">'
            f'<div style="font-size:13px;"><b>{html.escape(cm["user"])}</b> <span style="color:#8E8E8E; font-size:11.5px;">· 2h</span></div>'
            f'<div style="font-size:13.5px; color:#000; margin-top:2px;">{html.escape(cm["text"])}</div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        cm_label = "See Original" if cm["show_lemma"] else "Lemmatise"
        if cm["user"] == CURRENT_USER:
            b_lem, b_del, _sp = st.columns([1.4, 0.9, 2.3], gap="small")
            with b_lem:
                st.button(
                    cm_label,
                    key=f"modal_cm_lem_{post_id}_{idx}",
                    on_click=_toggle_post_cm_lemma,
                    args=(post_id, idx),
                )
            with b_del:
                st.button(
                    "Delete",
                    key=f"modal_cm_del_{post_id}_{idx}",
                    on_click=_delete_post_cm,
                    args=(post_id, idx),
                )
        else:
            st.button(
                cm_label,
                key=f"modal_cm_lem_{post_id}_{idx}",
                on_click=_toggle_post_cm_lemma,
                args=(post_id, idx),
            )

        if cm["show_lemma"]:
            cm_lemma = lemmatise_by_model(cm["text"], post["model_type"])
            st.markdown(
                f'<div class="lemma-output sentiment-target" {attrs} style="margin-left:42px;">'
                f'{html.escape(cm_lemma)}'
                f'<div class="lemma-model-hint">Model: {post["model_label"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div style="margin-bottom:8px;"></div>', unsafe_allow_html=True)

    st.markdown('<div style="border-top:1px solid #EFEFEF; margin:10px 0 8px 0;"></div>', unsafe_allow_html=True)
    in_key = f"modal_cm_in_{post_id}"
    c_in, c_send = st.columns([4.2, 1])
    with c_in:
        st.text_input(
            "Comment",
            key=in_key,
            placeholder=f"Add a comment for {post['username']}...",
            label_visibility="collapsed",
            on_change=_add_post_cm,
            args=(post_id, in_key),
        )
    with c_send:
        st.button(
            "Post",
            key=f"modal_cm_send_{post_id}",
            on_click=_add_post_cm,
            args=(post_id, in_key),
        )


@st.dialog(" ", width="small")
def open_profile_post_dialog(post_id: int):
    post = next((p for p in st.session_state.posts if p["id"] == post_id), None)
    if not post:
        return
    st.markdown('<div class="sheet-handle"></div><div class="sheet-title">Post</div>', unsafe_allow_html=True)
    pill_cls = {
        "rule_dict": "model-pill-rule",
        "spacy": "model-pill-spacy",
        "byt5": "model-pill-byt5",
    }.get(post["model_type"], "model-pill")
    p_avatar = render_avatar_html(
        post.get("avatar_img", ""),
        post["avatar"],
        css_class=get_post_avatar_class(post["username"]),
    )
    ph_left, ph_more = st.columns([5.3, 0.7], gap="small")
    with ph_left:
        st.markdown(
            f'<div class="post-header">'
            f'<div class="post-user-info">{p_avatar}'
            f'<div><div class="post-username">{html.escape(post["username"])}</div>'
            f'<div class="post-location">{html.escape(post["location"])}</div></div></div>'
            f'<div class="{pill_cls}">{post["model_label"]}</div></div>',
            unsafe_allow_html=True,
        )
    with ph_more:
        with st.popover("⋯", use_container_width=True):
            st.markdown('<div style="font-size:12.5px; font-weight:700; color:#111; margin-bottom:6px;">⚙️ Post Options</div>', unsafe_allow_html=True)
            model_opts = ["rule_dict", "spacy", "byt5"]
            new_m = st.selectbox(
                "Switch Lemmatiser",
                options=model_opts,
                index=model_opts.index(post["model_type"]),
                format_func=lambda x: MODEL_LABELS[x],
                key=f"chg_mdl_prof_{post['id']}",
            )
            if new_m != post["model_type"]:
                post["model_type"] = new_m
                post["model_label"] = MODEL_LABELS[new_m]
                st.rerun()
            if post["username"] == CURRENT_USER:
                if st.button("🗑️ Delete Post", key=f"del_post_prof_{post['id']}", use_container_width=True):
                    st.session_state.posts = [p for p in st.session_state.posts if p["id"] != post["id"]]
                    st.rerun()
    render_post_media(post["images"], post["id"])
    cap_attrs = sentiment_attrs(post["caption"])
    st.markdown(
        f'<div class="post-caption sentiment-target" {cap_attrs}>'
        f'<b>{html.escape(post["username"])}</b> {html.escape(post["caption"])}'
        f'</div>',
        unsafe_allow_html=True,
    )
    lemma_res = lemmatise_by_model(post["caption"], post["model_type"])
    st.markdown(
        f'<div class="lemma-output sentiment-target" {cap_attrs}>'
        f'<div class="lemma-tag">Lemmatised ({post["model_label"]})</div>'
        f'{html.escape(lemma_res)}</div>',
        unsafe_allow_html=True,
    )
    st.caption(f"❤️ {post['likes']} likes  ·  💬 {len(post['comments'])} comments  ·  {post['time']}")


@st.dialog(" ", width="small")
def open_story_comments_sheet(story_id: int):
    story = next((s for s in st.session_state.stories if s["id"] == story_id), None)
    if not story:
        return

    st.markdown('<div class="sheet-handle"></div><div class="sheet-title">Story Comments</div>', unsafe_allow_html=True)

    if not story["comments"]:
        st.markdown(
            '<div style="text-align:center; color:#8E8E8E; font-size:13px; padding:18px 0;">No comments yet. Be the first to comment!</div>',
            unsafe_allow_html=True,
        )

    for idx, cm in enumerate(story["comments"]):
        avatar_html = render_avatar_html(cm.get("avatar_img", ""), cm["user"][:2].upper(), css_class="cm-avatar")
        attrs = sentiment_attrs(cm["text"])
        st.markdown(
            f'<div class="cm-row sentiment-target" {attrs}>'
            f'{avatar_html}'
            f'<div style="flex:1;">'
            f'<div style="font-size:13px;"><b>{html.escape(cm["user"])}</b> <span style="color:#8E8E8E; font-size:11.5px;">· just now</span></div>'
            f'<div style="font-size:13.5px; color:#000; margin-top:2px;">{html.escape(cm["text"])}</div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        cm_label = "See Original" if cm["show_lemma"] else "Lemmatise"
        if cm["user"] == CURRENT_USER:
            b_lem, b_del, _sp = st.columns([1.4, 0.9, 2.3], gap="small")
            with b_lem:
                st.button(
                    cm_label,
                    key=f"story_modal_lem_{story_id}_{idx}",
                    on_click=_toggle_story_cm_lemma,
                    args=(story_id, idx),
                )
            with b_del:
                st.button(
                    "Delete",
                    key=f"story_modal_del_{story_id}_{idx}",
                    on_click=_delete_story_cm,
                    args=(story_id, idx),
                )
        else:
            st.button(
                cm_label,
                key=f"story_modal_lem_{story_id}_{idx}",
                on_click=_toggle_story_cm_lemma,
                args=(story_id, idx),
            )

        if cm["show_lemma"]:
            cm_lemma = lemmatise_by_model(cm["text"], "spacy")
            st.markdown(
                f'<div class="lemma-output sentiment-target" {attrs} style="margin-left:42px;">'
                f'{html.escape(cm_lemma)}'
                f'<div class="lemma-model-hint">Model: spaCy + Rojak Rules</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div style="margin-bottom:8px;"></div>', unsafe_allow_html=True)

    st.markdown('<div style="border-top:1px solid #EFEFEF; margin:10px 0 8px 0;"></div>', unsafe_allow_html=True)
    s_in_key = f"story_modal_in_{story_id}"
    c_in, c_send = st.columns([4.2, 1])
    with c_in:
        st.text_input(
            "Story Comment",
            key=s_in_key,
            placeholder=f"Add a comment for {story['name']}...",
            label_visibility="collapsed",
            on_change=_add_story_cm,
            args=(story_id, s_in_key),
        )
    with c_send:
        st.button(
            "Post",
            key=f"story_modal_send_{story_id}",
            on_click=_add_story_cm,
            args=(story_id, s_in_key),
        )


@st.cache_data(show_spinner=False)
def get_sentiment_eval_metrics():
    return {
        "LinearSVC": [49.17, 37.80, 47.50],
        "LogReg":    [46.67, 37.60, 46.80],
    }


def render_ig_grouped_bar_svg(title: str, groups: list, metric_names: list, data_map: dict) -> str:
    colors = ["#833AB4", "#E1306C", "#F77737"]  
    W, H = 370, 235
    pad_l, pad_r, pad_t, pad_b = 32, 12, 22, 38
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    grid_svg = []
    for v in range(0, 101, 20):
        y = pad_t + plot_h * (1 - v / 100.0)
        grid_svg.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" stroke="#EFEFEF" stroke-width="1"/>')
        grid_svg.append(f'<text x="{pad_l - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="9" fill="#8E8E8E">{v}</text>')

    bars_svg = []
    n_groups = len(groups)
    n_metrics = len(metric_names)
    group_w = plot_w / n_groups
    bar_w = min(24, (group_w * 0.72) / n_metrics)
    total_bars_w = bar_w * n_metrics + (n_metrics - 1) * 3

    for gi, gname in enumerate(groups):
        gx_center = pad_l + group_w * (gi + 0.5)
        start_x = gx_center - total_bars_w / 2.0
        vals = data_map[gname]
        for mi, val in enumerate(vals):
            bx = start_x + mi * (bar_w + 3)
            bh = max(2.0, plot_h * (val / 100.0))
            by = pad_t + plot_h - bh
            bars_svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{colors[mi % 3]}"/>'
            )
            bars_svg.append(
                f'<text x="{bx + bar_w/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#262626">{val:.2f}</text>'
            )
        bars_svg.append(
            f'<text x="{gx_center:.1f}" y="{H - 14}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#262626">{html.escape(gname)}</text>'
        )

    legend_html = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:10px;font-weight:500;color:#444;white-space:nowrap;">'
        f'<span style="width:8px;height:8px;border-radius:2px;background:{colors[i % 3]};display:inline-block;flex-shrink:0;"></span>'
        f'{html.escape(m)}</span>'
        for i, m in enumerate(metric_names)
    )

    return (
        f'<div style="background:#FFFFFF;border:1px solid #EFEFEF;border-radius:16px;padding:12px 10px 6px 10px;margin-top:2px;">'
        f'<div style="text-align:center;font-size:13px;font-weight:700;color:#111;margin-bottom:6px;">{html.escape(title)}</div>'
        f'<div style="display:flex;justify-content:center;flex-wrap:wrap;gap:8px;margin-bottom:4px;">{legend_html}</div>'
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;">'
        f'{"".join(grid_svg)}'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{W - pad_r}" y2="{pad_t + plot_h}" stroke="#DBDBDB" stroke-width="1.2"/>'
        f'{"".join(bars_svg)}'
        f'</svg></div>'
    )


@st.dialog(" ", width="small")
def open_model_analytics_dialog(view_type: str = "lemma"):
    st.markdown('<div class="sheet-handle"></div>', unsafe_allow_html=True)
    if view_type == "lemma":
        st.markdown('<div class="sheet-title">Lemmatisation Model Scores</div>', unsafe_allow_html=True)
        lemma_data = {
            "Rule + Dict": [18.00, 89.84, 94.50],
            "spaCy":       [33.33, 91.29, 94.99],
            "ByT5-small":  [8.22,  61.54, 68.80],
        }
        svg_html = render_ig_grouped_bar_svg(
            "Rojak Lemmatisation Model Comparison (%)",
            ["Rule + Dict", "spaCy", "ByT5-small"],
            ["Exact Match (%)", "Word Acc (%)", "Char Acc (%)"],
            lemma_data,
        )
        st.markdown(svg_html, unsafe_allow_html=True)
        st.markdown(
            '<div class="ig-winner-card">'
            '<div class="ig-winner-trophy">🏆</div>'
            '<div>'
            '<div class="ig-winner-title">Winner: spaCy Hybrid Model</div>'
            '<div class="ig-winner-desc">Leads across all metrics with <b>33.33% Exact Match</b>, <b>91.29% Word Accuracy</b>, and <b>94.99% Character Accuracy</b>! ✨</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="sheet-title">Sentiment Analysis Scores</div>', unsafe_allow_html=True)
        sent_data = get_sentiment_eval_metrics()
        svg_html = render_ig_grouped_bar_svg(
            "Sentiment Model Comparison (%)",
            list(sent_data.keys()),
            ["Accuracy (%)", "Macro F1 (%)", "Weighted F1 (%)"],
            sent_data,
        )
        st.markdown(svg_html, unsafe_allow_html=True)
        st.markdown(
            '<div class="ig-winner-card">'
            '<div class="ig-winner-trophy">🏆</div>'
            '<div>'
            '<div class="ig-winner-title">Winner: LinearSVC (TF-IDF)</div>'
            '<div class="ig-winner-desc">Outperforms Logistic Regression on the Final Test Set with <b>49.17% Accuracy</b> and <b>47.50% Weighted F1</b>! 🎯</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )


inject_interactive_js()

# ==============================================================================
# 4. STORY VIEWER MODE
# ==============================================================================
if st.session_state.active_tab == "story":
    stories_list = st.session_state.stories
    cur_idx = next(
        (i for i, s in enumerate(stories_list) if s["id"] == st.session_state.active_story_id),
        0,
    )
    story = stories_list[cur_idx]

    if story["id"] != 0 or story.get("image"):
        st.session_state.seen_stories.add(story["id"])

    sh1, sh_prev, sh_next, sh_more, sh_close = st.columns([3.5, 0.5, 0.5, 0.9, 0.7])
    with sh1:
        s_avatar = render_avatar_html(story.get("avatar_img", ""), story["initials"], css_class="post-avatar")
        st.markdown(
            f'<div class="post-user-info" style="padding:2px 0 6px 0;">'
            f'{s_avatar}'
            f'<div><div class="post-username">{story["name"]} '
            f'<span style="font-weight:400; color:#737373; font-size:12px;">· {story["time"]}</span></div>'
            f'<div class="post-location">Story</div></div></div>',
            unsafe_allow_html=True,
        )

    with sh_prev:
        if st.button("‹", key=f"story_prev_{story['id']}", help="Previous Story"):
            st.session_state.story_scan_result = None
            if cur_idx > 0:
                st.session_state.active_story_id = stories_list[cur_idx - 1]["id"]
            else:
                st.session_state.active_tab = "home"
                st.session_state.active_story_id = None
            st.rerun()

    with sh_next:
        if st.button("›", key=f"story_next_{story['id']}", help="Next Story"):
            st.session_state.story_scan_result = None
            if cur_idx + 1 < len(stories_list):
                st.session_state.active_story_id = stories_list[cur_idx + 1]["id"]
            else:
                st.session_state.active_tab = "home"
                st.session_state.active_story_id = None
            st.rerun()

    if story["is_you"]:
        uploaded_story_file = st.file_uploader(
            "Upload Story Photo",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="your_story_uploader",
        )
        if uploaded_story_file is not None:
            sig = (uploaded_story_file.name, uploaded_story_file.size)
            if story.get("uploaded_sig") != sig:
                mime = uploaded_story_file.type or "image/jpeg"
                b64 = base64.b64encode(uploaded_story_file.getvalue()).decode("utf-8")
                story["image"] = f"data:{mime};base64,{b64}"
                story["time"] = "Just now"
                story["uploaded_sig"] = sig
                st.session_state.seen_stories.discard(0)
                st.session_state.story_scan_result = None

    valid_story_img = resolve_image_path(story.get("image"))
    if not (story["is_you"] and not valid_story_img):
        st.markdown('<div class="story-progress-bg"><div class="story-progress-fill"></div></div>', unsafe_allow_html=True)

    with sh_more:
        with st.popover("⋯", use_container_width=True):
            st.markdown('<div style="font-size:13px; font-weight:700; color:#111; margin-bottom:6px;">✨ Story Lens</div>', unsafe_allow_html=True)
            story_model = st.selectbox(
                "Model",
                options=["spacy", "rule_dict", "byt5"],
                format_func=lambda x: MODEL_LABELS[x],
                label_visibility="collapsed",
            )
            with st.expander("Advanced", expanded=False):
                min_conf = st.slider("Min Confidence (%)", 0, 100, 40, 5)
                upscale = st.slider("Upscale", 1.0, 3.0, 1.5, 0.5)

            if st.button("Scan & Lemmatise", key=f"pop_scan_{story['id']}", use_container_width=True):
                if valid_story_img is not None:
                    overlays, full_text, engine, err_msg = extract_ar_boxes_from_image(
                        valid_story_img, model_type=story_model, min_conf=min_conf, upscale=upscale
                    )
                    if overlays:
                        s_label, s_model = predict_sentiment(full_text)
                        short_sm = "LinearSVC" if "LinearSVC" in s_model else "Lexicon"
                        st.session_state.story_scan_result = {
                            "story_id": story["id"],
                            "overlays": overlays,
                            "engine": engine,
                            "model_label": MODEL_LABELS[story_model],
                            "sentiment": s_label,
                            "sent_model": short_sm,
                        }
                    else:
                        st.session_state.story_scan_result = {
                            "story_id": story["id"],
                            "error": err_msg or "No readable text detected.",
                        }
                elif not story["is_you"] and story["fallback_text"]:
                    full_text = story["fallback_text"]
                    s_label, s_model = predict_sentiment(full_text)
                    short_sm = "LinearSVC" if "LinearSVC" in s_model else "Lexicon"
                    st.session_state.story_scan_result = {
                        "story_id": story["id"],
                        "overlays": [{
                            "left": 8, "top": 40, "width": 84, "height": 18,
                            "font_px": 14, "kind": "dark",
                            "orig": full_text, "lemma": lemmatise_by_model(full_text, story_model),
                        }],
                        "engine": "Demo Text",
                        "model_label": MODEL_LABELS[story_model],
                        "sentiment": s_label,
                        "sent_model": short_sm,
                    }
                else:
                    st.session_state.story_scan_result = {"story_id": story["id"], "error": "Please upload a photo first."}
                st.rerun()

            if st.session_state.story_scan_result and st.session_state.story_scan_result.get("story_id") == story["id"]:
                if st.button("Reset Original", key=f"pop_reset_{story['id']}", use_container_width=True):
                    st.session_state.story_scan_result = None
                    st.rerun()

            if story["is_you"] and story.get("image"):
                if st.button("Delete Story", key="pop_del_story_0", use_container_width=True):
                    story["image"] = None
                    story["time"] = "Upload"
                    story.pop("uploaded_sig", None)
                    st.session_state.story_scan_result = None
                    st.session_state.seen_stories.discard(0)
                    st.rerun()

    with sh_close:
        if st.button("", icon=":material/close:", key="close_story", use_container_width=True):
            st.session_state.active_tab = "home"
            st.session_state.active_story_id = None
            st.session_state.story_scan_result = None
            st.rerun()

    res = st.session_state.story_scan_result
    has_ar = bool(res and res.get("story_id") == story["id"] and res.get("overlays"))

    ar_pills_html = ""
    scan_beam_html = ""
    ar_badge_html = ""
    if has_ar:
        scan_beam_html = '<div class="scan-beam"></div>'
        for ov in res["overlays"]:
            pill_cls = "light-pill" if ov.get("kind") == "light" else "dark-pill"
            ar_pills_html += (
                f'<div class="ar-lemma-pill {pill_cls}" '
                f'style="left:{ov["left"]}%; top:{ov["top"]}%; width:{ov["width"]}%; height:{ov["height"]}%; '
                f'font-size:{ov.get("font_px", 13)}px;">'
                f'{html.escape(ov["lemma"])}</div>'
            )
        s_meta = SENTIMENT_META.get(res["sentiment"], SENTIMENT_META["Neutral"])
        sm_tag = res.get("sent_model", "LinearSVC")
        ar_badge_html = (
            f'<div class="story-ar-badge">'
            f'✨ {res["model_label"]} · {s_meta["emoji"]} {res["sentiment"]} ({sm_tag})'
            f'</div>'
        )

    pause_pill_html = '<div class="story-pause-pill">⏸ Paused</div>'

    if valid_story_img:
        uri = image_to_data_uri(valid_story_img)
        st.markdown(
            f'<div class="story-tall-frame">'
            f'{pause_pill_html}{scan_beam_html}'
            f'<div class="story-media-wrap"><img src="{uri}" draggable="false" alt="story"/>{ar_pills_html}</div>'
            f'{ar_badge_html}'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        display_text = res["overlays"][0]["lemma"] if has_ar else (story["fallback_text"] or "Upload a Story photo with text above, then tap ⋯ to scan.")
        quote_style = 'style="background:rgba(18,18,22,0.88); border-color:#4DA3FF;"' if has_ar else ""
        hint_html = (
            f'<div style="font-size:11px; color:#AAAAAA;">Put photo at <code>{story["image"]}</code> · Tap <b>⋯</b> to scan</div>'
            if story["image"] else '<div style="font-size:11px; color:#AAAAAA;">AR Story Scanner</div>'
        )
        st.markdown(
            f'<div class="story-tall-frame">'
            f'{pause_pill_html}{scan_beam_html}'
            f'<div class="story-placeholder-inner">'
            f'<div class="story-quote-card" {quote_style}>"{html.escape(display_text)}"</div>'
            f'{hint_html}</div>'
            f'{ar_badge_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    if res and res.get("story_id") == story["id"] and res.get("error"):
        st.warning(res["error"])

    sb_in, sb_like, sb_cm, sb_share = st.columns([3.5, 0.55, 0.72, 0.50], gap="small")
    with sb_in:
        bar_in_key = f"story_bar_in_{story['id']}"
        st.text_input(
            "Add comment",
            key=bar_in_key,
            placeholder="Add comment...",
            label_visibility="collapsed",
            on_change=_add_story_cm,
            args=(story["id"], bar_in_key),
        )
    with sb_like:
        if story["liked"]:
            if st.button("", key=f"story_liked_{story['id']}", use_container_width=True):
                story["liked"] = False
                st.rerun()
        else:
            if st.button("", icon=":material/favorite:", key=f"story_unliked_{story['id']}", use_container_width=True):
                story["liked"] = True
                st.rerun()
    with sb_cm:
        cm_cnt = len(story["comments"])
        cm_btn_txt = f"{cm_cnt}" if cm_cnt > 0 else ""
        if st.button(cm_btn_txt, icon=":material/chat_bubble:", key=f"story_cm_open_{story['id']}", use_container_width=True):
            open_story_comments_sheet(story["id"])
    with sb_share:
        st.button("", icon=":material/send:", key=f"story_share_{story['id']}", use_container_width=True)

# ==============================================================================
# 5. MAIN APP VIEW (Top Bar + Home / NLP Lab / Create / Profile + Bottom Bar)
# ==============================================================================
else:
    # Different Top Bar for Profile vs Other Tabs
    if st.session_state.active_tab == "profile":
        pt1, pt2, pt3 = st.columns([1, 4, 1])
        with pt1:
            if st.button("", icon=":material/add:", key="prof_top_plus", help="Create Post"):
                st.session_state.show_prof_drawer = False
                st.session_state.active_tab = "create"
                st.rerun()
        with pt2:
            st.markdown(
                f'<div class="prof-topbar-title">🔒 {CURRENT_USER} <span style="font-size:13px;">▾</span></div>',
                unsafe_allow_html=True,
            )
        with pt3:
            if st.button("☰", key="prof_top_menu_btn", help="Insights & Menu", use_container_width=True):
                st.session_state.show_prof_drawer = not st.session_state.show_prof_drawer
                st.rerun()
    else:
        t1, t2, t3 = st.columns([1, 4, 1])
        with t1:
            if st.button("", icon=":material/add:", key="top_plus", help="Create Post"):
                st.session_state.active_tab = "create"
                st.rerun()
        with t2:
            st.markdown('<div class="ig-logo">Instagram</div>', unsafe_allow_html=True)
        with t3:
            heart_svg = (
                '<div style="display:flex; justify-content:flex-end; padding-top:4px;">'
                '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#000000" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"></path>'
                '</svg></div>'
            )
            st.markdown(heart_svg, unsafe_allow_html=True)

    # --- TAB 1: HOME FEED ---
    if st.session_state.active_tab == "home":
        inject_story_avatar_css(st.session_state.stories, st.session_state.seen_stories)

        with st.container(key="story_scroll_bar"):
            s_cols = st.columns(len(st.session_state.stories), gap="small")
            for idx, s in enumerate(st.session_state.stories):
                with s_cols[idx]:
                    if st.button(s["initials"], key=f"story_btn_{s['id']}"):
                        st.session_state.active_story_id = s["id"]
                        st.session_state.story_scan_result = None
                        st.session_state.active_tab = "story"
                        st.rerun()
                    st.markdown(f'<div class="story-name">{s["name"]}</div>', unsafe_allow_html=True)

        st.markdown('<div class="stories-divider"></div>', unsafe_allow_html=True)

        for post in st.session_state.posts:
            pid = post["id"]
            pill_cls = {
                "rule_dict": "model-pill-rule",
                "spacy": "model-pill-spacy",
                "byt5": "model-pill-byt5",
            }.get(post["model_type"], "model-pill")
            p_avatar = render_avatar_html(
                post.get("avatar_img", ""),
                post["avatar"],
                css_class=get_post_avatar_class(post["username"]),
            )
            header_html = (
                f'<div class="post-header">'
                f'<div class="post-user-info">'
                f'{p_avatar}'
                f'<div><div class="post-username">{post["username"]}</div>'
                f'<div class="post-location">{post["location"]}</div></div></div>'
                f'<div class="{pill_cls}">{post["model_label"]}</div></div>'
            )
            ph_left, ph_more = st.columns([5.3, 0.7], gap="small")
            with ph_left:
                st.markdown(header_html, unsafe_allow_html=True)
            with ph_more:
                with st.popover("⋯", use_container_width=True):
                    st.markdown('<div style="font-size:12.5px; font-weight:700; color:#111; margin-bottom:6px;">⚙️ Post Options</div>', unsafe_allow_html=True)
                    model_opts = ["rule_dict", "spacy", "byt5"]
                    new_m = st.selectbox(
                        "Switch Lemmatiser",
                        options=model_opts,
                        index=model_opts.index(post["model_type"]),
                        format_func=lambda x: MODEL_LABELS[x],
                        key=f"chg_mdl_home_{pid}",
                    )
                    if new_m != post["model_type"]:
                        post["model_type"] = new_m
                        post["model_label"] = MODEL_LABELS[new_m]
                        st.rerun()
                    if post["username"] == CURRENT_USER:
                        if st.button("🗑️ Delete Post", key=f"del_post_home_{pid}", use_container_width=True):
                            st.session_state.posts = [p for p in st.session_state.posts if p["id"] != pid]
                            st.rerun()

            render_post_media(post["images"], pid)

            a1, a2, a3, a4, spacer, a5 = st.columns([0.95, 0.72, 0.72, 0.85, 2.0, 0.45], gap="small")
            with a1:
                if post["liked"]:
                    if st.button(f"{post['likes']}", key=f"liked_{pid}"):
                        post["liked"] = False
                        post["likes"] -= 1
                        st.rerun()
                else:
                    if st.button(f"{post['likes']}", icon=":material/favorite:", key=f"unliked_{pid}"):
                        post["liked"] = True
                        post["likes"] += 1
                        st.rerun()
            with a2:
                if st.button(f"{len(post['comments'])}", icon=":material/chat_bubble:", key=f"cm_btn_{pid}"):
                    open_comments_sheet(pid)
            with a3:
                if st.button(f"{post['reposts']}", icon=":material/repeat:", key=f"repost_{pid}"):
                    post["reposts"] += 1
                    st.rerun()
            with a4:
                st.button(f"{post['shares']}", icon=":material/send:", key=f"share_{pid}")
            with a5:
                save_key = f"saved_{pid}" if post["saved"] else f"unsaved_{pid}"
                if st.button("", icon=":material/bookmark:", key=save_key):
                    post["saved"] = not post["saved"]
                    st.rerun()

            cap_attrs = sentiment_attrs(post["caption"])
            st.markdown(
                f'<div class="post-caption sentiment-target" {cap_attrs}>'
                f'<b>{html.escape(post["username"])}</b> {html.escape(post["caption"])}'
                f'</div>',
                unsafe_allow_html=True,
            )

            action_word = "See Original" if post["show_lemma"] else "Lemmatise"
            if st.button(f"{post['time']} · {action_word}", key=f"lemma_post_{pid}"):
                post["show_lemma"] = not post["show_lemma"]
                st.rerun()

            if post["show_lemma"]:
                lemma_res = lemmatise_by_model(post["caption"], post["model_type"])
                st.markdown(
                    f'<div class="lemma-output sentiment-target" {cap_attrs}>'
                    f'{html.escape(lemma_res)}'
                    f'<div class="lemma-model-hint">Model: {post["model_label"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="post-divider"></div>', unsafe_allow_html=True)

    # --- TAB 2: NLP LAB (3-Model Live Comparison) ---
    elif st.session_state.active_tab == "word":
        st.markdown('<div style="font-size:16px; font-weight:700; margin:10px 0 4px 0;">NLP Lab (3-Model Comparison)</div>', unsafe_allow_html=True)
        st.caption("Compare Rule + Dict, spaCy, ByT5-small, and Sentiment Analysis live.")
        text_input = st.text_input("Enter word or sentence", placeholder="e.g., Aku menyanyikan lagu kat rumah sangaaattt best lah!", label_visibility="collapsed")
        if text_input and text_input.strip():
            raw = text_input.strip()
            rule_out = lemmatise_rule_based(raw)
            spacy_out = lemmatise_spacy(raw)
            byt5_out = lemmatise_byt5(raw)
            s_label, s_model = predict_sentiment(raw)
            s_meta = SENTIMENT_META.get(s_label, SENTIMENT_META["Neutral"])

            st.markdown(
                f'<div style="background:#F8F9FA; border-radius:10px; padding:12px; margin-top:8px; font-size:13px;">'
                f'<div class="lemma-tag">1. Rule + Dict</div><div style="margin-bottom:8px; color:#000;">{html.escape(rule_out)}</div>'
                f'<div class="lemma-tag">2. spaCy</div><div style="margin-bottom:8px; color:#000;">{html.escape(spacy_out)}</div>'
                f'<div class="lemma-tag" style="color:#5B21B6;">3. ByT5-small</div><div style="margin-bottom:8px; color:#000;">{html.escape(byt5_out)}</div>'
                f'<div class="lemma-tag">Sentiment Analysis ({s_model})</div>'
                f'<span style="display:inline-block; background:{s_meta["bg"]}; color:{s_meta["color"]}; border:1px solid {s_meta["border"]}; border-radius:14px; padding:2px 10px; font-weight:700; font-size:12px;">'
                f'{s_meta["emoji"]} {s_label}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # --- TAB 3: CREATE POST ---
    elif st.session_state.active_tab == "create":
        st.markdown('<div style="font-size:16px; font-weight:700; margin:10px 0 4px 0;">New Post</div>', unsafe_allow_html=True)
        with st.form("new_post_form"):
            username = st.text_input("Username", value=CURRENT_USER)
            location = st.text_input("Location", value="Kuala Lumpur, Malaysia")
            model_choice = st.selectbox(
                "Lemmatiser Model",
                options=["rule_dict", "spacy", "byt5"],
                format_func=lambda x: MODEL_LABELS[x],
            )
            caption = st.text_area("Write a caption...", placeholder="Type a Bahasa Rojak caption...")
            uploaded_imgs = st.file_uploader(
                "Upload Photos (select 1 or more)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            submitted = st.form_submit_button("Share")
            if submitted:
                if not caption.strip():
                    st.warning("Please write a caption before sharing.")
                else:
                    new_id = max(p["id"] for p in st.session_state.posts) + 1
                    saved_paths = []
                    if uploaded_imgs:
                        for up in uploaded_imgs:
                            mime = up.type or "image/jpeg"
                            b64 = base64.b64encode(up.getvalue()).decode("utf-8")
                            saved_paths.append(f"data:{mime};base64,{b64}")
                    else:
                        saved_paths = ["images/post2.jpg"]

                    st.session_state.posts.insert(0, {
                        "id": new_id,
                        "username": username.strip() or CURRENT_USER,
                        "avatar": (username.strip()[:2] or "JM").upper(),
                        "avatar_img": "images/head1.jpeg",
                        "location": location.strip() or "Malaysia",
                        "images": saved_paths,
                        "model_type": model_choice,
                        "model_label": MODEL_LABELS[model_choice],
                        "caption": caption.strip(),
                        "likes": 1,
                        "liked": False,
                        "reposts": 0,
                        "shares": 0,
                        "saved": False,
                        "show_lemma": False,
                        "time": "Just now",
                        "comments": [],
                    })
                    st.session_state.active_tab = "profile"
                    st.rerun()

    # --- TAB 4: PROFILE PAGE (Matching Your Real IG Screenshot) ---
    elif st.session_state.active_tab == "profile":
        if st.session_state.show_prof_drawer:
            with st.container(key="prof_right_drawer"):
                st.markdown('<div style="font-size:12px; font-weight:700; color:#8E8E8E; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:8px;"> Model Insights</div>', unsafe_allow_html=True)
                if st.button(" Lemmatisation Scores", key="menu_eval_lemma", use_container_width=True):
                    st.session_state.show_prof_drawer = False
                    st.session_state.analytics_dialog = "lemma"
                    st.rerun()
                if st.button(" Sentiment Scores", key="menu_eval_sent", use_container_width=True):
                    st.session_state.show_prof_drawer = False
                    st.session_state.analytics_dialog = "sentiment"
                    st.rerun()

        if st.session_state.analytics_dialog:
            _dlg_type = st.session_state.analytics_dialog
            st.session_state.analytics_dialog = None
            open_model_analytics_dialog(_dlg_type)

        my_posts = [p for p in st.session_state.posts if p["username"] == CURRENT_USER]
        prof_img = resolve_image_path("images/head1.jpeg")
        avatar_inner = f'<img src="{image_to_data_uri(prof_img)}" alt="JM"/>' if prof_img else "JM"

        st.markdown(
            f'<div class="prof-header-wrap">'
            f'<div class="prof-avatar-box">'
            f'<div class="prof-avatar-circle">{avatar_inner}</div>'
            f'<div class="prof-avatar-plus">+</div>'
            f'</div>'
            f'<div class="prof-stats-col">'
            f'<div class="prof-display-name">Jie Min</div>'
            f'<div class="prof-stats-row">'
            f'<div><div class="prof-stat-num">{len(my_posts)}</div><div class="prof-stat-lbl">posts</div></div>'
            f'<div><div class="prof-stat-num">168</div><div class="prof-stat-lbl">followers</div></div>'
            f'<div><div class="prof-stat-num">222</div><div class="prof-stat-lbl">following</div></div>'
            f'</div></div></div>'
            f'<div class="prof-bio">{html.escape(st.session_state.profile_bio)}</div>',
            unsafe_allow_html=True,
        )

        with st.container(key="prof_actions_row"):
            pb1, pb2, pb3 = st.columns([1.2, 1.2, 0.9], gap="small")
            with pb1:
                with st.popover("Edit profile", use_container_width=True):
                    new_bio = st.text_input("Bio", value=st.session_state.profile_bio)
                    if st.button("Save Bio", key="save_bio_btn"):
                        st.session_state.profile_bio = new_bio
                        st.rerun()
            with pb2:
                st.button("Share profile", key="prof_btn_share", use_container_width=True)
            with pb3:
                if st.button("+ Post", key="prof_btn_new", use_container_width=True):
                    st.session_state.show_prof_drawer = False
                    st.session_state.active_tab = "create"
                    st.rerun()

        # Story Highlights Row
        hl2_img = resolve_image_path("images/head2.jpeg")
        hl3_img = resolve_image_path("images/head3.jpeg")
        hl2_inner = f'<img src="{image_to_data_uri(hl2_img)}"/>' if hl2_img else "👨‍👩‍👧‍👦"
        hl3_inner = f'<img src="{image_to_data_uri(hl3_img)}"/>' if hl3_img else "😊"

        st.markdown(
            f'<div class="prof-highlights">'
            f'<div class="prof-hl-item"><div class="prof-hl-circle">+</div><div class="prof-hl-label">New</div></div>'
            f'<div class="prof-hl-item"><div class="prof-hl-circle" style="background:#111;color:#fff;font-size:20px;">💿</div><div class="prof-hl-label">Music</div></div>'
            f'<div class="prof-hl-item"><div class="prof-hl-circle">{hl2_inner}</div><div class="prof-hl-label">family\'s</div></div>'
            f'<div class="prof-hl-item"><div class="prof-hl-circle">{hl3_inner}</div><div class="prof-hl-label">24\'</div></div>'
            f'</div>'
            f'<div class="prof-tabs-bar">'
            f'<div class="prof-tab-item active">⊞ Posts</div>'
            f'<div class="prof-tab-item">▷ Reels</div>'
            f'<div class="prof-tab-item">⇄ Reposts</div>'
            f'<div class="prof-tab-item">👤 Tagged</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 3-Column Post Grid of Your Own Posts
        if not my_posts:
            st.markdown(
                '<div style="text-align:center; padding:34px 12px; color:#8E8E8E; font-size:13px;">'
                '<div style="font-size:28px; margin-bottom:6px;">📷</div>'
                'No posts yet. Tap <b>+ Post</b> above to share your first Bahasa Rojak post!'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            for row_start in range(0, len(my_posts), 3):
                cols = st.columns(3, gap="small")
                for col_idx, p in enumerate(my_posts[row_start:row_start + 3]):
                    with cols[col_idx]:
                        first_img = resolve_image_path(p["images"][0]) if p["images"] else None
                        short_tag = {"rule_dict": "Rule+Dict", "spacy": "spaCy", "byt5": "ByT5"}.get(p["model_type"], "NLP")
                        if first_img:
                            thumb_inner = f'<img src="{image_to_data_uri(first_img)}" alt="post"/>'
                        else:
                            thumb_inner = f'<div style="font-size:11px; color:#888; text-align:center; padding:6px;">{html.escape(p["location"][:18])}</div>'
                        st.markdown(
                            f'<div class="prof-grid-thumb">{thumb_inner}'
                            f'<div class="prof-grid-badge">{short_tag}</div></div>',
                            unsafe_allow_html=True,
                        )
                        if st.button("View", key=f"prof_open_{p['id']}", use_container_width=True):
                            open_profile_post_dialog(p["id"])

        st.markdown('<div style="height: 85px;"></div>', unsafe_allow_html=True)
    # --- INSTAGRAM BOTTOM NAVIGATION BAR ---
    with st.container(key="ig_bottom_nav"):
        b1, b2, b3, b4, b5 = st.columns(5, gap="small")
        with b1:
            if st.button("", icon=":material/home:", key="nav_home", help="Home", use_container_width=True):
                st.session_state.show_prof_drawer = False
                st.session_state.active_tab = "home"
                st.rerun()
        with b2:
            st.button("", icon=":material/smart_display:", key="nav_reels", help="Reels", use_container_width=True)
        with b3:
            st.button("", icon=":material/send:", key="nav_dm", help="Messages", use_container_width=True)
        with b4:
            if st.button("", icon=":material/search:", key="nav_word", help="NLP Lab", use_container_width=True):
                st.session_state.show_prof_drawer = False
                st.session_state.active_tab = "word"
                st.rerun()
        with b5:
            if st.button("", icon=":material/person:", key="nav_profile", help="Profile", use_container_width=True):
                st.session_state.show_prof_drawer = False
                st.session_state.active_tab = "profile"
                st.rerun()