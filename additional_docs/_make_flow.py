"""Generate process_flow.png for the docs."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

OUT = os.path.join(os.path.dirname(__file__), "process_flow.png")

# Colors
BG = "#0d0f14"
SURFACE = "#13161d"
TEXT = "#e2e6f0"
MUTED = "#8a93b0"
COL = {
    "data":   "#4f8fff",
    "fe":     "#3fc88a",
    "text":   "#a78bfa",
    "model":  "#f59e0b",
    "eval":   "#e05a3a",
    "prod":   "#f472b6",
}

fig, ax = plt.subplots(figsize=(20, 11))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 20)
ax.set_ylim(0, 11)
ax.axis("off")

def box(x, y, w, h, label, sub, color):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.18",
                       linewidth=1.4, edgecolor=color, facecolor=SURFACE)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 0.32, label, ha="center", va="top",
            color=color, fontsize=11, fontweight="bold")
    ax.text(x + w/2, y + h/2 - 0.15, sub, ha="center", va="center",
            color=TEXT, fontsize=8.5, wrap=True)

def arrow(x1, y1, x2, y2, color=MUTED):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle="-|>", mutation_scale=14,
                        color=color, lw=1.2, alpha=0.85)
    ax.add_patch(a)

# Title
ax.text(10, 10.55, "TRIAL CONVERSION MODELING  ·  END-TO-END PIPELINE",
        ha="center", color=COL["data"], fontsize=14, fontfamily="monospace",
        fontweight="bold")
ax.text(10, 10.15, "650 users · 12.9% positive · 5 CSVs · F1 = 0.339 @ thr=0.260 (RandomForest balanced)",
        ha="center", color=MUTED, fontsize=10)

# Row 1 — Data ingest (5 boxes)
y1 = 8.2
labels = [
    ("trial_users.csv", "650 × n  ·  target", COL["data"]),
    ("product_usage.csv", "1 row / user\nsessions, features", COL["data"]),
    ("support_interactions.csv", "1 row / user\ntickets, sentiment", COL["data"]),
    ("community_activity.csv", "1 row / user\nposts, answers", COL["data"]),
    ("support_prompts.csv", "568 rows / 344 users\nFREE TEXT", COL["text"]),
]
for i, (lab, sub, c) in enumerate(labels):
    box(0.3 + i*3.95, y1, 3.65, 1.35, lab, sub, c)

# Row 2 — Join
y2 = 6.5
box(1.5, y2, 9.5, 1.2, "§2  MASTER LEFT-JOIN on user_id",
    "Keep all 650 users (incl. dropouts)  ·  NaN = informative signal", COL["fe"])
box(12.0, y2, 6.5, 1.2, "§9-10  TEXT AGGREGATE",
    "Lexicon counts + issue/channel pivot  ·  OOF TF-IDF stacker (1 column)", COL["text"])

# arrows row 1 → row 2
for i in range(4):
    arrow(0.3 + i*3.95 + 1.8, y1, 6.25, y2 + 1.2)
arrow(0.3 + 4*3.95 + 1.8, y1, 15.25, y2 + 1.2)

# Row 3 — Feature engineering
y3 = 4.85
box(0.3, y3, 4.5, 1.25, "§4  MISSING INDICATORS",
    "*__was_missing  BEFORE imputation\npreserves 'never contacted' signal", COL["fe"])
box(5.0, y3, 4.5, 1.25, "§7  RATIOS & DATES",
    "active_ratio · ttv_ratio · recency_norm\ntotal_minutes · community_engagement", COL["fe"])
box(9.7, y3, 4.5, 1.25, "§8  SUPPORT FEATURES",
    "flags · bins · interactions\nsent×tickets · esc×tickets · support_burden", COL["fe"])
box(14.4, y3, 4.5, 1.25, "§10  tfidf_oof_pred",
    "5-fold OOF logreg on TF-IDF\nONE leakage-free column", COL["text"])

arrow(6.25, y2, 2.55, y3 + 1.25)
arrow(6.25, y2, 7.25, y3 + 1.25)
arrow(6.25, y2, 11.95, y3 + 1.25)
arrow(15.25, y2, 16.65, y3 + 1.25)

# Row 4 — Modeling
y4 = 3.05
box(0.3, y4, 6.2, 1.4, "§12  CV HARNESS (Stratified 5-fold)",
    "ColumnTransformer INSIDE fold\n(median+scale  ·  most_frequent+OHE)\ncv_oof → OOF probabilities", COL["model"])
box(6.8, y4, 6.2, 1.4, "§13-17  MODEL ZOO",
    "LogReg(balanced) · RF(balanced_subsample)\nGBM · LightGBM · XGBoost (scale_pos_weight≈6.7)\nSMOTE/Undersample · Tuned LGBM · Stacked",
    COL["model"])
box(13.3, y4, 5.6, 1.4, "§18-19  THRESHOLD TUNING",
    "PR curve from OOF\nF1@0.5 = 0.045  →  F1@0.26 = 0.339\n7.5× lift from threshold alone", COL["eval"])

arrow(2.55, y3, 3.4, y4 + 1.4)
arrow(7.25, y3, 9.9, y4 + 1.4)
arrow(11.95, y3, 9.9, y4 + 1.4)
arrow(16.65, y3, 16.1, y4 + 1.4)
arrow(6.5, y4 + 0.7, 6.8, y4 + 0.7)
arrow(13.0, y4 + 0.7, 13.3, y4 + 0.7)

# Row 5 — Evaluation / leakage / importance
y5 = 1.4
box(0.3, y5, 6.2, 1.25, "§20  PERMUTATION IMPORTANCE",
    "Unbiased across model classes\nscore = F1 · n_repeats = 8", COL["eval"])
box(6.8, y5, 6.2, 1.25, "§21  LEAKAGE DISCUSSION",
    "Drop last_active_days_ago, accepted_answers\nF1 drops ~0.04 → honest production estimate", COL["eval"])
box(13.3, y5, 5.6, 1.25, "PRODUCTION PACKAGE",
    "config.yaml · model.joblib bundle\ntrain.py / predict.py · Docker · smoke test", COL["prod"])

arrow(3.4, y4, 3.4, y5 + 1.25)
arrow(9.9, y4, 9.9, y5 + 1.25)
arrow(16.1, y4, 16.1, y5 + 1.25)

# Footer
ax.text(10, 0.5, "Winner: RandomForest (class_weight='balanced')  @ thr=0.260   ·   "
                 "F1=0.339 · P=0.253 · R=0.512 · PR-AUC=0.248 · ROC-AUC=0.671",
        ha="center", color=COL["fe"], fontsize=10, fontfamily="monospace",
        fontweight="bold")

plt.tight_layout()
plt.savefig(OUT, dpi=170, bbox_inches="tight", facecolor=BG)
print(f"wrote {OUT}")
