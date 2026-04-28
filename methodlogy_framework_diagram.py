#!/usr/bin/env python3
"""
Elegant Colorful Framework Figure Generator
Adversarial ML Attacks on DeepMIMO-Based 6G Beamforming

Output:
- framework_ieee.png
- Colorful, elegant, publication-ready diagram
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
import matplotlib as mpl


# Professional color palette (colorblind-friendly, elegant)
COLORS = {
    'dataset': '#2E86AB',        # Professional blue
    'preprocessing': '#06A77D',  # Teal green
    'model': '#A23B72',          # Deep purple
    'attack': '#D90429',         # Red
    'evaluation': '#F18F01',     # Orange
    'deployment': '#6C757D',     # Gray
    'arrow': '#4A4A4A',          # Dark gray
    'text': '#1A1A1A',           # Almost black
    'background': '#FAFAFA'      # Light gray background
}

# Gradient colors for each stage
GRADIENT_COLORS = {
    'dataset': ['#2E86AB', '#1E5F7A'],
    'preprocessing': ['#06A77D', '#048A6A'],
    'model': ['#A23B72', '#7A2D55'],
    'attack': ['#D90429', '#A0031F'],
    'evaluation': ['#F18F01', '#C17501'],
    'deployment': ['#6C757D', '#525A63']
}


def add_box(ax, x, y, w, h, text, fontsize=9, color='#2E86AB', alpha=0.85):
    """Add an elegant rounded box with gradient effect"""
    # Create rounded rectangle with gradient effect
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01",
        linewidth=2.0,
        edgecolor=color,
        facecolor=color,
        alpha=alpha,
        zorder=2
    )
    ax.add_patch(box)
    
    # Add subtle shadow effect
    shadow = FancyBboxPatch(
        (x + 0.005, y - 0.005), w, h,
        boxstyle="round,pad=0.01",
        linewidth=0,
        facecolor='black',
        alpha=0.15,
        zorder=1
    )
    ax.add_patch(shadow)

    # Add text with better styling
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color='white',
        weight='bold',
        zorder=3,
        family='sans-serif'
    )


def add_arrow(ax, x1, y1, x2, y2, color='#4A4A4A', width=2.5, alpha=0.8):
    """Add an elegant arrow with gradient effect"""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="->",
        linewidth=width,
        color=color,
        alpha=alpha,
        zorder=2,
        mutation_scale=20,
        shrinkA=5,
        shrinkB=5
    )
    ax.add_patch(arrow)
    
    # Add subtle glow effect
    glow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="->",
        linewidth=width + 3,
        color=color,
        alpha=0.1,
        zorder=1,
        mutation_scale=20,
        shrinkA=5,
        shrinkB=5
    )
    ax.add_patch(glow)


def main():
    # Set up elegant styling
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.size"] = 9
    mpl.rcParams["font.weight"] = "bold"

    # Create figure with elegant background
    fig = plt.figure(figsize=(4.0, 8.0), facecolor=COLORS['background'])
    ax = plt.axes([0, 0, 1, 1], facecolor=COLORS['background'])
    ax.set_axis_off()

    # Add elegant title
    ax.text(0.5, 0.96, "6G Security Analysis Framework", 
            ha="center", va="top", fontsize=14, weight='bold',
            color=COLORS['text'], family='sans-serif')
    ax.text(0.5, 0.93, "Adversarial ML Attacks on DeepMIMO-Based Beamforming",
            ha="center", va="top", fontsize=10, style='italic',
            color='#666666', family='sans-serif')

    # Vertical layout (top to bottom)
    box_w = 0.88
    box_x = 0.06
    box_h = 0.09
    gap = 0.04

    y_start = 0.85
    y_positions = [
        y_start,  # DeepMIMO
        y_start - (box_h + gap),
        y_start - 2 * (box_h + gap),
        y_start - 3 * (box_h + gap),
        y_start - 4 * (box_h + gap),
        y_start - 5 * (box_h + gap),
        y_start - 6 * (box_h + gap),
        y_start - 7 * (box_h + gap),
    ]

    texts = [
        "DeepMIMO Ray-Tracing Dataset\nH ∈ C^{U×B×A×S}",
        "Preprocessing and Feature Extraction\nMagnitude–Phase, Normalization\nFixed Dimension d = 256",
        "Beamforming Target Construction\nCodebook-Based Beams\nK = 512 per BS",
        "Beamforming Predictor (DNN)\n4 FC Layers, ReLU, Dropout\nLoss: MSE",
        "Adversarial Threat Model (White-Box)\n||δ||∞ ≤ ε",
        "Adversarial Attacks\nFGSM  |  PGD  |  CW",
        "Robustness Evaluation\nMSE under Clean and Attack\nSNR-Conditioned Analysis",
        "Adversarial Training and SDR Analysis\nLatency, Memory, Throughput\nDeployment Feasibility",
    ]

    # Color scheme for each stage
    stage_colors = [
        COLORS['dataset'],        # DeepMIMO
        COLORS['preprocessing'],  # Preprocessing
        COLORS['preprocessing'],  # Beamforming Construction
        COLORS['model'],          # DNN Model
        COLORS['attack'],         # Threat Model
        COLORS['attack'],         # Attacks
        COLORS['evaluation'],     # Evaluation
        COLORS['deployment'],    # Deployment
    ]

    # Draw elegant boxes with colors
    for y, txt, color in zip(y_positions, texts, stage_colors):
        add_box(ax, box_x, y, box_w, box_h, txt, fontsize=9, color=color, alpha=0.9)

    # Draw elegant arrows with gradient colors
    arrow_colors = [
        COLORS['preprocessing'],
        COLORS['preprocessing'],
        COLORS['model'],
        COLORS['attack'],
        COLORS['attack'],
        COLORS['evaluation'],
        COLORS['deployment'],
    ]
    
    for i in range(len(y_positions) - 1):
        add_arrow(
            ax,
            0.5,
            y_positions[i] - 0.008,
            0.5,
            y_positions[i + 1] + box_h + 0.008,
            color=arrow_colors[i],
            width=3.0,
            alpha=0.85
        )

    # Add elegant legend/color coding at the bottom
    legend_y = 0.02
    legend_items = [
        ('Data', COLORS['dataset']),
        ('Processing', COLORS['preprocessing']),
        ('Model', COLORS['model']),
        ('Attack', COLORS['attack']),
        ('Evaluation', COLORS['evaluation']),
        ('Deployment', COLORS['deployment'])
    ]
    
    legend_x_start = 0.1
    legend_spacing = 0.15
    for i, (label, color) in enumerate(legend_items):
        x_pos = legend_x_start + i * legend_spacing
        # Draw small colored box
        legend_box = Rectangle(
            (x_pos, legend_y), 0.02, 0.02,
            facecolor=color,
            edgecolor='white',
            linewidth=1.5,
            alpha=0.9,
            zorder=3
        )
        ax.add_patch(legend_box)
        # Add label
        ax.text(x_pos + 0.03, legend_y + 0.01, label,
                fontsize=7, color=COLORS['text'], weight='normal',
                va='center', family='sans-serif')

    # Save with high quality
    plt.savefig(
        "framework_ieee.png",
        dpi=600,
        bbox_inches="tight",
        facecolor=COLORS['background'],
        edgecolor='none'
    )
    plt.close(fig)

    print("✓ Saved: framework_ieee.png (Colorful & Elegant)")


if __name__ == "__main__":
    main()
