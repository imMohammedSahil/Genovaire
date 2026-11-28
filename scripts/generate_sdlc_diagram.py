import os
import sys

# Configure MPLCONFIGDIR before importing matplotlib
os.environ['MPLCONFIGDIR'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '__pycache__')

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle

def create_sdlc_diagram(output_prefix="Genovaire_SDLC_Model_Diagram"):
    fig, ax = plt.subplots(figsize=(16, 20), dpi=300)
    fig.patch.set_facecolor('#0B132B') # Deep Midnight Navy
    ax.set_facecolor('#0B132B')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 20)
    ax.axis('off')

    # Color Palette
    C_CARD_BG = '#162447'       # Dark Slate Blue
    C_CARD_LIGHT = '#1C2C54'    # Slightly lighter navy
    C_BORDER = '#2E4C80'        # Slate Blue Border
    C_CYAN = '#00E5FF'          # Vibrant Electric Cyan
    C_SKY = '#38BDF8'           # Sky Blue
    C_GREEN = '#10B981'         # Emerald Green
    C_AMBER = '#F59E0B'         # Amber Gold
    C_PURPLE = '#A78BFA'        # Soft Violet
    C_ROSE = '#F43F5E'          # Coral Rose
    C_TEXT_WHITE = '#F8FAFC'    # Pure White
    C_TEXT_MUTED = '#94A3B8'    # Cool Slate Gray
    C_TEXT_BODY = '#E2E8F0'     # Light Slate

    def draw_card(x, y, w, h, title, items, badge_text="", accent_color=C_CYAN, is_sub=False):
        # Card Background
        bg_col = C_CARD_LIGHT if is_sub else C_CARD_BG
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.25",
            facecolor=bg_col,
            edgecolor=accent_color if not is_sub else C_BORDER,
            linewidth=1.8 if not is_sub else 1.2,
            zorder=2
        )
        ax.add_patch(card)

        # Accent top bar
        bar_h = 0.08
        bar = FancyBboxPatch(
            (x + 0.1, y + h - bar_h - 0.05), w - 0.2, bar_h,
            boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=accent_color,
            edgecolor='none',
            zorder=3
        )
        ax.add_patch(bar)

        # Badge if present
        cur_y = y + h - 0.35
        if badge_text:
            badge_w = len(badge_text) * 0.11 + 0.3
            badge = FancyBboxPatch(
                (x + 0.3, cur_y - 0.08), badge_w, 0.28,
                boxstyle="round,pad=0.03,rounding_size=0.1",
                facecolor='#0F2A4A',
                edgecolor=accent_color,
                linewidth=1,
                zorder=4
            )
            ax.add_patch(badge)
            ax.text(x + 0.3 + badge_w / 2.0, cur_y + 0.05, badge_text.upper(),
                    color=accent_color, fontsize=8, weight='bold', ha='center', va='center', zorder=5)
            cur_y -= 0.38

        # Title
        ax.text(x + 0.3, cur_y, title, color=C_TEXT_WHITE, fontsize=11.5 if not is_sub else 10.5,
                weight='bold', va='top', zorder=5)
        cur_y -= 0.42

        # Item bullets
        for b_lbl, b_desc in items:
            t_span = ax.text(x + 0.4, cur_y, f"• {b_lbl} ", color=accent_color, fontsize=9,
                             weight='bold', va='top', zorder=5)
            # Offset description
            ax.text(x + 0.4, cur_y - 0.22, b_desc, color=C_TEXT_BODY, fontsize=8.2,
                    va='top', zorder=5, wrap=True)
            cur_y -= 0.52

    def draw_arrow(x1, y1, x2, y2, color=C_SKY, label=""):
        ax.annotate(
            '', xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=2.2,
                mutation_scale=16,
                shrinkA=2, shrinkB=2
            ),
            zorder=6
        )
        if label:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            ax.text(mx, my, label, color=C_TEXT_WHITE, fontsize=8, weight='bold',
                    ha='center', va='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='#0B132B', edgecolor=color, lw=1),
                    zorder=7)

    def draw_double_arrow(x1, y1, x2, y2, color=C_AMBER, label=""):
        ax.annotate(
            '', xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="<|-|>",
                color=color,
                lw=2.5,
                mutation_scale=16,
                shrinkA=3, shrinkB=3
            ),
            zorder=6
        )
        if label:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            ax.text(mx, my, label, color='#FDE68A', fontsize=8.5, weight='bold',
                    ha='center', va='center', bbox=dict(boxstyle='round,pad=0.25', facecolor='#1E293B', edgecolor=color, lw=1.2),
                    zorder=7)

    # =========================================================================
    # HEADER SECTION
    # =========================================================================
    ax.text(8.0, 19.4, "GENOVAIRE: SOFTWARE DEVELOPMENT LIFE CYCLE (SDLC) ARCHITECTURE",
            color=C_CYAN, fontsize=16, weight='bold', ha='center', va='center')
    ax.text(8.0, 18.95, "Hybrid Iterative & Incremental Agile Model with CRISP-DM Machine Learning & V-Model Verification Gates",
            color=C_TEXT_MUTED, fontsize=10, ha='center', va='center')
    ax.plot([1.0, 15.0], [18.65, 18.65], color=C_BORDER, lw=1.2)

    # =========================================================================
    # PHASE 1: REQUIREMENTS & DOMAIN INCEPTION
    # =========================================================================
    p1_items = [
        ("Clinical Oncology & CUP Framing:", "Define bedside workflows for Cancers of Unknown Primary across 20+ solid tumor lineages."),
        ("HGNC Nomenclature & Data Governance:", "Standardize variant nomenclature against HUGO Gene Committee and TCGA/GENIE standards."),
        ("Regulatory & PHI Scoping:", "Mandate HIPAA/GDPR clinical constraints: local biometric authorization and zero plain-text storage.")
    ]
    draw_card(1.2, 16.1, 13.6, 2.3, "PHASE 1: CLINICAL DOMAIN & REQUIREMENTS ENGINEERING",
              p1_items, badge_text="Inception Phase", accent_color=C_CYAN)

    draw_arrow(8.0, 16.1, 8.0, 15.4, color=C_CYAN)

    # =========================================================================
    # PHASE 2: SYSTEM ARCHITECTURE & SCHEMA DESIGN
    # =========================================================================
    p2_items = [
        ("Android Jetpack MVVM Architecture:", "Single-Activity pattern, Navigation Graph with SafeArgs, ViewBinding, StateFlow coroutines."),
        ("FastAPI Microservice REST Contract:", "Define OpenAPI 3.0 / Swagger schema endpoints (/predict, /explain, /evolution) with Pydantic."),
        ("Encrypted Local Room DB Schema:", "Design PatientCaseEntity & MutationRecordEntity protected by 256-bit AES SQLCipher.")
    ]
    draw_card(1.2, 12.8, 13.6, 2.3, "PHASE 2: SYSTEM ARCHITECTURE & INTERFACE DESIGN",
              p2_items, badge_text="Architecture Phase", accent_color=C_SKY)

    # Split arrows to dual sub-cycles
    draw_arrow(4.8, 12.8, 4.8, 12.1, color=C_PURPLE)
    draw_arrow(11.2, 12.8, 11.2, 12.1, color=C_GREEN)

    # =========================================================================
    # PHASE 3: DUAL-TRACK IMPLEMENTATION SUB-CYCLES (PARALLEL)
    # =========================================================================
    # Sub-cycle A: AI/ML CRISP-DM
    ml_items = [
        ("Multi-Cohort Ingestion:", "Harmonize somatic MAF/VCF records from AACR GENIE & TCGA."),
        ("Panel Missingness Normalization:", "Mask unsequenced genes to avoid artificial zero-imputation bias."),
        ("Model Training & Calibration:", "Train XGBoost/LightGBM ensembles; apply Platt scaling."),
        ("Explainability & Grounding:", "Compute Tree-SHAP local feature values linked to Reactome cascades."),
        ("Clonal Evolution Engine:", "Calculate Jaccard distance matrix & minimum spanning trees.")
    ]
    draw_card(1.2, 7.3, 6.4, 4.5, "PHASE 3A: AI/ML PIPELINE (CRISP-DM)",
              ml_items, badge_text="AI/ML Sub-Cycle", accent_color=C_PURPLE, is_sub=True)

    # Sub-cycle B: Mobile Client Agile Sprints
    mobile_items = [
        ("Sprint 1-2 (Auth & Ingestion):", "BiometricPrompt Keystore & HGNC gene autocomplete input form."),
        ("Sprint 3-4 (Network & Inference):", "Retrofit 2 TLS 1.3, Top-3 probability bars in MPAndroidChart."),
        ("Sprint 5 (Tree-SHAP & Pathways):", "Render dynamic driver gene waterfall charts & pathway cards."),
        ("Sprint 6 (Offline Room SQLite):", "Encrypted SQLCipher caching for zero-network hospital rounds."),
        ("Sprint 7 (Phylogenetics & PDF):", "Interactive clonal tree explorer & native PdfDocument export.")
    ]
    draw_card(8.4, 7.3, 6.4, 4.5, "PHASE 3B: MOBILE CLIENT (AGILE SPRINTS)",
              mobile_items, badge_text="Android Engineering", accent_color=C_GREEN, is_sub=True)

    # Double Arrow between ML and Mobile Tracks
    draw_double_arrow(7.7, 9.55, 8.3, 9.55, color=C_AMBER, label="API Contract Binding\n& Schema Sync")

    # Merge arrows to Phase 4
    draw_arrow(4.8, 7.3, 7.2, 6.6, color=C_PURPLE)
    draw_arrow(11.2, 7.3, 8.8, 6.6, color=C_GREEN)

    # =========================================================================
    # PHASE 4: MULTI-TIER VERIFICATION & QUALITY ASSURANCE (V-MODEL)
    # =========================================================================
    p4_items = [
        ("Automated Unit Testing (JUnit 5 & Mockito):", "Verify binary feature encoding, Platt probability range (0 <= P <= 1), and HGNC parsers."),
        ("UI Instrumentation (Espresso):", "Automate case intake, biometric fallback authentication, and navigation transitions."),
        ("Fuzz & Robustness Injection:", "Inject malformed TSVs, unsequenced gene lists, and HTTP timeout simulations."),
        ("Performance & Latency Profiling:", "Enforce sub-250ms end-to-end inference latency and 60fps scrolling in Android Profiler.")
    ]
    draw_card(1.2, 3.8, 13.6, 2.5, "PHASE 4: MULTI-TIER VERIFICATION & QUALITY ASSURANCE",
              p4_items, badge_text="V-Model Stage-Gate", accent_color=C_ROSE)

    draw_arrow(8.0, 3.8, 8.0, 3.1, color=C_ROSE)

    # =========================================================================
    # PHASE 5: PACKAGING, DEPLOYMENT & MAINTENANCE
    # =========================================================================
    p5_items = [
        ("Hardened Release Packaging:", "Apply ProGuard/R8 bytecode obfuscation and sign release APK/AAB bundle."),
        ("FastAPI Containerization:", "Package Python inference engine into high-concurrency Docker microservices."),
        ("Continuous Surveillance & Recalibration:", "Monitor genomic panel drift and update target panel gene masks over time.")
    ]
    draw_card(1.2, 0.6, 13.6, 2.2, "PHASE 5 & 6: DEPLOYMENT, CI/CD & CONTINUOUS RECALIBRATION",
              p5_items, badge_text="Release & Operations", accent_color=C_AMBER)

    plt.tight_layout()

    # Save PNG and SVG
    png_path = f"{output_prefix}.png"
    svg_path = f"{output_prefix}.svg"
    fig.savefig(png_path, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight', dpi=300)
    fig.savefig(svg_path, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
    plt.close(fig)
    print(f"Generated PNG: {png_path}")
    print(f"Generated SVG: {svg_path}")

if __name__ == "__main__":
    create_sdlc_diagram()

