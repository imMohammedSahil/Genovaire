# Genovaire — MAD Final Project Review Submission Sheet

**Form Link:** https://forms.gle/g8fMszLHNPwzPvQU7  
*(Submit **ONE** response per team.)*

---

## 1. Team & Guide Details *(Verify #3 before submitting)*
- **Institution:** Dayananda Sagar Academy of Technology & Management (DSATM), Bangalore — Dept. of CSE (Section 5C, AY 2026–27)
- **Team Members (from PPT Slide 1):**
  1. Madhava K S Puranik — `1DT24CS137`
  2. Mithun Kumar B V — `1DT24CS149`
  3. Mohammed Abu Sufiyaan — `1DT24CS153` *(verify if Mohammed Yasin Muzammil `1DT24CS157` instead)*
  4. Mohammed Sahil — `1DT24CS155`
- **Project Title:** *Genovaire: Mask-Aware Pathway Attention and Conformal Prediction for Cancer Origin and Clonal Evolution*

---

## 2. Links Ready to Paste
1. **Final GitHub Repository Link:**  
   `https://github.com/imMohammedSahil/Genovaire`
2. **Working Demo / Mobile App:**
   - **Android APK:** `outputs/app-debug.apk` (Capacitor 9 Android build, connects to FastAPI backend over LAN/hotspot)
   - **Local Web / Phone URL:** `http://<PC-LAN-IP>:5173` (via `launch.bat`)
   - *(Note: If the form requires a public URL, paste your GitHub repo link or start a quick HTTPS tunnel / Vercel frontend link before submitting.)*
3. **Final Project Report (PDF):**  
   - `docs/Genovaire_Project_Report.pdf` (8-page technical report)  
   - `docs/reports/Genovaire_Faculty_Report.pdf`
4. **Final Research Paper (export `.docx` to `.pdf` before uploading if PDF required):**  
   - `docs/reports/Genovaire_IEEE_Research_Paper.docx`
5. **Architecture & Workflow Documentation:**  
   - `README.md` (architecture diagrams, equations, benchmarks, API reference)  
   - `docs/Genovaire_Project_Report.pdf` (Pages 2–5)

---

## 3. Concise Project Summary (Copy-Paste Ready)
> Cancer of Unknown Primary (CUP) accounts for 3–5% of malignancies where the primary tumor origin cannot be identified from histology alone, while existing genomic classifiers degrade on incomplete clinical gene panels because they treat unsequenced genes as wild-type zeros. **Genovaire** introduces **MAP-Net** (Mask-Aware Pathway Attention Network), which pairs somatic mutation vectors with an explicit binary observation mask (`m_obs`) in bipartite Gene-to-Pathway cross-attention, calibrates logits via temperature scaling and **Split Conformal Prediction (APS)** to guarantee ~90% coverage with an abstention gate, provides stable pathway-level explainability (XAI), and reconstructs multi-biopsy **clonal evolution trees** using NetworkX. The platform is delivered as a FastAPI + React/TypeScript web app and a **Capacitor 9 Android APK** featuring an interactive 3D Z-Anatomy Organ Mapper.

---

## 4. Technologies, Languages, Frameworks, Databases & APIs Used
- **Languages:** Python 3.11+, TypeScript 5.6.3, SQL / HTML5 / CSS3
- **Deep Learning & ML:** PyTorch (≥2.4.0), LightGBM (≥4.5.0), XGBoost (≥2.1.0), CatBoost (≥1.2.7), scikit-learn (≥1.5.0), SHAP (≥0.46.0), NetworkX (≥3.3)
- **Backend & APIs:** FastAPI (≥0.115.0), Uvicorn (≥0.30.0), Pydantic (≥2.8.0), REST API (`/api/v1/health`, `/predict`, `/explain`, `/evolve`, `/benchmark/summary`, `/cohorts/demo`)
- **Frontend & Mobile:** React 18.3.1, Vite 6.0.3, Tailwind CSS 4.0.0, **Capacitor 9** (`@capacitor/core`, `@capacitor/android` — Android APK)
- **Visualization:** Three.js (WebGL 3D Organ Mapper & 3D Pathway Graph), Cytoscape.js (Gene–Pathway–Origin network), D3.js (Clonal Evolution Tree), Recharts, Framer Motion
- **Database & Storage:** SQLite (`database/oncoorigin_records.db`), TSV/CSV cohort stores (`database/oncoorigin_dataset.tsv`), PyTorch/Joblib model artifacts (`data/processed/artifacts*`)
- **Testing & CI/CD:** `pytest` (9 automated tests passing), GitHub Actions (automated Android APK build workflow `.github/workflows/build-apk.yml`), Git, VS Code

---

## 5. Datasets Used (Names, Sizes & Source Links)
1. **TCGA Pan-Cancer Somatic Mutations**
   - **Size / Scope:** 10,254 samples, 96 canonical genes, 25 cancer types
   - **Source:** The Cancer Genome Atlas (GDC Data Portal) — `https://portal.gdc.cancer.gov/`
2. **MSK-IMPACT Clinical Sequencing Cohort (2017)**
   - **Size / Scope:** 10,376 samples, 411 genes, 28 cancer types
   - **Source:** Memorial Sloan Kettering / cBioPortal — `https://www.cbioportal.org/study/summary?id=msk_impact_2017`
3. **Biological Pathway Ontologies**
   - **Scope:** 8 canonical oncogenic pathways (Reactome / KEGG / MSigDB) — `https://www.gsea-msigdb.org/`

---

## 6. Verified Key Results (For Form & Viva)
- **TCGA (96 genes, 25 types):** MAP-Net **58.98% Top-3**, **37.95% Top-1**, **0.8306 Macro AUROC** (vs. LightGBM 31.67% Top-1; McNemar $p = 3.50 \times 10^{-11}$)
- **MSK-IMPACT (411 genes, 28 types):** MAP-Net **67.16% Top-3**, **48.15% Top-1**, **0.8759 Macro AUROC**
- **Zero-Shot Transfer (`MSK-IMPACT → TCGA`, 9,591 samples):** MAP-Net **30.69% Top-1** vs. LightGBM **26.66%**
- **Conformal Calibration ($\alpha = 0.10$):** **89.90%** empirical coverage on TCGA (`ECE = 0.0234`, `3.55%` abstention) and **92.18%** on MSK-IMPACT
- **XAI & Clonal Evolution:** **0.8220** Pathway Jaccard@3 stability, **0.8755** Gene Jaccard@5 stability, **0.7333** Clonal Edge F1

---

## 7. References
- Full 16 IEEE references are documented in `docs/survey/IEEE_16_References_Proof.md` and Slides 24–25 of `Genovaire_Final_PPT.pptx`.

---

## 8. 6-Minute Review Pacing (4 min Presentation + 2 min Q&A)
- **0:00–0:45** — Problem (CUP + sparse-panel missingness bias) & Objectives
- **0:45–1:45** — Architecture & MAP-Net + Split Conformal + Mobile APK stack
- **1:45–3:00** — **Live Demo** on phone APK / laptop Phone View (`DEMO_LUAD_50GENE` → Shortlist, Red/Green Signal Flow, Clonal Tree, 3D Organ Mapper)
- **3:00–4:00** — Verified Results (TCGA, MSK-IMPACT, Zero-Shot Transfer, 90% Conformal Coverage) & Conclusion
- **4:00–6:00** — Q&A
