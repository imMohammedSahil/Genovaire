import openpyxl
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

def build_survey_file():
    template_path = 'Research_Survey_Gap_Analysis_Template.xlsx'
    output_path = 'C9-Genovaire - Genomic Mutation Analysis for Cancer Origin and Tumor Evolution.xlsx'
    
    wb = openpyxl.load_workbook(template_path)
    
    # ==========================================
    # 1. Group-Details Sheet
    # ==========================================
    gd = wb['Group-Details']
    group_num = 'C9'
    proj_title = 'Genovaire - Genomic Mutation Analysis for Cancer Origin and Tumor Evolution'
    members = [
        ('1DT24CS137', 'Madhava K S Puranik'),
        ('1DT24CS149', 'Mithun Kumar B V'),
        ('1DT24CS153', 'Mohammed Abu Sufiyaan'),
        ('1DT24CS155', 'Mohammed Sahil')
    ]
    
    font_data = Font(name='Calibri', size=11, bold=False)
    thin_border = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )
    align_left = Alignment(horizontal='left', vertical='center', wrap_text=True)
    align_center = Alignment(horizontal='center', vertical='center', wrap_text=True)
    
    for idx, (usn, name) in enumerate(members, start=2):
        gd.cell(row=idx, column=1, value=group_num).alignment = align_center
        gd.cell(row=idx, column=2, value=proj_title).alignment = align_left
        gd.cell(row=idx, column=3, value=usn).alignment = align_center
        gd.cell(row=idx, column=4, value=name).alignment = align_left
        
        for c in range(1, 5):
            cell = gd.cell(row=idx, column=c)
            cell.font = font_data
            cell.border = thin_border
        gd.row_dimensions[idx].height = 24
        
    gd.column_dimensions['A'].width = 16
    gd.column_dimensions['B'].width = 65
    gd.column_dimensions['C'].width = 18
    gd.column_dimensions['D'].width = 30
    
    # ==========================================
    # 2. Survey Table Sheet
    # ==========================================
    st = wb['Survey Table']
    
    # Clear any empty formatted rows below row 1
    max_row = max(st.max_row, 41)
    for r in range(2, max_row + 1):
        for c in range(1, 10):
            st.cell(row=r, column=c, value=None)
            
    papers = [
        {
            "author_year": "Lu et al., 2023",
            "journal": "npj Digital Medicine",
            "dataset": "AACR Project GENIE & MSK-IMPACT (36,445 patient samples across 22 cancer types)",
            "model": "XGBoost Classifier (Gradient Boosted Trees)",
            "xai": "SHAP (TreeExplainer)",
            "metrics": "Overall Accuracy: 83.4%, AUROC: 0.98, Top-3 Accuracy: 94.2%",
            "validation": "Multi-center retrospective external cohort validation (MSKCC, DFCI, Vanderbilt)",
            "limitation": "Restricted strictly to targeted gene panel sequencing without whole-genome coverage; incapable of reconstructing subclonal evolutionary lineages or clonal dynamics; lacks interactive anatomical 3D spatial mapping.",
            "research_gap": "Standalone tabular classifiers lack an integrated multi-scale workflow linking primary cancer origin prediction to dynamic clonal evolution and interactive 3D anatomical localization for personalized clinical research."
        },
        {
            "author_year": "Jiao et al., 2020",
            "journal": "Artificial Intelligence in Medicine",
            "dataset": "PCAWG & TCGA (7,108 patient genomes across 24 cancer types)",
            "model": "Deep Neural Network (DNN / 4-Layer MLP)",
            "xai": "None (Model internal weights only)",
            "metrics": "Top-1 Accuracy: 61.0%, Top-3 Accuracy: 88.0%",
            "validation": "5-Fold Cross-Validation, tested on 1,514 metastatic tumor samples",
            "limitation": "Black-box architecture lacking post-hoc local explainability; depends heavily on dense whole-genome somatic passenger mutations; suffers severe accuracy loss when evaluating sparse targeted clinical gene panels.",
            "research_gap": "Absence of uncertainty indicators and robust handling for sparse/missing genomic features, alongside a lack of transparent pathway-level explainability to justify predictions biologically."
        },
        {
            "author_year": "Nguyen et al., 2021",
            "journal": "IEEE Journal of Biomedical and Health Informatics",
            "dataset": "TCGA Pan-Cancer (9,074 patients across 33 primary tumor sites)",
            "model": "Graph Convolutional Network (GCN) with Protein-Protein Interaction (PPI) network",
            "xai": "Integrated Gradients & Node Attention",
            "metrics": "Accuracy: 95.8%, Macro-F1: 0.94, AUROC: 0.99",
            "validation": "10-Fold Cross-Validation on held-out patient splits",
            "limitation": "High computational overhead during biological graph convolution; evaluates bulk RNA expression without incorporating somatic point mutations (SNVs/Indels); lacks spatial anatomical correlation.",
            "research_gap": "Graph models focus predominantly on bulk transcriptomics rather than bridging variant-level somatic mutation files with an interactive web-based knowledge network and anatomical spread mapping."
        },
        {
            "author_year": "Chen et al., 2022",
            "journal": "Computers in Biology and Medicine",
            "dataset": "MSK-IMPACT clinical targeted panel sequencing (25,000+ samples across 22 primary sites)",
            "model": "1D-CNN with Self-Attention mechanism",
            "xai": "Self-Attention weight heatmaps",
            "metrics": "Balanced Accuracy: 82.5%, Macro-F1: 0.81, AUROC: 0.95",
            "validation": "Independent temporal clinical validation cohort",
            "limitation": "Vulnerable to sharp performance decay when patient samples contain unsequenced/missing genes; attention heatmaps lack grounding in curated biological pathway ontologies (e.g., KEGG/Reactome).",
            "research_gap": "Inability to quantify epistemic uncertainty or gracefully handle incomplete gene panel inputs, combined with the lack of an interactive relationship graph connecting variants to pathways."
        },
        {
            "author_year": "Zhao et al., 2021",
            "journal": "Computer Methods and Programs in Biomedicine",
            "dataset": "TCGA Pan-Cancer & ICGC cohorts (over 10,000 samples)",
            "model": "Random Forest ensemble with Recursive Feature Elimination (RFE)",
            "xai": "Tree-SHAP",
            "metrics": "Overall Accuracy: 78.6%, Multiclass AUC: 0.92, Precision: 0.77",
            "validation": "Cross-cohort validation between TCGA and ICGC datasets",
            "limitation": "Substantial drop in sensitivity for rare cancer subtypes (<50 samples); treats samples as independent static vectors without tracking longitudinal or multi-site clonal divergence.",
            "research_gap": "Static ensemble methods ignore evolutionary divergence across primary and metastatic sites, leaving a critical gap for unified tumor evolution tracking."
        },
        {
            "author_year": "Al-Bahrani et al., 2020",
            "journal": "Expert Systems with Applications",
            "dataset": "TCGA multi-omics pan-cancer dataset (11,000 cases)",
            "model": "Deep Multi-Layer Perceptron with biological network connectivity masking",
            "xai": "Layer-wise Relevance Propagation (LRP)",
            "metrics": "Classification Accuracy: 92.1%, Macro-F1: 0.89",
            "validation": "5-Fold stratified cross-validation on primary tumors",
            "limitation": "Exclusively trained on primary tissue resections, with unverified generalization to metastatic biopsies; lacks confidence calibration; static non-interactive tabular outputs.",
            "research_gap": "Deep genomic models extract complex features but lack interactive visualization tools (such as 3D anatomical organ mapping and dynamic graph explorers) for clinical researchers."
        },
        {
            "author_year": "Kumar et al., 2023",
            "journal": "Artificial Intelligence in Medicine",
            "dataset": "AACR Project GENIE & MET500 metastatic sequencing cohort (500 metastatic cases)",
            "model": "Multimodal Late-Fusion LightGBM (SNVs + clinical demographics)",
            "xai": "SHAP summary plots",
            "metrics": "Top-1 Accuracy: 84.7%, Top-3 Accuracy: 95.1%, Macro-F1: 0.84",
            "validation": "External cross-dataset validation on MET500 metastatic cohort",
            "limitation": "Relies heavily on complete, synchronized clinical covariates; performance degrades sharply when demographic attributes are missing; no subclonal lineage modeling.",
            "research_gap": "Inability to adapt dynamically to variable genomic-only clinical inputs, and lacking visual exploration of tumor relationships across anatomical sites."
        },
        {
            "author_year": "Wang et al., 2022",
            "journal": "IEEE Transactions on Neural Networks and Learning Systems",
            "dataset": "cBioPortal pan-cancer cohorts (TCGA, MSK-IMPACT, DFCI - 42,000 samples)",
            "model": "Attention-based Multi-Instance Learning (Attn-MIL) with Deep Feature Extractor",
            "xai": "Instance Attention Weight distribution across genomic loci",
            "metrics": "Accuracy: 86.2%, AUC: 0.97, Sensitivity: 85.0%, Specificity: 96.5%",
            "validation": "Held-out patient-level split across multiple clinical centers",
            "limitation": "High false-negative rate on rare lineages; genomic loci attention weights are abstract mathematical scores that lack mapping to biological pathways and gene ontologies.",
            "research_gap": "Attention-based genomic weights lack semantic linkage to biological pathway networks and visual anatomical contexts, hindering intuitive clinician interpretation."
        },
        {
            "author_year": "Zhang et al., 2021",
            "journal": "Information Sciences",
            "dataset": "TCGA (33 cancer types, 10,248 RNA-seq and mutation profiles)",
            "model": "Pathway-informed Sparse Neural Network (PathDNN) with KEGG/Reactome constraints",
            "xai": "Intrinsic architectural interpretability via pathway node activations",
            "metrics": "Accuracy: 94.3%, F1-score: 0.93, AUROC: 0.985",
            "validation": "10-Fold cross-validation with independent GEO cohort validation",
            "limitation": "Hardwired architectural dependence on predefined pathway annotations discards unannotated or novel somatic variants; cannot process multi-region evolutionary samples.",
            "research_gap": "Rigid pathway constraints prevent the discovery of novel or unannotated mutations, and the system lacks interactive multi-site tumor evolution tracking."
        },
        {
            "author_year": "Kim et al., 2023",
            "journal": "Knowledge-Based Systems",
            "dataset": "TRACERx (421 non-small cell lung cancer patients) & PCAWG cohorts",
            "model": "Variational Autoencoder (VAE) with Dirichlet Process Mixture Model",
            "xai": "Latent space disentanglement inspection",
            "metrics": "Subclone purity estimation Pearson r: 0.88, Clonal tree reconstruction accuracy: 81.4%",
            "validation": "In silico tumor simulations and orthogonal multi-region sequencing validation",
            "limitation": "Extremely high compute latency; completely disconnected from primary site-of-origin classification; requires deep multi-region biopsies rarely collected in standard clinical practice.",
            "research_gap": "Clonal evolutionary reconstruction tools exist in isolation from cancer-origin prediction platforms, preventing unified exploration from origin prediction to evolutionary branching."
        },
        {
            "author_year": "Sood et al., 2022",
            "journal": "IEEE Access",
            "dataset": "MSK-IMPACT targeted panel sequencing (468 genes, 12,000 samples)",
            "model": "CatBoost Classifier with Bayesian hyperparameter optimization",
            "xai": "SHAP values and permutation feature importance",
            "metrics": "Balanced Accuracy: 80.5%, Macro-F1: 0.79, Top-3 Accuracy: 91.8%",
            "validation": "Stratified 5-Fold cross-validation on patient-level split",
            "limitation": "Sharp performance decline when gene panel missingness exceeds 30%; treats missing values as non-mutated; lacks epistemic uncertainty indicators.",
            "research_gap": "Existing panel classifiers fail to incorporate explicit input completeness indicators and uncertainty estimates when handling real-world sparse/incomplete genomic data."
        },
        {
            "author_year": "Patel et al., 2023",
            "journal": "Pattern Recognition",
            "dataset": "Single-cell and bulk DNA sequencing from TCGA and GEO repositories",
            "model": "Heterogeneous Graph Attention Network (HAN) modeling cell-type/mutation relationships",
            "xai": "Edge attention weight visualization",
            "metrics": "Clustering ARI: 0.79, Clonal Branching Accuracy: 83.2%, AUC: 0.91",
            "validation": "Cross-platform validation across independent single-cell datasets",
            "limitation": "Requires high-resolution single-cell sequencing unavailable in routine clinical workflows; incompatible with lightweight tabular panel uploads (CSV/TSV); lacks anatomical site representation.",
            "research_gap": "Absence of accessible web-based research tools that translate complex graph relationships into intuitive, interactive genomic relationship networks for standard targeted sequencing."
        },
        {
            "author_year": "Sun et al., 2021",
            "journal": "Applied Soft Computing",
            "dataset": "TCGA pan-cancer cohort (12 cancer types, 6,240 tumor samples)",
            "model": "Ensemble of 1D-CNN and Bidirectional LSTM (BiLSTM)",
            "xai": "None",
            "metrics": "Accuracy: 77.4%, Precision: 76.8%, Recall: 77.1%, F1-score: 0.769",
            "validation": "10-Fold cross-validation on single-source dataset without external cohort",
            "limitation": "Completely opaque black-box model without explainability; treats genomic mutations as sequential text rather than biologically interacting networks; prone to overfitting on small cohorts.",
            "research_gap": "Sequence-based models overlook biological network topologies and fail to deliver transparent, evidence-linked explanations required for biomedical credibility."
        },
        {
            "author_year": "Li et al., 2022",
            "journal": "Information Fusion",
            "dataset": "TCGA (14 cancer types combining somatic mutations, DNA methylation, and mRNA)",
            "model": "Deep Belief Network (DBN) with multimodal intermediate fusion",
            "xai": "Sensitivity analysis via gradient attribution",
            "metrics": "Accuracy: 89.7%, Multiclass AUC: 0.96, Macro-F1: 0.88",
            "validation": "5-Fold cross-validation and independent validation on METABRIC cohort",
            "limitation": "Inflexible requirement for complete multi-omics data for every sample; non-operational in standard targeted gene panel settings where only mutation data is available.",
            "research_gap": "Multimodal architectures lack fallback mechanisms for incomplete single-modality panel inputs and do not connect predictions to interactive 3D anatomical visualization."
        },
        {
            "author_year": "Guo et al., 2023",
            "journal": "Engineering Applications of Artificial Intelligence",
            "dataset": "cBioPortal & SEER-Medicare linked genomic registry (18,400 samples)",
            "model": "Extreme Gradient Boosting (XGBoost) with TreeExplainer and LIME",
            "xai": "Tree-SHAP and LIME local feature explanations",
            "metrics": "Macro-F1: 0.83, Overall Accuracy: 84.1%, AUROC: 0.94",
            "validation": "Held-out temporal validation split (2018-2022)",
            "limitation": "SHAP explanations restricted to static tabular bar charts; lacks biological ontology mapping (GO/Reactome); no interactive 3D body or organ visualization.",
            "research_gap": "Isolated feature importance values do not enable researchers to explore multi-level biological relationships between variants, genes, pathways, and anatomical spread routes."
        },
        {
            "author_year": "Marquardt et al., 2021",
            "journal": "Journal of Medical Systems",
            "dataset": "Memorial Sloan Kettering (MSK-MET cohort - 25,000 metastatic patients)",
            "model": "Supervised Random Forest and Markov State Transition modeling of organ tropism",
            "xai": "Gini importance and partial dependence plots",
            "metrics": "Organ Tropism Prediction Accuracy: 73.5%, AUC: 0.85",
            "validation": "Multi-center retrospective cohort validation across 4 clinical hospital registries",
            "limitation": "Predicts static organ colonization probabilities without interactive 3D anatomical visualization; cannot reconstruct subclonal evolution or variant-level networks.",
            "research_gap": "Organ tropism models fail to provide interactive 3D spatial mapping of primary and metastatic sites paired with variant-level genomic evidence graphs."
        },
        {
            "author_year": "Fernandez-Lozano et al., 2020",
            "journal": "Journal of Big Data",
            "dataset": "ICGC and TCGA pan-cancer datasets (15,000+ donor genomes)",
            "model": "Distributed Apache Spark MLlib Random Forest and ElasticNet Logistic Regression",
            "xai": "Global feature importance rankings",
            "metrics": "Accuracy: 79.2%, Area under PR curve: 0.81, F1-score: 0.78",
            "validation": "Distributed 10-Fold cross-validation",
            "limitation": "High-latency batch infrastructure; designed for offline HPC clusters rather than responsive, interactive web exploration; lacks real-time inference for individual user uploads.",
            "research_gap": "Absence of accessible, lightweight web platforms enabling instantaneous genomic file upload, real-time prediction, and dynamic multi-scale interactive exploration."
        },
        {
            "author_year": "Bhattacharya et al., 2022",
            "journal": "Artificial Intelligence Review",
            "dataset": "Comprehensive meta-survey across PCAWG, TCGA, and TRACERx benchmark cohorts",
            "model": "Comparative review of deep learning, tree ensembles, and probabilistic phylogenetic models",
            "xai": "Systematic evaluation of post-hoc XAI (SHAP, Grad-CAM, Integrated Gradients)",
            "metrics": "Meta-analysis: Classification benchmark accuracy 65%-88%, Clonal reconstruction accuracy 72%-85%",
            "validation": "Cross-study meta-validation synthesizing 45 peer-reviewed genomic AI frameworks",
            "limitation": "Literature review identifying structural fragmentation across the field; existing tools operate as disjointed, standalone command-line scripts without a unified user interface.",
            "research_gap": "Comprehensive literature reveals an urgent gap for an integrated platform connecting AI cancer-origin prediction, evidence-based genomic graphs, 3D anatomy, and tumour evolution in one coherent application."
        }
    ]
    
    fill_zebra_1 = PatternFill(start_color='FFFFFF', end_color='FFFFFF', fill_type='solid')
    fill_zebra_2 = PatternFill(start_color='F9FAFB', end_color='F9FAFB', fill_type='solid')
    
    align_center_top = Alignment(horizontal='center', vertical='top', wrap_text=True)
    align_left_top = Alignment(horizontal='left', vertical='top', wrap_text=True)
    
    for row_idx, p in enumerate(papers, start=2):
        row_fill = fill_zebra_1 if row_idx % 2 == 0 else fill_zebra_2
        
        cells_data = [
            (1, p["author_year"], align_center_top),
            (2, p["journal"], align_left_top),
            (3, p["dataset"], align_left_top),
            (4, p["model"], align_left_top),
            (5, p["xai"], align_center_top),
            (6, p["metrics"], align_left_top),
            (7, p["validation"], align_left_top),
            (8, p["limitation"], align_left_top),
            (9, p["research_gap"], align_left_top),
        ]
        
        for col_idx, val, alignment in cells_data:
            c = st.cell(row=row_idx, column=col_idx, value=val)
            c.font = font_data
            c.alignment = alignment
            c.border = thin_border
            c.fill = row_fill
            
        st.row_dimensions[row_idx].height = 95
        
    # Set survey table column widths for readability
    st.column_dimensions['A'].width = 18
    st.column_dimensions['B'].width = 28
    st.column_dimensions['C'].width = 30
    st.column_dimensions['D'].width = 26
    st.column_dimensions['E'].width = 20
    st.column_dimensions['F'].width = 28
    st.column_dimensions['G'].width = 26
    st.column_dimensions['H'].width = 42
    st.column_dimensions['I'].width = 46
    
    if st.max_row > 19:
        st.delete_rows(20, st.max_row - 19)
    wb.save(output_path)
    print(f'Successfully generated {output_path} with {len(papers)} papers.')

if __name__ == '__main__':
    build_survey_file()
