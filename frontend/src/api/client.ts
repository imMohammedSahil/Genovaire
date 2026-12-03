export interface TopKPrediction {
  cancer_type: string;
  probability: number;
}

export interface PredictRequest {
  sample_id: string;
  mutations: Record<string, number>;
  sequenced_genes?: string[] | null;
  alpha: number;
}

export interface PredictResponse {
  sample_id: string;
  top_prediction: string;
  top_k: TopKPrediction[];
  conformal_set: string[];
  conformal_alpha: number;
  entropy_ratio: number;
  abstain: boolean;
  low_panel_coverage: boolean;
  panel_completeness: number;
  hgnc_mapping_rate: number;
  observed_genes_count: number;
  total_canonical_genes: number;
  inference_ms: number;
}

export interface GeneScore {
  gene: string;
  score: number;
}

export interface PathwayScore {
  pathway: string;
  score: number;
}

export interface CytoscapeNode {
  data: {
    id: string;
    label: string;
    type: 'gene' | 'pathway' | 'origin' | string;
    score?: number;
  };
}

export interface CytoscapeEdge {
  data: {
    source: string;
    target: string;
    weight: number;
  };
}

export interface ExplainResponse {
  sample_id: string;
  predicted_origin: string;
  top_genes: GeneScore[];
  top_pathways: PathwayScore[];
  cytoscape_nodes: CytoscapeNode[];
  cytoscape_edges: CytoscapeEdge[];
}

export interface BiopsySample {
  site_name: string;
  mutations: Record<string, number>;
  sequenced_genes?: string[] | null;
}

export interface EvolveRequest {
  patient_id: string;
  biopsies: BiopsySample[];
  is_synthetic_demo: boolean;
}

export interface TreeNode {
  id: string;
  n_mutations: number;
}

export interface TreeEdge {
  source: string;
  target: string;
  distance: number;
}

export interface EvolveResponse {
  patient_id: string;
  is_synthetic_demo: boolean;
  nodes: TreeNode[];
  edges: TreeEdge[];
  truncal_mutations: string[];
  shared_branch_mutations: string[];
  private_mutations: Record<string, string[]>;
  distance_matrix: number[][];
  n_shared_sequenced_genes: number;
}

export interface DemoSingleBiopsy {
  sample_id: string;
  label: string;
  observed_site?: string;
  mutations: Record<string, number>;
  sequenced_genes?: string[] | null;
}

export interface DemoCohortsResponse {
  single_biopsies: DemoSingleBiopsy[];
  evolution_demo: EvolveRequest;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  n_genes: number;
  n_classes: number;
}

const API_BASE = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE || 'http://localhost:8000/api/v1';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => requestJson<HealthResponse>('/health'),
  demoCohorts: () => requestJson<DemoCohortsResponse>('/cohorts/demo'),
  benchmarkSummary: () => requestJson<Record<string, unknown>>('/benchmark/summary'),
  predict: (body: PredictRequest) =>
    requestJson<PredictResponse>('/predict', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  explain: (body: { sample_id: string; mutations: Record<string, number>; sequenced_genes?: string[] | null }) =>
    requestJson<ExplainResponse>('/explain', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  evolve: (body: EvolveRequest) =>
    requestJson<EvolveResponse>('/evolve', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
};
