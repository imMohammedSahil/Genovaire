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
  label?: string;
  description?: string;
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

const API_STORAGE_KEY = 'genovaire_api_base';
const DEFAULT_NATIVE_API_BASE = 'https://itssahil-genovaire-api.hf.space/api/v1';

function isCapacitorNative(): boolean {
  if (typeof window === 'undefined') return false;
  const cap = (window as unknown as { Capacitor?: { isNativePlatform?: () => boolean } }).Capacitor;
  return Boolean(cap?.isNativePlatform?.());
}

export function getApiBase(): string {
  if (typeof window !== 'undefined') {
    const saved = window.localStorage.getItem(API_STORAGE_KEY)?.trim();
    if (saved) return saved.replace(/\/+$/, '');
  }
  const envBase = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE;
  if (envBase) return envBase.replace(/\/+$/, '');
  return isCapacitorNative() ? DEFAULT_NATIVE_API_BASE : '/api/v1';
}

export function setApiBase(url: string): void {
  if (typeof window === 'undefined') return;
  const cleaned = url.trim().replace(/\/+$/, '');
  if (!cleaned) {
    window.localStorage.removeItem(API_STORAGE_KEY);
  } else {
    const normalized = cleaned.endsWith('/api/v1') ? cleaned : `${cleaned}/api/v1`;
    window.localStorage.setItem(API_STORAGE_KEY, normalized);
  }
}

const GRADIO_ENDPOINT_MAP: Record<string, string> = {
  '/health': 'health',
  '/cohorts/demo': 'cohorts_demo',
  '/benchmark/summary': 'benchmark_summary',
  '/predict': 'predict',
  '/explain': 'explain',
  '/evolve': 'evolve',
};

async function callGradioEndpoint<T>(spaceOrigin: string, apiName: string, payload?: unknown): Promise<T> {
  const dataArgs = payload !== undefined ? [payload] : [];
  const initRes = await fetch(`${spaceOrigin}/gradio_api/call/${apiName}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data: dataArgs }),
  });
  if (!initRes.ok) {
    const text = await initRes.text();
    throw new Error(`API ${initRes.status}: ${text || initRes.statusText}`);
  }
  const { event_id } = (await initRes.json()) as { event_id: string };
  const streamRes = await fetch(`${spaceOrigin}/gradio_api/call/${apiName}/${event_id}`);
  if (!streamRes.ok) {
    const text = await streamRes.text();
    throw new Error(`API ${streamRes.status}: ${text || streamRes.statusText}`);
  }
  const sseText = await streamRes.text();
  const lines = sseText.split(/\r?\n/);
  let currentEvent = '';
  for (const line of lines) {
    if (line.startsWith('event:')) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      const rawData = line.slice(5).trim();
      if (currentEvent === 'error') {
        throw new Error(`API error: ${rawData}`);
      }
      if (currentEvent === 'complete') {
        const parsed = JSON.parse(rawData) as [T];
        return parsed[0];
      }
    }
  }
  throw new Error(`Unexpected Gradio API response for ${apiName}`);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const base = getApiBase();
  if (base.includes('.hf.space')) {
    const spaceOrigin = base.replace(/\/api\/v1$/, '');
    const apiName = GRADIO_ENDPOINT_MAP[path] || path.replace(/^\/+/, '').replace(/\//g, '_');
    const payload = init?.body ? JSON.parse(String(init.body)) : undefined;
    return callGradioEndpoint<T>(spaceOrigin, apiName, payload);
  }
  const res = await fetch(`${base}${path}`, {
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
