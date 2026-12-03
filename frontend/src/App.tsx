import { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Dna,
  GitBranch,
  Network,
  Orbit,
  Play,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import {
  api,
  DemoSingleBiopsy,
  EvolveRequest,
  EvolveResponse,
  ExplainResponse,
  HealthResponse,
  PredictResponse,
} from './api/client';
import { PathwayNetwork } from './components/network/PathwayNetwork';
import { ClonalTree } from './components/evolution/ClonalTree';
import { OrganMapper3D } from './components/anatomy3d/OrganMapper3D';

type TabKey = 'overview' | 'network' | 'evolution' | 'anatomy';

function parseMutationInput(raw: string): Record<string, number> {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  if (trimmed.startsWith('{')) {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    const out: Record<string, number> = {};
    for (const [k, v] of Object.entries(parsed)) {
      const num = Number(v);
      if (!Number.isNaN(num)) out[k.trim().toUpperCase()] = num;
    }
    return out;
  }
  const out: Record<string, number> = {};
  for (const token of trimmed.split(/[\s,;]+/)) {
    const t = token.trim();
    if (!t) continue;
    if (t.includes(':')) {
      const [g, val] = t.split(':');
      out[g.trim().toUpperCase()] = Number(val) || 1;
    } else {
      out[t.toUpperCase()] = 1;
    }
  }
  return out;
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [demos, setDemos] = useState<DemoSingleBiopsy[]>([]);
  const [evolutionDemo, setEvolutionDemo] = useState<EvolveRequest | null>(null);
  const [selectedDemoId, setSelectedDemoId] = useState<string>('');

  const [sampleId, setSampleId] = useState<string>('DEMO-SAMPLE-01');
  const [observedSite, setObservedSite] = useState<string>('Liver');
  const [mutationsText, setMutationsText] = useState<string>(
    JSON.stringify({ KRAS: 1, APC: 1, SMAD4: 1, PIK3CA: 1 }, null, 2)
  );
  const [sequencedText, setSequencedText] = useState<string>('');
  const [alpha, setAlpha] = useState<number>(0.1);

  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [predictRes, setPredictRes] = useState<PredictResponse | null>(null);
  const [explainRes, setExplainRes] = useState<ExplainResponse | null>(null);
  const [evolveRes, setEvolveRes] = useState<EvolveResponse | null>(null);
  const [benchmarkSummary, setBenchmarkSummary] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const [h, demoData, bench] = await Promise.all([
          api.health().catch(() => null),
          api.demoCohorts().catch(() => null),
          api.benchmarkSummary().catch(() => null),
        ]);
        if (h) setHealth(h);
        if (bench) setBenchmarkSummary(bench);
        if (demoData) {
          setDemos(demoData.single_biopsies || []);
          setEvolutionDemo(demoData.evolution_demo || null);
          if (demoData.single_biopsies?.length) {
            const first = demoData.single_biopsies[0];
            setSelectedDemoId(first.sample_id);
            setSampleId(first.sample_id);
            setObservedSite(first.observed_site || 'Liver');
            setMutationsText(JSON.stringify(first.mutations, null, 2));
            setSequencedText((first.sequenced_genes || []).join(', '));
          }
          if (demoData.evolution_demo) {
            api.evolve(demoData.evolution_demo).then(setEvolveRes).catch(() => null);
          }
        }
      } catch {
        // Handled per-request
      }
    })();
  }, []);

  const handleSelectDemo = (id: string) => {
    setSelectedDemoId(id);
    const found = demos.find((d) => d.sample_id === id);
    if (!found) return;
    setSampleId(found.sample_id);
    setObservedSite(found.observed_site || 'Liver');
    setMutationsText(JSON.stringify(found.mutations, null, 2));
    setSequencedText((found.sequenced_genes || []).join(', '));
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setSampleId(file.name.replace(/\.[^.]+$/, ''));
    setMutationsText(text);
  };

  const runAnalysis = async () => {
    setError(null);
    setLoading(true);
    try {
      const mutations = parseMutationInput(mutationsText);
      const sequenced_genes = sequencedText
        .split(/[\s,;]+/)
        .map((s) => s.trim().toUpperCase())
        .filter(Boolean);

      const [pred, exp] = await Promise.all([
        api.predict({
          sample_id: sampleId || 'CUSTOM-SAMPLE',
          mutations,
          sequenced_genes: sequenced_genes.length ? sequenced_genes : null,
          alpha,
        }),
        api.explain({
          sample_id: sampleId || 'CUSTOM-SAMPLE',
          mutations,
          sequenced_genes: sequenced_genes.length ? sequenced_genes : null,
        }),
      ]);
      setPredictRes(pred);
      setExplainRes(exp);

      if (evolutionDemo && !evolveRes) {
        const evo = await api.evolve(evolutionDemo);
        setEvolveRes(evo);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to run inference');
    } finally {
      setLoading(false);
    }
  };

  const pctCompleteness = predictRes ? Math.round(predictRes.panel_completeness * 100) : 0;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Header */}
      <header className="border-b border-slate-800/80 bg-slate-900/70 backdrop-blur sticky top-0 z-20">
        <div className="w-full px-4 sm:px-6 lg:px-8 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-sky-500 to-emerald-500 flex items-center justify-center shadow-lg shadow-sky-500/20">
              <Dna className="w-5 h-5 text-slate-950" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-100">
                OncoOrigin <span className="text-sky-400 font-medium">· MAP-Net</span>
              </h1>
              <p className="text-xs text-slate-400">
                Mask-Aware Conformal CUP Origin Prediction & Clonal Evolution
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <div
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full border ${
                health?.model_loaded
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : 'border-amber-500/40 bg-amber-500/10 text-amber-300'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  health?.model_loaded ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                }`}
              />
              {health?.model_loaded
                ? `Backend Ready (${health.n_genes} genes · ${health.n_classes} types)`
                : 'Backend Offline (start uvicorn on :8000)'}
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="w-full px-4 sm:px-6 lg:px-8 py-6 grid grid-cols-1 lg:grid-cols-12 gap-6 flex-1">
        {/* Left Sidebar: Upload, Demo Selector & QC */}
        <aside className="lg:col-span-4 xl:col-span-3 space-y-4">
          <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                <Activity className="w-4 h-4 text-sky-400" />
                Tumor Mutation Profile
              </h2>
              <label className="cursor-pointer inline-flex items-center gap-1 text-xs text-sky-400 hover:text-sky-300">
                <Upload className="w-3.5 h-3.5" />
                Upload JSON/CSV
                <input type="file" accept=".json,.csv,.txt,.tsv" className="hidden" onChange={handleFileUpload} />
              </label>
            </div>

            {demos.length > 0 && (
              <div>
                <label className="block text-xs text-slate-400 mb-1">Curated Demo Cohort</label>
                <select
                  value={selectedDemoId}
                  onChange={(e) => handleSelectDemo(e.target.value)}
                  className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-sky-500"
                >
                  {demos.map((d) => (
                    <option key={d.sample_id} value={d.sample_id}>
                      {d.label}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Sample ID</label>
                <input
                  value={sampleId}
                  onChange={(e) => setSampleId(e.target.value)}
                  className="w-full rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-xs font-mono text-slate-100"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Observed Biopsy Site</label>
                <select
                  value={observedSite}
                  onChange={(e) => setObservedSite(e.target.value)}
                  className="w-full rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-xs text-slate-100"
                >
                  <option value="Liver">Liver</option>
                  <option value="Lung">Lung</option>
                  <option value="Brain">Brain</option>
                  <option value="LymphNode">Lymph Node</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">
                Mutations (JSON dict or comma-separated HGNC genes)
              </label>
              <textarea
                rows={5}
                value={mutationsText}
                onChange={(e) => setMutationsText(e.target.value)}
                className="w-full rounded-lg bg-slate-950 border border-slate-800 p-2.5 text-xs font-mono text-slate-200 focus:outline-none focus:border-sky-500"
              />
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">
                Sequenced Panel Genes (optional, comma-separated)
              </label>
              <input
                placeholder="Leave blank for full canonical panel"
                value={sequencedText}
                onChange={(e) => setSequencedText(e.target.value)}
                className="w-full rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-xs font-mono text-slate-200"
              />
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Conformal Error (α)</label>
                <select
                  value={alpha}
                  onChange={(e) => setAlpha(Number(e.target.value))}
                  className="rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-xs text-slate-100"
                >
                  <option value={0.1}>α = 0.10 (90% Coverage)</option>
                  <option value={0.05}>α = 0.05 (95% Coverage)</option>
                </select>
              </div>

              <button
                onClick={runAnalysis}
                disabled={loading}
                className="mt-4 flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-60 text-slate-950 font-semibold text-xs py-2.5 px-4 transition cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" />
                {loading ? 'Running MAP-Net...' : 'Predict & Explain'}
              </button>
            </div>

            {error && (
              <div className="p-2.5 rounded-lg border border-rose-500/40 bg-rose-500/10 text-rose-200 text-xs">
                {error}
              </div>
            )}
          </section>

          {/* Panel QC Card */}
          {predictRes && (
            <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Panel Completeness QC
                </h3>
                <span className="text-xs font-mono text-sky-400">
                  {predictRes.inference_ms.toFixed(1)} ms
                </span>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-400">
                    Observed Genes ({predictRes.observed_genes_count}/{predictRes.total_canonical_genes})
                  </span>
                  <span className="font-mono text-slate-200">{pctCompleteness}%</span>
                </div>
                <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      pctCompleteness >= 50 ? 'bg-emerald-500' : 'bg-amber-500'
                    }`}
                    style={{ width: `${pctCompleteness}%` }}
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs pt-1">
                <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">HGNC Match Rate</div>
                  <div className="font-mono text-slate-100 font-semibold">
                    {(predictRes.hgnc_mapping_rate * 100).toFixed(0)}%
                  </div>
                </div>
                <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-slate-400">Entropy Ratio</div>
                  <div className="font-mono text-slate-100 font-semibold">
                    {predictRes.entropy_ratio.toFixed(3)}
                  </div>
                </div>
              </div>
            </section>
          )}
        </aside>

        {/* Right Workspace: Tabs & Visualizations */}
        <section className="lg:col-span-8 xl:col-span-9 space-y-4">
          {/* Tab Switcher */}
          <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-3">
            {[
              { key: 'overview', label: 'Origin & Conformal', icon: ShieldCheck },
              { key: 'network', label: 'Pathway Network', icon: Network },
              { key: 'evolution', label: 'Clonal Evolution', icon: GitBranch },
              { key: 'anatomy', label: '3D Organ Mapper', icon: Orbit },
            ].map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                onClick={() => setActiveTab(key as TabKey)}
                className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-medium transition cursor-pointer ${
                  activeTab === key
                    ? 'bg-sky-500/15 text-sky-300 border border-sky-500/40'
                    : 'bg-slate-900/60 text-slate-400 border border-slate-800 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </div>

          {/* Tab 1: Overview */}
          {activeTab === 'overview' && (
            <div className="space-y-4">
              {predictRes ? (
                <>
                  {(predictRes.abstain || predictRes.low_panel_coverage) && (
                    <div className="flex items-start gap-2.5 p-3.5 rounded-xl border border-amber-500/40 bg-amber-500/10 text-amber-200 text-xs">
                      <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400 mt-0.5" />
                      <div>
                        <strong>
                          {predictRes.abstain ? 'Conformal / OOD Abstention Triggered: ' : 'Low Panel Coverage Warning: '}
                        </strong>
                        High epistemic uncertainty or sparse gene coverage detected. Review the full Conformal
                        Prediction Set below rather than relying solely on Top-1.
                      </div>
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                      <div className="text-xs text-slate-400 mb-1">Top-1 Predicted Primary Origin</div>
                      <div className="text-2xl font-bold text-emerald-400 flex items-center gap-2">
                        {predictRes.top_prediction}
                        <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                      </div>
                      <div className="text-xs text-slate-400 mt-2">
                        Calibrated confidence:{' '}
                        <span className="font-mono text-slate-200">
                          {((predictRes.top_k[0]?.probability ?? 0) * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                      <div className="text-xs text-slate-400 mb-2">
                        Conformal Prediction Set C(X) · {Math.round((1 - predictRes.conformal_alpha) * 100)}% Target Coverage
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        {predictRes.conformal_set.map((c) => (
                          <span
                            key={c}
                            className="px-2.5 py-1 rounded-md bg-sky-500/15 border border-sky-500/35 text-sky-200 font-mono text-xs font-semibold"
                          >
                            {c}
                          </span>
                        ))}
                      </div>
                      <div className="text-xs text-slate-500 mt-2">
                        Set size |C(X)| = {predictRes.conformal_set.length}
                      </div>
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                      Calibrated Top-5 Differential Diagnosis
                    </h3>
                    <div className="space-y-2.5">
                      {predictRes.top_k.map((item) => (
                        <div key={item.cancer_type} className="text-xs">
                          <div className="flex justify-between mb-1">
                            <span className="font-mono font-semibold text-slate-200">{item.cancer_type}</span>
                            <span className="font-mono text-sky-300">{(item.probability * 100).toFixed(2)}%</span>
                          </div>
                          <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                            <div
                              className="h-full bg-gradient-to-r from-sky-500 to-emerald-400 rounded-full"
                              style={{ width: `${Math.min(100, item.probability * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              ) : (
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-8 text-center space-y-2">
                  <Cpu className="w-8 h-8 text-sky-400 mx-auto" />
                  <h3 className="text-sm font-semibold text-slate-100">Ready for Calibrated Inference</h3>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Select a demo biopsy or paste/upload a tumor mutation profile on the left, then click{' '}
                    <strong>Predict &amp; Explain</strong> to inspect calibrated probabilities, conformal sets,
                    pathway networks, and 3D anatomical mapping.
                  </p>
                </div>
              )}

              {benchmarkSummary && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-4">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">
                    Verified IEEE Benchmark Snapshot (TCGA)
                  </h3>
                  <pre className="text-[11px] font-mono text-slate-300 overflow-x-auto max-h-40">
                    {JSON.stringify(benchmarkSummary, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          )}

          {activeTab === 'network' && <PathwayNetwork explain={explainRes} loading={loading} />}
          {activeTab === 'evolution' && <ClonalTree evolve={evolveRes} loading={loading} />}
          {activeTab === 'anatomy' && (
            <OrganMapper3D
              predictedOrigin={predictRes?.top_prediction ?? null}
              observedSite={observedSite}
            />
          )}
        </section>
      </main>
    </div>
  );
}
