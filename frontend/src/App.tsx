import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Monitor, Smartphone } from 'lucide-react';
import {
  api,
  DemoSingleBiopsy,
  EvolveRequest,
  EvolveResponse,
  ExplainResponse,
  getApiBase,
  PredictResponse,
  setApiBase,
} from './api/client';
import { TumorSampleSetup } from './components/sample/TumorSampleSetup';
import { OriginConformalView } from './components/overview/OriginConformalView';
import { PathwayNetwork } from './components/network/PathwayNetwork';
import { ClonalTree } from './components/evolution/ClonalTree';
import { OrganMapper3D } from './components/anatomy3d/OrganMapper3D';

type TabKey = 'overview' | 'network' | 'evolution' | 'anatomy';

const NAV_TABS: Array<{ id: TabKey; label: string }> = [
  { id: 'overview', label: 'Origin & Conformal' },
  { id: 'network', label: 'Pathway Network' },
  { id: 'evolution', label: 'Clonal Evolution' },
  { id: 'anatomy', label: '3D Organ Mapper' },
];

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
  const [showSetup, setShowSetup] = useState<boolean>(true);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [activeTab, showSetup]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [predictRes, setPredictRes] = useState<PredictResponse | null>(null);
  const [explainRes, setExplainRes] = useState<ExplainResponse | null>(null);
  const [evolveRes, setEvolveRes] = useState<EvolveResponse | null>(null);
  const [benchmarkSummary, setBenchmarkSummary] = useState<Record<string, unknown> | null>(null);
  const [serverInput, setServerInput] = useState<string>(() => getApiBase());
  const [serverSaved, setServerSaved] = useState<boolean>(false);
  const [phonePreview, setPhonePreview] = useState<boolean>(false);

  useEffect(() => {
    (async () => {
      try {
        const [demoData, bench] = await Promise.all([
          api.demoCohorts().catch(() => null),
          api.benchmarkSummary().catch(() => null),
        ]);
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
      setShowSetup(false);

      if (!benchmarkSummary) {
        api.benchmarkSummary().then(setBenchmarkSummary).catch(() => null);
      }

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

  return (
    <div className="min-h-screen bg-black text-[#F5F5F7] flex flex-col">
      {/* Floating Dark Capsule Top Navbar */}
      <header
        className="sticky top-0 z-40 px-4 pb-2 bg-gradient-to-b from-black via-black/85 to-transparent"
        style={{ paddingTop: 'max(0.75rem, env(safe-area-inset-top))' }}
      >
        <div className="mx-auto flex w-fit max-w-full items-center gap-2 sm:gap-5 rounded-full border border-white/[0.14] bg-[#111114]/95 p-1.5 pr-4 shadow-[0_12px_36px_rgba(0,0,0,0.85)] backdrop-blur-xl">
          {/* Left White Circle Brand Mark */}
          <button
            type="button"
            onClick={() => {
              setActiveTab('overview');
              setShowSetup(true);
            }}
            className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-white text-black transition-transform hover:scale-105 cursor-pointer"
          >
            <svg viewBox="0 0 24 27" className="h-6 w-6" fill="currentColor" aria-hidden="true">
              {/* Top helix dots */}
              <circle cx="9.2" cy="3.0" r="1.45" />
              <circle cx="11.1" cy="5.2" r="1.15" />

              {/* Tilted DNA base-pair rungs */}
              <line x1="10.8" y1="7.6" x2="13.8" y2="5.8" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" />
              <circle cx="10.8" cy="7.6" r="1.1" />
              <circle cx="13.8" cy="5.8" r="1.05" />

              <line x1="8.5" y1="10.1" x2="15.6" y2="7.6" stroke="currentColor" strokeWidth="1.05" strokeLinecap="round" />
              <circle cx="8.5" cy="10.1" r="1.15" />
              <circle cx="15.6" cy="7.6" r="1.15" />

              <line x1="7.4" y1="12.6" x2="16.7" y2="9.8" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
              <circle cx="7.4" cy="12.6" r="1.15" />
              <circle cx="16.7" cy="9.8" r="1.15" />

              <line x1="8.0" y1="15.3" x2="16.1" y2="12.5" stroke="currentColor" strokeWidth="1.05" strokeLinecap="round" />
              <circle cx="8.0" cy="15.3" r="1.25" />
              <circle cx="16.1" cy="12.5" r="1.0" />

              <line x1="9.6" y1="17.5" x2="14.3" y2="15.0" stroke="currentColor" strokeWidth="1.0" strokeLinecap="round" />
              <circle cx="9.6" cy="17.5" r="1.15" />
              <circle cx="14.3" cy="15.0" r="0.85" />

              {/* Bottom helix dots */}
              <circle cx="12.2" cy="18.8" r="1.05" />
              <circle cx="14.2" cy="20.5" r="1.05" />
              <circle cx="15.2" cy="22.3" r="0.95" />
              <circle cx="14.9" cy="24.1" r="0.85" />
            </svg>
          </button>

          {/* Center Clean Text Links */}
          <nav
            aria-label="Primary Views"
            className="flex items-center gap-1 sm:gap-2 overflow-x-auto px-1"
          >
            <button
              type="button"
              onClick={() => setShowSetup(true)}
              className={`relative whitespace-nowrap rounded-full px-3 py-1.5 text-xs transition-colors cursor-pointer ${showSetup
                  ? 'font-semibold text-white'
                  : 'font-medium text-zinc-400 hover:text-zinc-100'
                }`}
            >
              Setup
              {showSetup && (
                <motion.span
                  layoutId="capsule-nav-dot"
                  transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                  className="absolute bottom-0.5 left-1/2 h-1 w-1 -translate-x-1/2 rounded-full bg-white"
                />
              )}
            </button>

            {NAV_TABS.map((tab) => {
              const active = !showSetup && activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(tab.id);
                    setShowSetup(false);
                  }}
                  className={`relative whitespace-nowrap rounded-full px-3 py-1.5 text-xs transition-colors cursor-pointer ${active
                      ? 'font-semibold text-white'
                      : 'font-medium text-zinc-400 hover:text-zinc-100'
                    }`}
                >
                  {tab.label}
                  {active && (
                    <motion.span
                      layoutId="capsule-nav-dot"
                      transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                      className="absolute bottom-0.5 left-1/2 h-1 w-1 -translate-x-1/2 rounded-full bg-white"
                    />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Desktop-only Phone View Preview Toggle */}
          <button
            type="button"
            onClick={() => setPhonePreview((v) => !v)}
            title="Toggle Mobile Phone Preview"
            className={`hidden md:inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer ${
              phonePreview
                ? 'border-emerald-400/40 bg-emerald-500/20 text-emerald-300'
                : 'border-white/[0.12] bg-white/[0.05] text-zinc-300 hover:bg-white hover:text-black'
            }`}
          >
            {phonePreview ? <Monitor className="h-3.5 w-3.5" /> : <Smartphone className="h-3.5 w-3.5" />}
            <span>{phonePreview ? 'Desktop View' : 'Phone View'}</span>
          </button>
        </div>
      </header>

      <div
        className={
          phonePreview
            ? 'mx-auto my-3 flex w-[390px] max-w-full h-[780px] max-h-[84vh] flex-col overflow-y-auto overflow-x-hidden rounded-[40px] border-[10px] border-zinc-800 bg-black shadow-[0_24px_80px_rgba(0,0,0,0.95)] ring-1 ring-white/15'
            : 'flex flex-1 flex-col'
        }
      >

      {/* Main Content */}
      {showSetup ? (
        <main className="mx-auto flex w-full max-w-[1560px] flex-1 flex-col px-4 py-8 pb-28 sm:px-8">
            <TumorSampleSetup
              demos={demos}
              selectedDemoId={selectedDemoId}
              onSelectDemo={handleSelectDemo}
              sampleId={sampleId}
              onSampleIdChange={setSampleId}
              observedSite={observedSite}
              onObservedSiteChange={setObservedSite}
              mutationsText={mutationsText}
              onMutationsTextChange={setMutationsText}
              sequencedText={sequencedText}
              onSequencedTextChange={setSequencedText}
              alpha={alpha}
              onAlphaChange={setAlpha}
              onFileUpload={handleFileUpload}
              onRun={runAnalysis}
              loading={loading}
              error={error}
              hasResults={Boolean(predictRes)}
              onViewResults={() => setShowSetup(false)}
            />
            <div className="mx-auto mt-6 flex w-full max-w-2xl flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-white/[0.02] px-4 py-2.5 text-xs text-zinc-400">
              <span className="font-mono-tech text-[11px] text-zinc-500">Backend API:</span>
              <input
                type="text"
                value={serverInput}
                onChange={(e) => {
                  setServerInput(e.target.value);
                  setServerSaved(false);
                }}
                placeholder="http://10.248.221.181:8000/api/v1"
                className="min-w-[200px] flex-1 rounded-lg border border-white/[0.1] bg-black/50 px-2.5 py-1 font-mono-tech text-[11px] text-zinc-200 outline-none focus:border-white/30"
              />
              <button
                type="button"
                onClick={() => {
                  setApiBase(serverInput);
                  setServerInput(getApiBase());
                  setServerSaved(true);
                  window.location.reload();
                }}
                className="rounded-lg border border-white/[0.14] bg-white/10 px-3 py-1 font-medium text-white transition-colors hover:bg-white hover:text-black cursor-pointer"
              >
                {serverSaved ? 'Saved' : 'Save & Connect'}
              </button>
            </div>
          </main>
      ) : (
        <main className="mx-auto flex w-full max-w-[1540px] flex-1 flex-col px-4 py-6 pb-28 sm:px-8">
              <section className="min-w-0 flex-1">
                {activeTab === 'overview' && (
                  <OriginConformalView
                    predictRes={predictRes}
                    explainRes={explainRes}
                    benchmarkSummary={benchmarkSummary}
                    loading={loading}
                  />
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
      )}
      </div>
          </div>
          );
}
