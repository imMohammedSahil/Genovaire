import { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Moon, Sun } from 'lucide-react';
import {
  api,
  DemoSingleBiopsy,
  EvolveRequest,
  EvolveResponse,
  ExplainResponse,
  PredictResponse,
} from './api/client';
import { LandingPage } from './components/landing/LandingPage';
import { TumorSampleSetup } from './components/sample/TumorSampleSetup';
import { OriginConformalView } from './components/overview/OriginConformalView';
import { PathwayNetwork } from './components/network/PathwayNetwork';
import { ClonalTree } from './components/evolution/ClonalTree';
import { OrganMapper3D } from './components/anatomy3d/OrganMapper3D';

type TabKey = 'overview' | 'network' | 'evolution' | 'anatomy';

const NAV_TABS: Array<{ id: TabKey; label: string; title: string }> = [
  { id: 'overview', label: 'Origin', title: 'Origin & Conformal' },
  { id: 'network', label: 'Pathway', title: 'Pathway Network' },
  { id: 'evolution', label: 'Clonal', title: 'Clonal Evolution' },
  { id: 'anatomy', label: '3D Map', title: '3D Organ Mapper' },
];

function parseStatusValue(raw: string | undefined): number {
  if (raw === undefined || raw === '') return 1;
  const lower = raw.trim().toLowerCase();
  if (['0', 'false', 'no', 'wt', 'wild-type', 'wildtype', 'unmutated', 'negative', 'none'].includes(lower)) {
    return 0;
  }
  const num = Number(lower);
  if (!Number.isNaN(num)) return num > 0 ? 1 : 0;
  return 1;
}

function isValidGeneToken(token: string): boolean {
  const clean = token.trim().toUpperCase();
  if (!clean || /^\d+(\.\d+)?$/.test(clean)) return false;
  return /^[A-Z][A-Z0-9._-]{0,19}$/.test(clean);
}

interface ParsedUploadSample {
  sampleId?: string;
  observedSite?: string;
  mutations: Record<string, number>;
  sequencedGenes?: string[];
  alpha?: number;
}

function parseUploadedSampleFile(fileName: string, rawText: string): ParsedUploadSample {
  const ext = fileName.split('.').pop()?.toLowerCase() ?? '';
  if (!['json', 'csv', 'tsv', 'txt'].includes(ext)) {
    throw new Error('Unsupported file type. Use .json, .csv, .tsv, or .txt.');
  }
  const trimmed = rawText.trim();
  if (!trimmed) {
    throw new Error('The uploaded file is empty.');
  }
  const baseId = fileName.replace(/\.[^.]+$/, '').trim() || 'UPLOADED-SAMPLE';

  // JSON: full payload, flat map, or gene array
  if (ext === 'json' || trimmed.startsWith('{') || trimmed.startsWith('[')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      throw new Error('Invalid JSON format.');
    }

    if (Array.isArray(parsed)) {
      const mutations: Record<string, number> = {};
      for (const item of parsed) {
        if (typeof item === 'string' && isValidGeneToken(item)) {
          mutations[item.trim().toUpperCase()] = 1;
        }
      }
      if (!Object.keys(mutations).length) {
        throw new Error('No valid gene symbols found in JSON array.');
      }
      return { sampleId: baseId, mutations };
    }

    if (parsed && typeof parsed === 'object') {
      const obj = parsed as Record<string, unknown>;
      const hasPayloadShape =
        'mutations' in obj || 'sequenced_genes' in obj || 'sample_id' in obj || 'observed_site' in obj || 'alpha' in obj;

      if (hasPayloadShape && obj.mutations && typeof obj.mutations === 'object' && !Array.isArray(obj.mutations)) {
        const mutations: Record<string, number> = {};
        for (const [k, v] of Object.entries(obj.mutations as Record<string, unknown>)) {
          if (isValidGeneToken(k)) {
            mutations[k.trim().toUpperCase()] = parseStatusValue(String(v ?? '1'));
          }
        }
        if (!Object.keys(mutations).length) {
          throw new Error('No valid mutations found in JSON payload.');
        }
        const sequencedGenes = Array.isArray(obj.sequenced_genes)
          ? obj.sequenced_genes
              .map((g) => String(g).trim().toUpperCase())
              .filter(isValidGeneToken)
          : undefined;
        const alphaVal = Number(obj.alpha);
        return {
          sampleId: typeof obj.sample_id === 'string' && obj.sample_id.trim() ? obj.sample_id.trim() : baseId,
          observedSite: typeof obj.observed_site === 'string' && obj.observed_site.trim() ? obj.observed_site.trim() : undefined,
          mutations,
          sequencedGenes: sequencedGenes && sequencedGenes.length ? sequencedGenes : undefined,
          alpha: alphaVal === 0.1 || alphaVal === 0.05 ? alphaVal : undefined,
        };
      }

      const mutations: Record<string, number> = {};
      for (const [k, v] of Object.entries(obj)) {
        if (isValidGeneToken(k)) {
          mutations[k.trim().toUpperCase()] = parseStatusValue(String(v ?? '1'));
        }
      }
      if (!Object.keys(mutations).length) {
        throw new Error('No valid gene entries found in JSON.');
      }
      return { sampleId: baseId, mutations };
    }

    throw new Error('JSON file must be an object or array of genes.');
  }

  // CSV / TSV: handle headers, MAF-style gene columns, and 2-column GENE,STATUS
  if (ext === 'csv' || ext === 'tsv') {
    const delim = ext === 'tsv' || (trimmed.includes('\t') && !trimmed.includes(',')) ? '\t' : ',';
    const lines = trimmed
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l && !l.startsWith('#'));

    if (!lines.length) {
      throw new Error('No rows found in the file.');
    }

    const headerCells = lines[0].split(delim).map((c) => c.trim().replace(/^["']|["']$/g, '').toLowerCase());
    const geneHeaderNames = ['gene', 'hugo_symbol', 'gene_symbol', 'symbol', 'gene_name', 'marker'];
    const statusHeaderNames = ['mutated', 'status', 'value', 'mutation', 'alteration', 'label', 'present'];

    const geneColIdx = headerCells.findIndex((h) => geneHeaderNames.includes(h));
    const statusColIdx = headerCells.findIndex((h) => statusHeaderNames.includes(h));
    const hasHeader = geneColIdx !== -1 || headerCells.some((h) => statusHeaderNames.includes(h));

    const startRow = hasHeader ? 1 : 0;
    const gIdx = geneColIdx !== -1 ? geneColIdx : 0;
    const sIdx = statusColIdx !== -1 ? statusColIdx : hasHeader ? -1 : 1;

    const mutations: Record<string, number> = {};
    for (let i = startRow; i < lines.length; i++) {
      const cells = lines[i].split(delim).map((c) => c.trim().replace(/^["']|["']$/g, ''));
      const rawGene = cells[gIdx] ?? '';
      if (!isValidGeneToken(rawGene)) continue;
      const rawStatus = sIdx >= 0 ? cells[sIdx] : undefined;
      mutations[rawGene.trim().toUpperCase()] = parseStatusValue(rawStatus);
    }

    if (!Object.keys(mutations).length) {
      throw new Error('No valid gene symbols found in CSV/TSV.');
    }
    return { sampleId: baseId, mutations };
  }

  // Plain text (.txt)
  const mutations: Record<string, number> = {};
  for (const token of trimmed.split(/[\s,;]+/)) {
    const t = token.trim();
    if (!t || t.startsWith('#')) continue;
    if (t.includes(':')) {
      const [g, val] = t.split(':');
      if (isValidGeneToken(g)) {
        mutations[g.trim().toUpperCase()] = parseStatusValue(val);
      }
    } else if (isValidGeneToken(t)) {
      mutations[t.toUpperCase()] = 1;
    }
  }
  if (!Object.keys(mutations).length) {
    throw new Error('No valid gene symbols found in file.');
  }
  return { sampleId: baseId, mutations };
}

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
  const [showLanding, setShowLanding] = useState<boolean>(true);
  const [showSetup, setShowSetup] = useState<boolean>(true);
  const [uploadStatus, setUploadStatus] = useState<{ type: 'success' | 'error'; text: string } | null>(null);
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    try {
      const saved = window.localStorage.getItem('genovaire-theme');
      if (saved === 'dark' || saved === 'light') return saved;
    } catch {
      // Ignore storage errors
    }
    return 'light';
  });

  const isLight = theme === 'light';

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle('dark', theme === 'dark');
    root.dataset.theme = theme;
    try {
      window.localStorage.setItem('genovaire-theme', theme);
    } catch {
      // Ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [activeTab, showSetup, showLanding]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [predictRes, setPredictRes] = useState<PredictResponse | null>(null);
  const [explainRes, setExplainRes] = useState<ExplainResponse | null>(null);
  const [evolveRes, setEvolveRes] = useState<EvolveResponse | null>(null);
  const [benchmarkSummary, setBenchmarkSummary] = useState<Record<string, unknown> | null>(null);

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
    const input = e.target;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;

    try {
      const text = await file.text();
      const parsed = parseUploadedSampleFile(file.name, text);
      setSelectedDemoId('');
      if (parsed.sampleId) setSampleId(parsed.sampleId);
      if (parsed.observedSite) setObservedSite(parsed.observedSite);
      setMutationsText(JSON.stringify(parsed.mutations, null, 2));
      if (parsed.sequencedGenes) {
        setSequencedText(parsed.sequencedGenes.join(', '));
      }
      if (parsed.alpha !== undefined) {
        setAlpha(parsed.alpha);
      }
      setError(null);
      const count = Object.keys(parsed.mutations).length;
      setUploadStatus({
        type: 'success',
        text: `Loaded ${file.name} · ${count} ${count === 1 ? 'gene' : 'genes'}`,
      });
    } catch (err) {
      setUploadStatus({
        type: 'error',
        text: err instanceof Error ? err.message : 'Could not read the uploaded file.',
      });
    }
  };

  useEffect(() => {
    if (!uploadStatus || uploadStatus.type !== 'success') return;
    const timer = window.setTimeout(() => setUploadStatus(null), 4500);
    return () => window.clearTimeout(timer);
  }, [uploadStatus]);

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
      setActiveTab('overview');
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
    <div
      className={`min-h-screen flex flex-col overflow-x-clip transition-colors duration-300 ${
        isLight ? 'bg-[#FAFAF8] text-[#111111]' : 'bg-black text-[#F5F5F7]'
      }`}
    >
      {/* Editorial Top Navbar */}
      <header
        className={`sticky top-0 z-40 px-5 sm:px-8 pb-4 bg-gradient-to-b to-transparent ${
          isLight
            ? 'from-[#FAFAF8]/95 via-[#FAFAF8]/75'
            : 'from-black/95 via-black/75'
        }`}
        style={{ paddingTop: 'max(1.25rem, env(safe-area-inset-top))' }}
      >
        <div className="relative mx-auto flex w-full max-w-[1560px] items-center justify-center min-h-[44px]">
          {/* Centered Flat Nav Links */}
          {!showLanding && (
            <nav
              aria-label="Primary Views"
              className="flex items-center gap-6 sm:gap-9 overflow-x-auto pr-14 sm:pr-0"
            >
              {[
                { id: 'home' as const, label: 'Home', title: 'Landing Page' },
                { id: 'setup' as const, label: 'Setup', title: 'Tumor Sample Setup' },
                ...NAV_TABS,
              ].map((item) => {
                const isHome = item.id === 'home';
                const isSetup = item.id === 'setup';
                const active = isHome
                  ? showLanding
                  : isSetup
                    ? !showLanding && showSetup
                    : !showLanding && !showSetup && activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    title={item.title}
                    onClick={() => {
                      if (isHome) {
                        setShowLanding(true);
                      } else if (isSetup) {
                        setShowLanding(false);
                        setShowSetup(true);
                      } else {
                        setShowLanding(false);
                        setActiveTab(item.id);
                        setShowSetup(false);
                      }
                    }}
                    className={`font-mono-tech relative shrink-0 whitespace-nowrap py-2 text-[12.5px] sm:text-[13px] uppercase tracking-[0.08em] transition-colors cursor-pointer ${
                      active
                        ? isLight
                          ? 'font-semibold text-[#111111]'
                          : 'font-semibold text-[#ECEFE4]'
                        : isLight
                          ? 'font-medium text-black/55 hover:text-[#111111]'
                          : 'font-medium text-white/60 hover:text-[#ECEFE4]'
                    }`}
                  >
                    <span>{item.label}</span>
                    {active && (
                      <span
                        aria-hidden="true"
                        className={`nav-wavy-underline ${
                          isLight ? 'nav-wavy-light' : 'nav-wavy-dark'
                        }`}
                      />
                    )}
                  </button>
                );
              })}
            </nav>
          )}

          {/* Right Bordered Theme Toggle */}
          <button
            type="button"
            onClick={() => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))}
            aria-label={`Switch to ${isLight ? 'dark' : 'light'} theme`}
            title={`Switch to ${isLight ? 'dark' : 'light'} theme`}
            className={`font-mono-tech absolute right-0 flex h-10 shrink-0 items-center gap-2 rounded-md border px-3.5 text-[11px] font-medium uppercase tracking-[0.08em] transition-colors cursor-pointer ${
              isLight
                ? 'border-black/[0.16] bg-[#FAFAF8]/70 text-[#111111] hover:border-black/40 hover:bg-black/[0.04]'
                : 'border-white/[0.18] bg-white/[0.03] text-[#ECEFE4] hover:border-white/40 hover:bg-white/[0.08]'
            }`}
          >
            {isLight ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">{isLight ? 'Dark' : 'Light'}</span>
          </button>
        </div>
      </header>

      <div className="flex flex-1 flex-col">

      {/* Main Content */}
      {showLanding ? (
        <LandingPage
          theme={theme}
          onStart={() => {
            setShowLanding(false);
            setShowSetup(true);
          }}
        />
      ) : showSetup ? (
        <main className="mx-auto flex w-full max-w-[1560px] flex-1 flex-col px-4 py-8 pb-28 sm:px-8">
            <TumorSampleSetup
              theme={theme}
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
              uploadStatus={uploadStatus}
              onRun={runAnalysis}
              loading={loading}
              error={error}
              hasResults={Boolean(predictRes)}
              onViewResults={() => setShowSetup(false)}
            />
          </main>
      ) : (
        <main className="mx-auto flex w-full max-w-[1540px] flex-1 flex-col px-4 py-6 pb-28 sm:px-8">
              <section className="min-w-0 flex-1">
                <AnimatePresence mode="wait">
                  <motion.div
                    key={activeTab}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
                  >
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
                  </motion.div>
                </AnimatePresence>
              </section>
            </main>
      )}
      </div>
          </div>
          );
}
