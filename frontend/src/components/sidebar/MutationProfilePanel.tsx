import { useMemo, useState } from 'react';
import { DemoSingleBiopsy, PredictResponse } from '../../api/client';
import { SegmentedControl } from '../ui/SegmentedControl';

interface MutationProfilePanelProps {
  demos: DemoSingleBiopsy[];
  selectedDemoId: string;
  onSelectDemo: (id: string) => void;
  sampleId: string;
  onSampleIdChange: (v: string) => void;
  observedSite: string;
  onObservedSiteChange: (v: string) => void;
  mutationsText: string;
  onMutationsTextChange: (v: string) => void;
  sequencedText: string;
  onSequencedTextChange: (v: string) => void;
  alpha: number;
  onAlphaChange: (v: number) => void;
  onFileUpload: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onRun: () => void;
  loading: boolean;
  error: string | null;
  predictRes: PredictResponse | null;
}

type InputMode = 'visual' | 'raw';

const INPUT_MODES: Array<{ id: InputMode; label: string }> = [
  { id: 'visual', label: 'Genes' },
  { id: 'raw', label: 'JSON' },
];

const ALPHA_OPTIONS = [
  { id: '0.1', label: '90%' },
  { id: '0.05', label: '95%' },
];

function safeParseMutations(raw: string): Record<string, number> | null {
  const trimmed = raw.trim();
  if (!trimmed) return {};
  if (trimmed.startsWith('{')) {
    try {
      const parsed = JSON.parse(trimmed) as Record<string, unknown>;
      const out: Record<string, number> = {};
      for (const [k, v] of Object.entries(parsed)) {
        const num = Number(v);
        if (!Number.isNaN(num)) out[k.trim().toUpperCase()] = num;
      }
      return out;
    } catch {
      return null;
    }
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

export function MutationProfilePanel({
  demos,
  selectedDemoId,
  onSelectDemo,
  sampleId,
  onSampleIdChange,
  observedSite,
  onObservedSiteChange,
  mutationsText,
  onMutationsTextChange,
  sequencedText,
  onSequencedTextChange,
  alpha,
  onAlphaChange,
  onFileUpload,
  onRun,
  loading,
  error,
  predictRes,
}: MutationProfilePanelProps) {
  const [inputMode, setInputMode] = useState<InputMode>('visual');
  const [newGene, setNewGene] = useState('');
  const [panelExpanded, setPanelExpanded] = useState(false);

  const parsedMutations = useMemo(() => safeParseMutations(mutationsText), [mutationsText]);

  const sequencedList = useMemo(
    () =>
      sequencedText
        .split(/[\s,;]+/)
        .map((s) => s.trim().toUpperCase())
        .filter(Boolean),
    [sequencedText]
  );

  const mutatedCount = parsedMutations
    ? Object.values(parsedMutations).filter((v) => v > 0).length
    : 0;

  const toggleGene = (gene: string) => {
    if (!parsedMutations) return;
    const next = { ...parsedMutations, [gene]: parsedMutations[gene] > 0 ? 0 : 1 };
    onMutationsTextChange(JSON.stringify(next, null, 2));
  };

  const removeGene = (gene: string) => {
    if (!parsedMutations) return;
    const next = { ...parsedMutations };
    delete next[gene];
    onMutationsTextChange(JSON.stringify(next, null, 2));
  };

  const addGene = () => {
    const g = newGene.trim().toUpperCase();
    if (!g) return;
    const base = parsedMutations ?? {};
    const next = { ...base, [g]: 1 };
    onMutationsTextChange(JSON.stringify(next, null, 2));
    setNewGene('');
  };

  const pctCompleteness = predictRes ? Math.round(predictRes.panel_completeness * 100) : 0;

  return (
    <div className="space-y-6">
      <section className="rounded-2xl border border-white/[0.15] bg-[#08080A] p-6 space-y-6">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 pb-1">
          <div>
            <div className="text-xs font-semibold uppercase tracking-[0.16em] text-white">
              00 · Tumor Sample
            </div>
            <div className="mt-1.5 text-[11px] leading-relaxed text-zinc-400">
              Select a patient or edit gene mutations
            </div>
          </div>
          <label className="shrink-0 cursor-pointer rounded-full border border-white/[0.18] bg-black/80 px-4 py-1.5 text-xs font-medium text-zinc-200 hover:text-white transition-colors">
            Upload
            <input
              type="file"
              accept=".json,.csv,.txt,.tsv"
              className="hidden"
              onChange={onFileUpload}
            />
          </label>
        </div>

        {/* Group 1: Patient & Biopsy Context */}
        <div className="rounded-xl border border-white/[0.12] bg-white/[0.025] p-5 space-y-4">
          {demos.length > 0 && (
            <div>
              <label className="block text-xs font-medium text-zinc-200 mb-2">
                Sample Patient
              </label>
              <select
                value={selectedDemoId}
                onChange={(e) => onSelectDemo(e.target.value)}
                className="w-full rounded-lg border border-white/[0.16] bg-black/80 px-3.5 py-2.5 text-xs text-white focus:outline-none focus:border-white/40"
              >
                {demos.map((d) => (
                  <option key={d.sample_id} value={d.sample_id} className="bg-[#08080A] text-zinc-100">
                    {d.label || d.description || d.sample_id}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="grid grid-cols-2 gap-3.5">
            <div>
              <label className="block text-[11px] font-medium text-zinc-300 mb-2">
                Sample ID
              </label>
              <input
                value={sampleId}
                onChange={(e) => onSampleIdChange(e.target.value)}
                className="w-full rounded-lg border border-white/[0.16] bg-black/80 px-3.5 py-2.5 font-mono-tech text-xs text-white focus:outline-none focus:border-white/40"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-zinc-300 mb-2">
                Biopsy Site
              </label>
              <select
                value={observedSite}
                onChange={(e) => onObservedSiteChange(e.target.value)}
                className="w-full rounded-lg border border-white/[0.16] bg-black/80 px-3.5 py-2.5 text-xs text-white focus:outline-none focus:border-white/40"
              >
                <option value="Liver" className="bg-[#08080A]">Liver</option>
                <option value="Lung" className="bg-[#08080A]">Lung</option>
                <option value="Brain" className="bg-[#08080A]">Brain</option>
                <option value="LymphNode" className="bg-[#08080A]">Lymph Node</option>
              </select>
            </div>
          </div>
        </div>

        {/* Group 2: Mutated Genes */}
        <div className="rounded-xl border border-white/[0.12] bg-white/[0.025] p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <span className="text-xs font-medium text-zinc-200">Mutated Genes</span>
              {parsedMutations && (
                <span className="rounded-full border border-white/[0.16] bg-black/80 px-2.5 py-0.5 font-mono-tech text-[11px] text-zinc-200">
                  {mutatedCount}/{Object.keys(parsedMutations).length}
                </span>
              )}
            </div>
            <SegmentedControl
              items={INPUT_MODES}
              value={inputMode}
              onChange={setInputMode}
              layoutId="mutation-input-mode"
            />
          </div>

          {inputMode === 'visual' && parsedMutations ? (
            <div className="space-y-4">
              <div className="flex flex-wrap gap-2.5">
                {Object.entries(parsedMutations).map(([gene, val]) => {
                  const active = val > 0;
                  return (
                    <div
                      key={gene}
                      className={`inline-flex items-center rounded-full border text-xs font-mono-tech transition-colors ${
                        active
                          ? 'border-white bg-white text-black font-semibold'
                          : 'border-white/[0.18] bg-black/80 text-zinc-300 hover:text-white'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => toggleGene(gene)}
                        className="px-3.5 py-1.5 cursor-pointer"
                      >
                        {gene}
                      </button>
                      <button
                        type="button"
                        onClick={() => removeGene(gene)}
                        className={`pr-3 text-xs opacity-65 hover:opacity-100 cursor-pointer ${
                          active ? 'text-black' : 'text-zinc-300'
                        }`}
                        aria-label={`Remove ${gene}`}
                      >
                        ×
                      </button>
                    </div>
                  );
                })}
              </div>

              <div className="flex gap-2.5 pt-1">
                <input
                  value={newGene}
                  onChange={(e) => setNewGene(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      addGene();
                    }
                  }}
                  placeholder="Add gene (e.g. TP53)"
                  className="flex-1 rounded-lg border border-white/[0.16] bg-black/80 px-3.5 py-2.5 font-mono-tech text-xs text-white placeholder:text-zinc-400 focus:outline-none focus:border-white/40"
                />
                <button
                  type="button"
                  onClick={addGene}
                  className="rounded-lg border border-white/[0.18] bg-black/80 px-4 py-2.5 text-xs font-medium text-zinc-200 hover:text-white transition-colors cursor-pointer"
                >
                  Add
                </button>
              </div>
            </div>
          ) : (
            <textarea
              rows={5}
              value={mutationsText}
              onChange={(e) => onMutationsTextChange(e.target.value)}
              className="w-full rounded-lg border border-white/[0.16] bg-black/80 p-3.5 font-mono-tech text-xs text-zinc-100 focus:outline-none focus:border-white/40"
            />
          )}
        </div>

        {/* Group 3: Tested Gene Panel + Confidence */}
        <div className="rounded-xl border border-white/[0.12] bg-white/[0.025] p-5 space-y-4">
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="text-xs font-medium text-zinc-200">Tested Gene Panel</span>
                <span className="rounded-full border border-white/[0.16] bg-black/80 px-2.5 py-0.5 font-mono-tech text-[11px] text-zinc-200">
                  {sequencedList.length > 0 ? `${sequencedList.length} genes` : 'Full'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setPanelExpanded((v) => !v)}
                className="text-xs font-medium text-zinc-300 hover:text-white transition-colors cursor-pointer"
              >
                {panelExpanded ? 'Done' : 'Edit'}
              </button>
            </div>

            {panelExpanded ? (
              <textarea
                rows={3}
                placeholder="Leave blank for full canonical panel"
                value={sequencedText}
                onChange={(e) => onSequencedTextChange(e.target.value)}
                className="w-full rounded-lg border border-white/[0.16] bg-black/80 p-2.5 font-mono-tech text-xs text-zinc-200 placeholder:text-zinc-400 focus:outline-none focus:border-white/40"
              />
            ) : sequencedList.length > 0 ? (
              <div className="line-clamp-2 font-mono-tech text-[11px] leading-relaxed text-zinc-300">
                {sequencedList.join(' · ')}
              </div>
            ) : (
              <div className="text-xs text-zinc-400">All 96 reference genes included</div>
            )}
          </div>

          <div className="flex items-center justify-between border-t border-white/[0.10] pt-4">
            <span className="text-xs font-medium text-zinc-200">Confidence Level</span>
            <SegmentedControl
              items={ALPHA_OPTIONS}
              value={String(alpha)}
              onChange={(v) => onAlphaChange(Number(v))}
              layoutId="alpha-pill"
            />
          </div>
        </div>

        {/* Primary CTA */}
        <button
          type="button"
          onClick={onRun}
          disabled={loading}
          className="w-full rounded-full bg-white py-3.5 px-4 text-sm font-semibold text-black transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
        >
          {loading ? 'Analyzing...' : 'Analyze Sample'}
        </button>

        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/[0.06] px-3 py-2.5 text-xs text-red-300">
            {error}
          </div>
        )}
      </section>

      {/* Panel QC Hairline Card */}
      {predictRes && (
        <section className="rounded-2xl border border-white/[0.15] bg-[#08080A] p-6 space-y-5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-widest text-zinc-300">
              Sample Quality
            </span>
            <span className="font-mono-tech text-[11px] text-zinc-300">
              {predictRes.inference_ms.toFixed(1)} ms
            </span>
          </div>

          <div className="space-y-2">
            <div className="flex items-baseline justify-between text-xs">
              <span className="text-zinc-300">Genes Tested</span>
              <span className="font-mono-tech text-white">
                {predictRes.observed_genes_count}/{predictRes.total_canonical_genes} ({pctCompleteness}%)
              </span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  pctCompleteness >= 50 ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
                style={{ width: `${pctCompleteness}%` }}
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 border-t border-white/[0.10] pt-3.5">
            <div>
              <div className="text-[11px] text-zinc-300">Valid Genes</div>
              <div className="mt-0.5 font-mono-tech text-lg font-semibold text-white">
                {(predictRes.hgnc_mapping_rate * 100).toFixed(0)}%
              </div>
            </div>
            <div className="border-l border-white/[0.10] pl-4">
              <div className="text-[11px] text-zinc-300">Clarity</div>
              <div className="mt-0.5 font-mono-tech text-lg font-semibold text-white">
                {Math.max(0, Math.round((1 - predictRes.entropy_ratio) * 100))}%
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
