import { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, LayoutGroup, motion } from 'framer-motion';
import { Check, ChevronDown } from 'lucide-react';
import { DemoSingleBiopsy } from '../../api/client';
import { SegmentedControl } from '../ui/SegmentedControl';

interface TumorSampleSetupProps {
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
  hasResults: boolean;
  onViewResults: () => void;
}

type CardId = 'patient' | 'genes' | 'panel';
type InputMode = 'visual' | 'raw';

const INPUT_MODES: Array<{ id: InputMode; label: string }> = [
  { id: 'visual', label: 'Genes' },
  { id: 'raw', label: 'JSON' },
];

const BIOPSY_SITES = [
  { value: 'Liver', label: 'Liver' },
  { value: 'Lung', label: 'Lung' },
  { value: 'Brain', label: 'Brain' },
  { value: 'LymphNode', label: 'Lymph Node' },
];

const CARD_META: Record<
  CardId,
  {
    num: string;
    label: string;
    bg: string;
    accentText: string;
    question: string;
    hint: string;
  }
> = {
  patient: {
    num: '01',
    label: 'Patient & Biopsy',
    bg: '#FDE068',
    accentText: '#FDE068',
    question: 'Which patient sample & biopsy site?',
    hint: 'Pick a sample patient from the demo cohort or enter your own sample ID and biopsy site.',
  },
  genes: {
    num: '02',
    label: 'Mutated Genes',
    bg: '#EE4B36',
    accentText: '#EE4B36',
    question: 'Which genes are mutated?',
    hint: 'Click a gene pill to toggle mutated/normal, add new genes, or paste raw JSON.',
  },
  panel: {
    num: '03',
    label: 'Panel & Confidence',
    bg: '#F7B2E6',
    accentText: '#F7B2E6',
    question: 'Tested gene panel & confidence level?',
    hint: 'Review the sequenced genes included in the test and choose the target certainty level.',
  },
};

const SMOOTH_EASE = [0.16, 1, 0.3, 1] as const;
const CARD_SPRING = { type: 'spring', stiffness: 170, damping: 28, mass: 1.05 } as const;

function CardIllustration({ cardId }: { cardId: CardId }) {
  if (cardId === 'patient') {
    return (
      <svg
        viewBox="0 0 160 100"
        fill="none"
        className="h-24 w-auto text-[#111111]"
        aria-hidden="true"
      >
        {/* Minimalist specimen slide & biopsy marker */}
        <rect
          x="26"
          y="24"
          width="108"
          height="56"
          rx="10"
          stroke="currentColor"
          strokeWidth="2.4"
          transform="rotate(-5 80 52)"
        />
        <rect
          x="36"
          y="34"
          width="24"
          height="36"
          rx="4"
          stroke="currentColor"
          strokeWidth="2"
          transform="rotate(-5 80 52)"
        />
        <circle cx="96" cy="50" r="14" stroke="currentColor" strokeWidth="2.2" />
        <circle cx="96" cy="50" r="5" fill="currentColor" />
        {/* Editorial rays */}
        <path d="M18 22L10 16M24 12L21 4M140 20L148 14M144 34L153 33" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }

  if (cardId === 'genes') {
    return (
      <svg
        viewBox="0 0 160 100"
        fill="none"
        className="h-24 w-auto text-[#111111]"
        aria-hidden="true"
      >
        {/* Minimalist DNA helix / gene mutation nodes */}
        <path
          d="M28 32C48 32 54 68 80 68C106 68 112 32 132 32"
          stroke="currentColor"
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <path
          d="M28 68C48 68 54 32 80 32C106 32 112 68 132 68"
          stroke="currentColor"
          strokeWidth="2.5"
          strokeLinecap="round"
        />
        <path d="M44 40V60M62 42V58M80 35V65M98 42V58M116 40V60" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        <circle cx="80" cy="32" r="5" fill="currentColor" />
        <circle cx="80" cy="68" r="5" fill="currentColor" />
        <path d="M80 14V20M80 80V86M64 17L67 22M96 17L93 22" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  }

  return (
    <svg
      viewBox="0 0 160 100"
      fill="none"
      className="h-24 w-auto text-[#111111]"
      aria-hidden="true"
    >
      {/* Minimalist conformal precision target / calibration ring */}
      <circle cx="80" cy="50" r="34" stroke="currentColor" strokeWidth="2.4" />
      <circle cx="80" cy="50" r="20" stroke="currentColor" strokeWidth="2" strokeDasharray="5 4" />
      <circle cx="80" cy="50" r="6" fill="currentColor" />
      <path d="M80 10V18M80 82V90M40 50H48M112 50H120" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
      <path d="M116 18L122 12M123 26L131 24M44 18L38 12" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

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

export function TumorSampleSetup({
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
  hasResults,
  onViewResults,
}: TumorSampleSetupProps) {
  const [selectedCard, setSelectedCard] = useState<CardId | null>(null);
  const [inputMode, setInputMode] = useState<InputMode>('visual');
  const [newGene, setNewGene] = useState('');
  const [patientMenuOpen, setPatientMenuOpen] = useState(false);
  const patientMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!patientMenuOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (patientMenuRef.current && !patientMenuRef.current.contains(e.target as Node)) {
        setPatientMenuOpen(false);
      }
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setPatientMenuOpen(false);
    };
    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleKey);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleKey);
    };
  }, [patientMenuOpen]);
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

  const mutatedGenes = useMemo(
    () =>
      parsedMutations
        ? Object.entries(parsedMutations)
            .filter(([, v]) => v > 0)
            .map(([g]) => g)
        : [],
    [parsedMutations]
  );

  const totalEnteredGenes = parsedMutations ? Object.keys(parsedMutations).length : 0;

  const selectedDemoSummary = useMemo(() => {
    const found = demos.find((d) => d.sample_id === selectedDemoId);
    const id = (sampleId || selectedDemoId || '').toUpperCase();
    const raw = (found?.label || found?.description || '').toLowerCase();

    if (id.includes('LUAD') || raw.includes('lung adenocarcinoma')) {
      return `Lung cancer sample tested on a 50-gene panel, biopsied from ${observedSite} to trace its primary tissue origin.`;
    }
    if (id.includes('COAD') || raw.includes('colorectal') || raw.includes('colon')) {
      return `Colorectal cancer sample with key bowel-tumor genes, biopsied from ${observedSite}.`;
    }
    if (id.includes('BRCA') || raw.includes('breast')) {
      return `Breast cancer sample with hormone and DNA-repair markers, biopsied from ${observedSite}.`;
    }
    if (id.includes('LOW_COVERAGE') || id.includes('OOD') || raw.includes('low')) {
      return `Limited 5-gene test sample showing how certainty adapts when few genes are tested.`;
    }
    if (id.includes('SKCM') || raw.includes('melanoma')) {
      return `Skin melanoma sample with classic sun-damage mutations, biopsied from ${observedSite}.`;
    }
    if (found?.description) {
      return found.description;
    }
    return `Custom tumor sample biopsied from ${observedSite}.`;
  }, [demos, selectedDemoId, sampleId, observedSite]);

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

  const visibleCards: CardId[] = selectedCard
    ? [selectedCard]
    : ['patient', 'genes', 'panel'];

  const scrollToSample = () => {
    document
      .getElementById('tumor-sample-section')
      ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="mx-auto w-full max-w-[1320px] py-1">
      {/* Minimal Monochrome Hero */}
      {!selectedCard && (
        <section className="relative flex min-h-[calc(100vh-8rem)] flex-col items-center justify-center overflow-hidden">
          {/* Subtle radial monochrome glow */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_60%_45%_at_50%_50%,rgba(255,255,255,0.07),transparent_70%)]"
          />
          <h1 className="relative select-none bg-gradient-to-b from-white via-zinc-200 to-zinc-600 bg-clip-text text-center text-6xl font-semibold tracking-[-0.04em] text-transparent sm:text-8xl md:text-9xl">
            Genovaire
          </h1>

          <button
            type="button"
            onClick={scrollToSample}
            aria-label="Scroll to Tumor Sample setup"
            className="group absolute bottom-10 flex flex-col items-center gap-2 text-zinc-500 transition-colors hover:text-zinc-200 cursor-pointer"
          >
            <span className="h-8 w-px bg-gradient-to-b from-transparent via-zinc-600 to-zinc-400 transition-all group-hover:h-10 group-hover:to-white" />
            <svg
              className="h-4 w-4 transition-transform group-hover:translate-y-0.5"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M4 6l4 4 4-4" />
            </svg>
          </button>
        </section>
      )}

      <div id="tumor-sample-section" className="scroll-mt-24 space-y-5 pt-4">
      {/* Top Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-white/[0.12] pb-4">
        <div>
          <div className="text-[11px] font-semibold uppercase tracking-[0.18em] text-zinc-400">
            00 · Tumor Sample
          </div>
          <h1 className="mt-1 text-xl sm:text-2xl font-semibold tracking-tight text-white">
            {selectedCard
              ? CARD_META[selectedCard].question
              : 'Select a card to configure your sample'}
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {selectedCard && (
            <button
              type="button"
              onClick={() => setSelectedCard(null)}
              className="rounded-full bg-white px-4 py-2 text-xs font-semibold text-black hover:opacity-90 transition-opacity cursor-pointer"
            >
              ← All 3 Cards
            </button>
          )}

          <label className="cursor-pointer rounded-full bg-white px-4 py-2 text-xs font-semibold text-black hover:opacity-90 transition-opacity">
            Upload File
            <input
              type="file"
              accept=".json,.csv,.txt,.tsv"
              className="hidden"
              onChange={onFileUpload}
            />
          </label>

          {hasResults && (
            <button
              type="button"
              onClick={onViewResults}
              className="rounded-full border border-white/[0.18] bg-[#08080A] px-4 py-2 text-xs font-medium text-zinc-200 hover:text-white transition-colors cursor-pointer"
            >
              Back to Results
            </button>
          )}
        </div>
      </div>

      {/* Main Stage: 3 Cards Row <-> Active Card Left + Options Box Right */}
      <LayoutGroup>
        <div className="overflow-hidden border-y border-white/[0.12] py-5">
          <div className="relative flex flex-col lg:flex-row gap-6 items-start">
            <AnimatePresence mode="popLayout" initial={false}>
              {visibleCards.map((cardId) => {
                const isSelected = selectedCard === cardId;
                const meta = CARD_META[cardId];

                return (
                  <motion.div
                    key={cardId}
                    layout="position"
                    transition={{
                      layout: isSelected
                        ? { ...CARD_SPRING, delay: 0.08 }
                        : CARD_SPRING,
                    }}
                    className={`${isSelected ? 'z-20' : 'z-0'} ${
                      isSelected
                        ? `w-full lg:w-[424px] lg:shrink-0 ${selectedCard === 'panel' ? 'lg:order-2' : 'lg:order-1'}`
                        : 'w-full lg:flex-1'
                    }`}
                  >
                    <motion.div
                      initial={{ y: -440 }}
                      animate={{ y: 0 }}
                      exit={{
                        y: -440,
                        transition: { duration: 0.52, ease: [0.22, 1, 0.36, 1] },
                      }}
                      transition={{
                        y: { duration: 0.65, ease: SMOOTH_EASE },
                      }}
                      whileHover={
                        !isSelected
                          ? { y: -5, scale: 1.01, transition: { duration: 0.2, ease: SMOOTH_EASE } }
                          : undefined
                      }
                      whileTap={{ scale: 0.99 }}
                      onClick={() => setSelectedCard(isSelected ? null : cardId)}
                      style={{ backgroundColor: meta.bg }}
                      className="group relative flex h-[395px] w-full flex-col justify-between rounded-2xl p-6 text-[#111111] shadow-xl cursor-pointer select-none"
                    >
                  {/* Top Row */}
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.16em] text-black/75">
                      {meta.num} · {meta.label}
                    </span>
                    <span className="rounded-full border border-black/20 bg-black/10 px-3 py-1 font-mono-tech text-[11px] font-semibold text-black">
                      {cardId === 'patient' && observedSite}
                      {cardId === 'genes' && `${mutatedGenes.length}/${totalEnteredGenes}`}
                      {cardId === 'panel' && (sequencedList.length > 0 ? `${sequencedList.length}G` : '96G')}
                    </span>
                  </div>

                  {/* Centerpiece Line-Art Illustration */}
                  <div className="my-2 flex items-center justify-center transition-transform duration-300 group-hover:scale-[1.03]">
                    <div className="scale-90">
                      <CardIllustration cardId={cardId} />
                    </div>
                  </div>

                  {/* Headline + Concise Subtitle */}
                  <div className="space-y-2.5">
                    {cardId === 'patient' && (
                      <>
                        <h3
                          className={`font-bold tracking-tight text-black leading-[1.12] truncate ${
                            (sampleId || '').length > 18
                              ? 'text-[20px]'
                              : (sampleId || '').length > 14
                                ? 'text-[22px]'
                                : 'text-[26px]'
                          }`}
                        >
                          {sampleId || 'CUSTOM-SAMPLE'}
                        </h3>
                        <p className="text-[13px] leading-snug text-black/80 line-clamp-3">
                          {selectedDemoSummary}
                        </p>
                      </>
                    )}

                    {cardId === 'genes' && (
                      <>
                        <h3 className="text-[26px] font-bold tracking-tight text-black leading-[1.12]">
                          {mutatedGenes.length} Active{' '}
                          {mutatedGenes.length === 1 ? 'Mutation' : 'Mutations'}
                        </h3>
                        <div className="flex flex-wrap gap-1.5">
                          {mutatedGenes.length > 0 ? (
                            <>
                              {mutatedGenes.slice(0, 4).map((g) => (
                                <span
                                  key={g}
                                  className="rounded-full bg-black px-2.5 py-0.5 font-mono-tech text-[11px] font-semibold text-[#EE4B36]"
                                >
                                  {g}
                                </span>
                              ))}
                              {mutatedGenes.length > 4 && (
                                <span className="rounded-full border border-black/25 px-2.5 py-0.5 font-mono-tech text-[11px] font-semibold text-black">
                                  +{mutatedGenes.length - 4}
                                </span>
                              )}
                            </>
                          ) : (
                            <span className="text-[13px] text-black/75">
                              No active mutations selected
                            </span>
                          )}
                        </div>
                      </>
                    )}

                    {cardId === 'panel' && (
                      <>
                        <h3 className="text-[26px] font-bold tracking-tight text-black leading-[1.12]">
                          {alpha === 0.1 ? '90%' : '95%'} Confidence
                        </h3>
                        <p className="font-mono-tech text-[12px] leading-snug text-black/75 line-clamp-2">
                          {sequencedList.length > 0
                            ? `${sequencedList.slice(0, 5).join(' · ')}${sequencedList.length > 5 ? ` · +${sequencedList.length - 5}` : ''}`
                            : 'Full 96-gene reference panel'}
                        </p>
                      </>
                    )}
                  </div>

                  {/* Bottom Metric + Action */}
                  <div className="border-t border-black/15 pt-4">
                    <div className="flex items-baseline justify-between">
                      <div>
                        <div className="font-mono-tech text-2xl font-bold text-black">
                          {cardId === 'patient' && observedSite}
                          {cardId === 'genes' && totalEnteredGenes}
                          {cardId === 'panel' && (sequencedList.length > 0 ? sequencedList.length : 96)}
                        </div>
                        <div className="mt-0.5 text-xs font-medium text-black/70">
                          {cardId === 'patient' && 'Biopsy Site'}
                          {cardId === 'genes' && 'Genes Entered'}
                          {cardId === 'panel' && 'Tested Genes'}
                        </div>
                      </div>
                      <span
                        style={{ color: meta.accentText }}
                        className="rounded-full bg-black px-4 py-1.5 text-xs font-semibold transition-transform group-hover:translate-x-0.5"
                      >
                        {isSelected ? 'Close ×' : 'Edit →'}
                      </span>
                    </div>
                  </div>
                    </motion.div>
                  </motion.div>
                );
              })}
            </AnimatePresence>

          {/* Right-Side Options Panel (slides up from bottom cutoff; inner content cross-fades) */}
          <AnimatePresence mode="popLayout" initial={false}>
            {selectedCard && (
              <motion.section
                key="options-shell"
                layout="position"
                initial={{ y: 440 }}
                animate={{ y: 0 }}
                exit={{ y: 440, transition: { duration: 0.5, ease: [0.22, 1, 0.36, 1] } }}
                transition={{
                  layout: CARD_SPRING,
                  y: {
                    duration: 0.62,
                    ease: SMOOTH_EASE,
                    delay: selectedCard === 'patient' ? 0.22 : 0.44,
                  },
                }}
                style={{
                  backgroundColor:
                    selectedCard === 'patient'
                      ? '#EE4B36'
                      : selectedCard === 'genes'
                        ? '#F7B2E6'
                        : '#FDE068',
                }}
                className={`z-10 flex w-full lg:flex-1 min-h-[395px] lg:h-[395px] flex-col justify-between rounded-2xl p-6 text-[#111111] shadow-xl ${
                  selectedCard === 'panel' ? 'lg:order-1' : 'lg:order-2'
                }`}
              >
                <AnimatePresence mode="wait" initial={false}>
                  <motion.div
                    key={selectedCard}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -8 }}
                    transition={{ duration: 0.32, ease: SMOOTH_EASE }}
                    className="space-y-4"
                  >
                  {/* Panel Header */}
                  <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between border-b border-black/15 pb-3.5">
                    <div>
                      <div className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.16em] text-black/75">
                        {CARD_META[selectedCard].num} · {CARD_META[selectedCard].label}
                      </div>
                      <h2 className="mt-1 text-lg font-bold text-black">
                        {CARD_META[selectedCard].question}
                      </h2>
                      <p className="mt-0.5 text-xs text-black/75">
                        {CARD_META[selectedCard].hint}
                      </p>
                    </div>

                    {selectedCard === 'genes' && (
                      <SegmentedControl
                        items={INPUT_MODES}
                        value={inputMode}
                        onChange={setInputMode}
                        layoutId="card-input-mode"
                      />
                    )}
                  </div>

                  {/* Card 1 Options: Patient & Biopsy */}
                  {selectedCard === 'patient' && (
                    <div className="space-y-3.5">
                      {demos.length > 0 && (
                        <div ref={patientMenuRef} className="relative">
                          <label className="block text-xs font-semibold text-black/80 mb-1.5">
                            Sample Patient
                          </label>
                          {(() => {
                            const activeDemo = demos.find((d) => d.sample_id === selectedDemoId);
                            const activeLabel =
                              activeDemo?.label ||
                              activeDemo?.description ||
                              selectedDemoId ||
                              'Choose a sample patient...';
                            return (
                              <>
                                <button
                                  type="button"
                                  onClick={() => setPatientMenuOpen((o) => !o)}
                                  className="flex w-full items-center justify-between gap-3 rounded-xl border border-black/20 bg-black px-4 py-3 text-left transition-colors cursor-pointer"
                                >
                                  <div className="min-w-0 flex-1">
                                    <div className="truncate text-sm font-medium text-white">
                                      {activeLabel}
                                    </div>
                                    {activeDemo && (
                                      <div className="mt-0.5 flex items-center gap-2 font-mono-tech text-[11px] text-zinc-400">
                                        <span>{activeDemo.sample_id}</span>
                                        {activeDemo.observed_site && (
                                          <>
                                            <span>·</span>
                                            <span>{activeDemo.observed_site}</span>
                                          </>
                                        )}
                                      </div>
                                    )}
                                  </div>
                                  <ChevronDown
                                    className={`h-4 w-4 shrink-0 text-zinc-400 transition-transform duration-200 ${
                                      patientMenuOpen ? 'rotate-180 text-white' : ''
                                    }`}
                                  />
                                </button>

                                <AnimatePresence>
                                  {patientMenuOpen && (
                                    <motion.div
                                      initial={{ opacity: 0, y: -6, scale: 0.985 }}
                                      animate={{ opacity: 1, y: 0, scale: 1 }}
                                      exit={{ opacity: 0, y: -6, scale: 0.985 }}
                                      transition={{ duration: 0.18, ease: SMOOTH_EASE }}
                                      className="absolute left-0 right-0 z-40 mt-2 max-h-40 overflow-y-auto rounded-xl border border-white/[0.18] bg-[#0C0C0F] p-1.5 shadow-2xl"
                                    >
                                      {demos.map((d) => {
                                        const isCurrent = d.sample_id === selectedDemoId;
                                        return (
                                          <button
                                            key={d.sample_id}
                                            type="button"
                                            onClick={() => {
                                              onSelectDemo(d.sample_id);
                                              setPatientMenuOpen(false);
                                            }}
                                            className={`group flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2.5 text-left transition-colors cursor-pointer ${
                                              isCurrent
                                                ? 'bg-white/[0.08] text-white hover:bg-[#FDE068]/10 hover:text-[#FDE068]'
                                                : 'text-zinc-300 hover:bg-[#FDE068]/10 hover:text-[#FDE068]'
                                            }`}
                                          >
                                            <div className="min-w-0 flex-1">
                                              <div className="truncate text-sm font-medium">
                                                {d.label || d.description || d.sample_id}
                                              </div>
                                              <div className="mt-0.5 flex items-center gap-2 font-mono-tech text-[11px] text-zinc-400 group-hover:text-[#FDE068]/80">
                                                <span>{d.sample_id}</span>
                                                {d.observed_site && (
                                                  <>
                                                    <span>·</span>
                                                    <span>{d.observed_site}</span>
                                                  </>
                                                )}
                                              </div>
                                            </div>
                                            {isCurrent && (
                                              <Check className="h-4 w-4 shrink-0 text-[#FDE068]" />
                                            )}
                                          </button>
                                        );
                                      })}
                                    </motion.div>
                                  )}
                                </AnimatePresence>
                              </>
                            );
                          })()}
                        </div>
                      )}

                      <div>
                        <label className="block text-xs font-semibold text-black/80 mb-1.5">
                          Sample ID
                        </label>
                        <input
                          value={sampleId}
                          onChange={(e) => onSampleIdChange(e.target.value)}
                          className="w-full rounded-xl border border-black/20 bg-black px-4 py-2.5 font-mono-tech text-sm text-white focus:outline-none"
                        />
                      </div>

                      <div>
                        <label className="block text-xs font-semibold text-black/80 mb-1.5">
                          Biopsy Site
                        </label>
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                          {BIOPSY_SITES.map((site) => {
                            const active = observedSite === site.value;
                            return (
                              <button
                                key={site.value}
                                type="button"
                                onClick={() => onObservedSiteChange(site.value)}
                                className={`rounded-xl border px-3 py-2.5 text-xs font-semibold transition-all cursor-pointer ${
                                  active
                                    ? 'border-black bg-black text-[#EE4B36]'
                                    : 'border-black/20 bg-black/10 text-black hover:bg-black/15'
                                }`}
                              >
                                {site.label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Card 2 Options: Mutated Genes */}
                  {selectedCard === 'genes' && (
                    <div className="space-y-6">
                      {inputMode === 'visual' && parsedMutations ? (
                        <>
                          <div className="flex flex-wrap gap-2.5">
                            {Object.entries(parsedMutations).map(([gene, val]) => {
                              const active = val > 0;
                              return (
                                <div
                                  key={gene}
                                  className={`inline-flex items-center rounded-full border text-xs font-mono-tech transition-colors ${
                                    active
                                      ? 'border-black bg-black text-[#F7B2E6] font-semibold'
                                      : 'border-black/20 bg-black/10 text-black hover:bg-black/15'
                                  }`}
                                >
                                  <button
                                    type="button"
                                    onClick={() => toggleGene(gene)}
                                    className="px-4 py-1.5 cursor-pointer"
                                  >
                                    {gene}
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => removeGene(gene)}
                                    className={`pr-3 text-xs opacity-70 hover:opacity-100 cursor-pointer ${
                                      active ? 'text-[#F7B2E6]' : 'text-black'
                                    }`}
                                    aria-label={`Remove ${gene}`}
                                  >
                                    ×
                                  </button>
                                </div>
                              );
                            })}
                          </div>

                          <div className="flex gap-3">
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
                              className="flex-1 rounded-xl border border-black/20 bg-black px-4 py-3 font-mono-tech text-xs text-white placeholder:text-zinc-400 focus:outline-none"
                            />
                            <button
                              type="button"
                              onClick={addGene}
                              className="rounded-xl bg-black px-5 py-3 text-xs font-semibold text-[#F7B2E6] hover:opacity-90 transition-opacity cursor-pointer"
                            >
                              Add
                            </button>
                          </div>

                          <div className="border-t border-black/15 pt-4">
                            <div className="flex items-center justify-between mb-2.5">
                              <span className="text-xs font-semibold text-black/80">
                                Quick-Add Common Genes
                              </span>
                              <span className="font-mono-tech text-[11px] text-black/70">
                                {mutatedGenes.length} active · {totalEnteredGenes - mutatedGenes.length} normal
                              </span>
                            </div>
                            <div className="flex flex-wrap gap-2">
                              {[
                                'TP53',
                                'PIK3CA',
                                'APC',
                                'PTEN',
                                'NRAS',
                                'IDH1',
                                'ERBB2',
                                'CDKN2A',
                                'ALK',
                                'RET',
                                'MET',
                                'BRCA1',
                                'BRCA2',
                                'RB1',
                                'SMAD4',
                                'CTNNB1',
                              ].map(
                                (g) => {
                                  const exists = Object.prototype.hasOwnProperty.call(parsedMutations, g);
                                  const isMutated = exists && parsedMutations[g] > 0;
                                  return (
                                    <button
                                      key={g}
                                      type="button"
                                      onClick={() => {
                                        if (exists) {
                                          toggleGene(g);
                                        } else {
                                          const next = { ...parsedMutations, [g]: 1 };
                                          onMutationsTextChange(JSON.stringify(next, null, 2));
                                        }
                                      }}
                                      className={`rounded-full border px-3 py-1 font-mono-tech text-[11px] font-semibold transition-colors cursor-pointer ${
                                        isMutated
                                          ? 'border-black bg-black text-[#F7B2E6]'
                                          : 'border-black/20 bg-black/10 text-black hover:bg-black/15'
                                      }`}
                                    >
                                      {isMutated ? `✓ ${g}` : `+ ${g}`}
                                    </button>
                                  );
                                }
                              )}
                            </div>
                          </div>
                        </>
                      ) : (
                        <textarea
                          rows={7}
                          value={mutationsText}
                          onChange={(e) => onMutationsTextChange(e.target.value)}
                          className="w-full rounded-xl border border-black/20 bg-black p-4 font-mono-tech text-xs text-zinc-100 focus:outline-none"
                        />
                      )}
                    </div>
                  )}

                  {/* Card 3 Options: Tested Gene Panel & Confidence */}
                  {selectedCard === 'panel' && (
                    <div className="space-y-3">
                      <div className="rounded-xl border border-black/15 bg-black/5 p-3.5 space-y-2">
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-2.5">
                            <span className="text-xs font-semibold text-black">
                              Tested Gene Panel
                            </span>
                            <span className="rounded-full bg-black px-2.5 py-0.5 font-mono-tech text-[11px] font-semibold text-[#FDE068]">
                              {sequencedList.length > 0
                                ? `${sequencedList.length} genes`
                                : 'Full (96)'}
                            </span>
                          </div>
                          <button
                            type="button"
                            onClick={() => setPanelExpanded((v) => !v)}
                            className="text-xs font-semibold text-black/75 hover:text-black transition-colors cursor-pointer"
                          >
                            {panelExpanded ? 'Done' : 'Edit List'}
                          </button>
                        </div>

                        {panelExpanded ? (
                          <textarea
                            rows={2}
                            placeholder="Leave blank for full canonical panel"
                            value={sequencedText}
                            onChange={(e) => onSequencedTextChange(e.target.value)}
                            className="w-full rounded-lg border border-black/20 bg-black p-2.5 font-mono-tech text-xs text-zinc-200 placeholder:text-zinc-400 focus:outline-none"
                          />
                        ) : sequencedList.length > 0 ? (
                          <div className="max-h-[48px] overflow-y-auto font-mono-tech text-xs leading-relaxed text-black/80">
                            {sequencedList.join(' · ')}
                          </div>
                        ) : (
                          <div className="text-xs text-black/75">
                            All 96 reference genes included
                          </div>
                        )}
                      </div>

                      <div>
                        <label className="block text-xs font-semibold text-black/80 mb-1.5">
                          Confidence Level
                        </label>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                          {[
                            {
                              val: 0.1,
                              title: '90% Confidence',
                              desc: 'Tighter list of most likely cancer origins.',
                            },
                            {
                              val: 0.05,
                              title: '95% Confidence',
                              desc: 'Wider safety margin so fewer true origins are missed.',
                            },
                          ].map((opt) => {
                            const active = alpha === opt.val;
                            return (
                              <button
                                key={opt.val}
                                type="button"
                                onClick={() => onAlphaChange(opt.val)}
                                className={`rounded-xl border p-3 text-left transition-all cursor-pointer ${
                                  active
                                    ? 'border-black bg-black text-[#FDE068]'
                                    : 'border-black/20 bg-black/10 text-black hover:bg-black/15'
                                }`}
                              >
                                <div className="font-mono-tech text-sm font-bold">
                                  {opt.title}
                                </div>
                                <div
                                  className={`mt-1 text-xs ${
                                    active ? 'text-[#FDE068]/80' : 'text-black/75'
                                  }`}
                                >
                                  {opt.desc}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  )}
                  </motion.div>
                </AnimatePresence>
              </motion.section>
            )}
          </AnimatePresence>
          </div>
        </div>
      </LayoutGroup>

      {/* Bottom Centered Analyze CTA (when viewing all 3 cards) */}
      {!selectedCard && (
        <div className="flex flex-col items-center gap-2.5 pt-3">
          <button
            type="button"
            onClick={onRun}
            disabled={loading}
            className="rounded-full bg-white px-11 py-3 text-sm font-semibold text-black transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer"
          >
            {loading ? 'Analyzing Sample...' : 'Analyze Sample'}
          </button>
          {error && (
            <div className="rounded-xl border border-red-500/30 bg-red-500/[0.06] px-4 py-2.5 text-xs text-red-300">
              {error}
            </div>
          )}
        </div>
      )}
      </div>
    </div>
  );
}
