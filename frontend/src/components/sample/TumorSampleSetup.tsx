import { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, LayoutGroup, motion } from 'framer-motion';
import { Check, ChevronDown } from 'lucide-react';
import { DemoSingleBiopsy } from '../../api/client';
import { SegmentedControl } from '../ui/SegmentedControl';

interface TumorSampleSetupProps {
  theme: 'light' | 'dark';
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
  uploadStatus?: { type: 'success' | 'error'; text: string } | null;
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
    label: 'Sample & Biopsy',
    bg: '#34D399',
    accentText: '#34D399',
    question: 'Select sample ID & biopsy site',
    hint: 'Choose a cohort case or enter a custom tumor sample and metastatic site.',
  },
  genes: {
    num: '02',
    label: 'Mutated Genes',
    bg: '#A7F3D0',
    accentText: '#A7F3D0',
    question: 'Configure altered genes',
    hint: 'Toggle mutation status (mutated / wild-type), add genes, or paste JSON.',
  },
  panel: {
    num: '03',
    label: 'Panel & Coverage',
    bg: '#E4E4E7',
    accentText: '#E4E4E7',
    question: 'Set gene panel & target coverage',
    hint: 'Define the sequenced gene panel and conformal guarantee (1 − α).',
  },
};

const SMOOTH_EASE = [0.4, 0, 0.2, 1] as const;
const CARD_LAYOUT_TRANSITION = { duration: 0.65, ease: SMOOTH_EASE } as const;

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
  theme,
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
  uploadStatus,
  onRun,
  loading,
  error,
}: TumorSampleSetupProps) {
  const [selectedCard, setSelectedCard] = useState<CardId | null>(null);
  const [stage, setStage] = useState<
    'grid' | 'exit-others' | 'settle-card' | 'open' | 'exit-panel' | 'return-card' | 'return-others'
  >('grid');
  const stageTimersRef = useRef<number[]>([]);

  const clearStageTimers = () => {
    for (const id of stageTimersRef.current) window.clearTimeout(id);
    stageTimersRef.current = [];
  };

  useEffect(() => () => clearStageTimers(), []);

  const openCard = (cardId: CardId) => {
    clearStageTimers();
    setSelectedCard(cardId);
    setStage('exit-others');

    // Cards 1 & 3 stay in place while the other 2 cards and big panel cross simultaneously
    if (cardId === 'patient' || cardId === 'panel') {
      const t = window.setTimeout(() => {
        setStage('open');
      }, 750);
      stageTimersRef.current = [t];
      return;
    }

    // Middle card: wait for others to exit (750ms), glide left to settle (650ms), then raise panel
    const t1 = window.setTimeout(() => {
      setStage('settle-card');
    }, 750);
    const t2 = window.setTimeout(() => {
      setStage('open');
    }, 1400);
    stageTimersRef.current = [t1, t2];
  };

  const closeCard = () => {
    clearStageTimers();
    if (!selectedCard) return;

    // Cards 1 & 3: panel exits down while the other 2 cards return simultaneously
    if (selectedCard === 'patient' || selectedCard === 'panel') {
      if (stage === 'open' || stage === 'exit-others') {
        setStage('exit-panel');
        const t1 = window.setTimeout(() => {
          setSelectedCard(null);
          setStage('grid');
        }, 750);
        stageTimersRef.current = [t1];
      } else {
        setSelectedCard(null);
        setStage('grid');
      }
      return;
    }

    // Middle card: exit panel (750ms) → glide card back to center (650ms) → drop other 2 cards (750ms)
    if (stage === 'open') {
      setStage('exit-panel');
      const t1 = window.setTimeout(() => {
        setStage('return-card');
      }, 750);
      const t2 = window.setTimeout(() => {
        setStage('return-others');
      }, 1400);
      const t3 = window.setTimeout(() => {
        setSelectedCard(null);
        setStage('grid');
      }, 2150);
      stageTimersRef.current = [t1, t2, t3];
    } else if (stage === 'settle-card') {
      setStage('return-card');
      const t1 = window.setTimeout(() => {
        setStage('return-others');
      }, 650);
      const t2 = window.setTimeout(() => {
        setSelectedCard(null);
        setStage('grid');
      }, 1400);
      stageTimersRef.current = [t1, t2];
    } else if (stage === 'exit-others') {
      setStage('return-others');
      const t1 = window.setTimeout(() => {
        setSelectedCard(null);
        setStage('grid');
      }, 750);
      stageTimersRef.current = [t1];
    } else {
      setSelectedCard(null);
      setStage('grid');
    }
  };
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

  const heroSampleDisplay = useMemo(() => {
    const id = (sampleId || selectedDemoId || '').toUpperCase();
    const raw = (demos.find((d) => d.sample_id === selectedDemoId)?.label || '').toLowerCase();

    if (id.includes('LUAD') || raw.includes('lung adenocarcinoma')) {
      return { code: 'LUAD', unit: '50-gene', name: 'Lung adenocarcinoma' };
    }
    if (id.includes('COAD') || raw.includes('colorectal') || raw.includes('colon')) {
      return { code: 'COAD', unit: 'cohort', name: 'Colorectal adenocarcinoma' };
    }
    if (id.includes('BRCA') || raw.includes('breast')) {
      return { code: 'BRCA', unit: 'cohort', name: 'Breast carcinoma' };
    }
    if (id.includes('LOW_COVERAGE') || id.includes('OOD') || raw.includes('low')) {
      return { code: 'OOD', unit: '5-gene', name: 'Sparse low-coverage test' };
    }
    if (id.includes('SKCM') || raw.includes('melanoma')) {
      return { code: 'SKCM', unit: 'cohort', name: 'Cutaneous melanoma' };
    }
    const clean = (sampleId || 'CUSTOM').replace(/^DEMO_/i, '').replace(/[_-]+/g, ' ').trim();
    const shortCode = clean.split(/\s+/)[0]?.slice(0, 6).toUpperCase() || 'CUSTOM';
    return { code: shortCode, unit: 'sample', name: clean || 'Custom tumor biopsy' };
  }, [demos, sampleId, selectedDemoId]);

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

  const isEdgeCard = selectedCard === 'patient' || selectedCard === 'panel';
  const showAllCards =
    stage === 'grid' ||
    stage === 'exit-others' ||
    stage === 'return-others' ||
    (stage === 'exit-panel' && isEdgeCard);
  const visibleCards: CardId[] = showAllCards
    ? ['patient', 'genes', 'panel']
    : selectedCard
      ? [selectedCard]
      : [];
  const showOptionsColumn =
    Boolean(selectedCard) &&
    (stage === 'settle-card' || stage === 'open' || stage === 'exit-panel' || (stage === 'exit-others' && isEdgeCard));
  const showOptionsPanel =
    Boolean(selectedCard) &&
    (stage === 'open' || stage === 'exit-panel' || (stage === 'exit-others' && isEdgeCard));

  const isLight = theme === 'light';

  return (
    <div className="mx-auto w-full max-w-[1320px] py-1">
      <div id="tumor-sample-section" className="scroll-mt-24 space-y-5 pt-4">
        {/* Top Header */}
        <div
          className={`flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b pb-4 ${isLight ? 'border-black/[0.12]' : 'border-white/[0.12]'
            }`}
        >
          <div>
            <div
              className={`text-[11px] font-semibold uppercase tracking-[0.18em] ${isLight ? 'text-zinc-500' : 'text-zinc-400'
                }`}
            >
              00 · Tumor Sample
            </div>
            <h1
              className={`mt-1 text-xl sm:text-2xl font-semibold tracking-tight ${isLight ? 'text-[#111111]' : 'text-white'
                }`}
            >
              {selectedCard
                ? CARD_META[selectedCard].question
                : 'Select a card to configure your sample'}
            </h1>
            <p
              className={`mt-1 text-xs sm:text-sm ${isLight ? 'text-zinc-500' : 'text-zinc-400'
                }`}
            >
              A recommended setup is already loaded — click{' '}
              <span className={`font-semibold ${isLight ? 'text-zinc-800' : 'text-zinc-200'}`}>
                Analyze Sample
              </span>{' '}
              below to proceed right away, or open any card to customize.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {uploadStatus && (
              <span
                className={`rounded-full border px-3 py-1.5 font-mono-tech text-[11px] font-medium ${
                  uploadStatus.type === 'success'
                    ? isLight
                      ? 'border-emerald-600/30 bg-emerald-500/10 text-emerald-800'
                      : 'border-emerald-400/30 bg-emerald-500/15 text-emerald-300'
                    : isLight
                      ? 'border-red-600/30 bg-red-500/10 text-red-700'
                      : 'border-red-400/30 bg-red-500/15 text-red-300'
                }`}
              >
                {uploadStatus.text}
              </span>
            )}

            <label
              className={`cursor-pointer rounded-full px-4 py-2 text-xs font-semibold hover:opacity-90 transition-opacity ${isLight ? 'bg-[#111111] text-white' : 'bg-white text-black'
                }`}
            >
              Upload File
              <input
                type="file"
                accept=".json,.csv,.txt,.tsv"
                className="hidden"
                onChange={onFileUpload}
              />
            </label>
          </div>
        </div>

        {/* Main Stage: 3 Cards Row <-> Active Card Left + Options Box Right */}
        <LayoutGroup>
          <div
            className={`overflow-hidden border-y pt-5 pb-0 ${isLight ? 'border-black/[0.12]' : 'border-white/[0.12]'
              }`}
          >
            <div className="relative flex flex-col gap-6 items-start lg:grid lg:grid-cols-3">
              {visibleCards.map((cardId) => {
                const isSelected = selectedCard === cardId;
                const isInSideSlot =
                  isSelected && (stage === 'settle-card' || stage === 'open' || stage === 'exit-panel');
                const isExitingOther = stage === 'exit-others' && selectedCard !== cardId;
                const isReturningOther =
                  (stage === 'exit-panel' && isEdgeCard && selectedCard !== cardId) ||
                  (stage === 'return-others' && selectedCard !== cardId);
                const meta = CARD_META[cardId];
                const colClass =
                  cardId === 'patient'
                    ? 'lg:col-start-1'
                    : cardId === 'genes'
                      ? isInSideSlot
                        ? 'lg:col-start-1'
                        : 'lg:col-start-2'
                      : 'lg:col-start-3';

                return (
                  <motion.div
                    key={cardId}
                    layout="position"
                    transition={{ layout: CARD_LAYOUT_TRANSITION }}
                    className={`${isSelected ? 'z-20' : 'z-0'} w-full lg:row-start-1 ${colClass}`}
                  >
                    <motion.div
                      initial={isReturningOther ? { y: -364 } : { y: 0 }}
                      animate={{ y: isExitingOther ? -364 : 0 }}
                      transition={{
                        y: {
                          duration: 0.75,
                          ease: SMOOTH_EASE,
                        },
                      }}
                      whileHover={
                        stage === 'grid'
                          ? { y: -5, scale: 1.01, transition: { duration: 0.45, ease: SMOOTH_EASE } }
                          : undefined
                      }
                      whileTap={{ scale: 0.99 }}
                      onClick={() => {
                        if (stage === 'grid') openCard(cardId);
                        else if (isSelected && (stage === 'open' || stage === 'settle-card')) closeCard();
                      }}
                      style={{ backgroundColor: meta.bg }}
                      className="group relative flex h-[340px] w-full flex-col justify-between rounded-2xl p-6 text-[#111111] shadow-xl cursor-pointer select-none"
                    >
                      {/* Top Index */}
                      <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.18em] text-black/60">
                        {meta.num} · {meta.label}
                      </span>

                      {/* Center Summary */}
                      <div className="my-auto py-3">
                        <div className="flex h-[56px] items-baseline gap-2.5">
                          {cardId === 'patient' && (
                            <>
                              <span className="font-mono-tech text-[52px] font-bold leading-none tracking-[-0.04em] text-black">
                                {heroSampleDisplay.code}
                              </span>
                              <span className="text-[16px] font-semibold leading-none text-black/75 truncate">
                                {heroSampleDisplay.unit}
                              </span>
                            </>
                          )}
                          {cardId === 'genes' && (
                            <>
                              <span className="font-mono-tech text-[52px] font-bold leading-none tracking-[-0.04em] text-black">
                                {mutatedGenes.length}
                              </span>
                              <span className="text-[16px] font-semibold leading-none text-black/75">
                                {mutatedGenes.length === 1 ? 'mutation' : 'mutations'}
                              </span>
                            </>
                          )}
                          {cardId === 'panel' && (
                            <>
                              <span className="font-mono-tech text-[52px] font-bold leading-none tracking-[-0.04em] text-black">
                                {alpha === 0.1 ? '90%' : '95%'}
                              </span>
                              <span className="text-[16px] font-semibold leading-none text-black/75">
                                coverage
                              </span>
                            </>
                          )}
                        </div>

                        <div className="mt-3.5 min-h-[28px]">
                          {cardId === 'patient' && (
                            <p className="text-[14px] font-medium leading-[24px] text-black/75 line-clamp-2">
                              {heroSampleDisplay.name}
                            </p>
                          )}

                          {cardId === 'genes' && (
                            <div className="flex flex-wrap items-center gap-1.5">
                              {mutatedGenes.length > 0 ? (
                                <>
                                  {mutatedGenes.slice(0, 4).map((g) => (
                                    <span
                                      key={g}
                                      className="rounded-full bg-black px-2.5 py-0.5 font-mono-tech text-[11px] font-semibold text-[#A7F3D0]"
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
                                <span className="text-[14px] font-medium text-black/70">
                                  None selected
                                </span>
                              )}
                            </div>
                          )}

                          {cardId === 'panel' && (
                            <div className="flex flex-wrap items-center gap-1.5">
                              {sequencedList.length > 0 ? (
                                <>
                                  {sequencedList.slice(0, 4).map((g) => (
                                    <span
                                      key={g}
                                      className="rounded-full bg-black px-2.5 py-0.5 font-mono-tech text-[11px] font-semibold text-[#E4E4E7]"
                                    >
                                      {g}
                                    </span>
                                  ))}
                                  {sequencedList.length > 4 && (
                                    <span className="rounded-full border border-black/25 px-2.5 py-0.5 font-mono-tech text-[11px] font-semibold text-black">
                                      +{sequencedList.length - 4}
                                    </span>
                                  )}
                                </>
                              ) : (
                                <span className="text-[14px] font-medium text-black/70">
                                  Full 96-gene panel
                                </span>
                              )}
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Bottom Metadata + Action */}
                      <div className="flex items-center justify-between border-t border-black/15 pt-3.5">
                        <span className="text-xs font-semibold text-black/75">
                          {cardId === 'patient' && `Biopsy site: ${observedSite}`}
                          {cardId === 'genes' && `${totalEnteredGenes} genes profiled`}
                          {cardId === 'panel' && `${sequencedList.length > 0 ? sequencedList.length : 96} sequenced genes`}
                        </span>
                        <span
                          style={{ color: meta.accentText }}
                          className="inline-flex w-[72px] items-center justify-center rounded-full bg-black py-1.5 text-xs font-semibold transition-opacity group-hover:opacity-90"
                        >
                          {isSelected ? 'Close' : 'Edit'}
                        </span>
                      </div>
                    </motion.div>
                    </motion.div>
                );
              })}

              {/* Separate Column: empty spacer while middle card settles, then options panel rises cleanly */}
              {showOptionsColumn && selectedCard && !showOptionsPanel && (
                <div
                  className={`hidden lg:block lg:row-start-1 lg:col-span-2 min-h-[340px] ${
                    selectedCard === 'panel' ? 'lg:col-start-1' : 'lg:col-start-2'
                  }`}
                />
              )}

              {showOptionsPanel && selectedCard && (
                <motion.section
                  key={`options-${selectedCard}`}
                  initial={{ y: 364 }}
                  animate={{ y: stage === 'exit-panel' ? 364 : 0 }}
                  transition={{
                    y: {
                      duration: 0.75,
                      ease: SMOOTH_EASE,
                    },
                  }}
                  style={{
                    backgroundColor:
                      selectedCard === 'patient'
                        ? '#A7F3D0'
                        : selectedCard === 'genes'
                          ? '#E4E4E7'
                          : '#34D399',
                  }}
                  className={`z-10 flex w-full lg:row-start-1 lg:col-span-2 min-h-[340px] lg:h-[340px] flex-col rounded-2xl p-5 text-[#111111] shadow-xl ${
                    selectedCard === 'panel' ? 'lg:col-start-1' : 'lg:col-start-2'
                  }`}
                >
                  <div className="flex h-full min-h-0 flex-col gap-3">
                        {/* Panel Header */}
                        <div className="flex shrink-0 flex-col gap-2 sm:flex-row sm:items-start sm:justify-between border-b border-black/15 pb-3">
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
                          <div className="flex flex-1 flex-col justify-center gap-5">
                            <div className={`grid gap-3.5 ${demos.length > 0 ? 'sm:grid-cols-[1.45fr_1fr]' : 'grid-cols-1'}`}>
                              {demos.length > 0 && (
                                <div ref={patientMenuRef} className="relative">
                                  <label className="mb-1.5 block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-black/65">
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
                                          className="flex h-[44px] w-full items-center justify-between gap-3 rounded-xl border border-black/20 bg-black px-3.5 text-left transition-colors cursor-pointer"
                                        >
                                          <span className="min-w-0 flex-1 truncate text-sm font-medium text-white">
                                            {activeLabel}
                                          </span>
                                          <ChevronDown
                                            className={`h-4 w-4 shrink-0 text-zinc-400 transition-transform duration-200 ${patientMenuOpen ? 'rotate-180 text-white' : ''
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
                                              className="absolute left-0 right-0 z-40 mt-2 max-h-44 overflow-y-auto rounded-xl border border-white/[0.18] bg-[#0C0C0F] p-1.5 shadow-2xl"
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
                                                    className={`group flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left transition-colors cursor-pointer ${isCurrent
                                                        ? 'bg-white/[0.08] text-white hover:bg-[#34D399]/10 hover:text-[#34D399]'
                                                        : 'text-zinc-300 hover:bg-[#34D399]/10 hover:text-[#34D399]'
                                                      }`}
                                                  >
                                                    <div className="min-w-0 flex-1">
                                                      <div className="truncate text-sm font-medium">
                                                        {d.label || d.description || d.sample_id}
                                                      </div>
                                                      <div className="mt-0.5 flex items-center gap-2 font-mono-tech text-[11px] text-zinc-400 group-hover:text-[#34D399]/80">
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
                                                      <Check className="h-4 w-4 shrink-0 text-[#34D399]" />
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
                                <label className="mb-1.5 block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-black/65">
                                  Sample ID
                                </label>
                                <input
                                  value={sampleId}
                                  onChange={(e) => onSampleIdChange(e.target.value)}
                                  className="h-[44px] w-full rounded-xl border border-black/20 bg-black px-3.5 font-mono-tech text-xs font-medium text-white focus:outline-none"
                                />
                              </div>
                            </div>

                            <div>
                              <label className="mb-1.5 block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em] text-black/65">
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
                                      className={`h-[44px] rounded-xl border px-3 text-xs font-semibold transition-all cursor-pointer ${active
                                          ? 'border-black bg-black text-[#A7F3D0]'
                                          : 'border-black/15 bg-black/[0.06] text-black hover:bg-black/[0.12]'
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
                          <div className="min-h-0 flex-1 overflow-y-auto space-y-3.5 pr-1">
                            {inputMode === 'visual' && parsedMutations ? (
                              <>
                                <div className="flex flex-wrap gap-2.5">
                                  {Object.entries(parsedMutations).map(([gene, val]) => {
                                    const active = val > 0;
                                    return (
                                      <div
                                        key={gene}
                                        className={`inline-flex items-center rounded-full border text-xs font-mono-tech transition-colors ${active
                                            ? 'border-black bg-black text-[#E4E4E7] font-semibold'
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
                                          className={`pr-3 text-xs opacity-70 hover:opacity-100 cursor-pointer ${active ? 'text-[#E4E4E7]' : 'text-black'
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
                                    className="rounded-xl bg-black px-5 py-3 text-xs font-semibold text-[#E4E4E7] hover:opacity-90 transition-opacity cursor-pointer"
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
                                            className={`rounded-full border px-3 py-1 font-mono-tech text-[11px] font-semibold transition-colors cursor-pointer ${isMutated
                                                ? 'border-black bg-black text-[#E4E4E7]'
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
                          <div className="min-h-0 flex-1 overflow-y-auto space-y-3 pr-1">
                            <div className="rounded-xl border border-black/15 bg-black/5 p-3.5 space-y-2">
                              <div className="flex items-center justify-between">
                                <div className="flex items-center gap-2.5">
                                  <span className="text-xs font-semibold text-black">
                                    Tested Gene Panel
                                  </span>
                                  <span className="rounded-full bg-black px-2.5 py-0.5 font-mono-tech text-[11px] font-semibold text-[#34D399]">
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
                                    title: '90% Coverage (α = 0.10)',
                                    desc: 'Tighter prediction set of top primary sites.',
                                  },
                                  {
                                    val: 0.05,
                                    title: '95% Coverage (α = 0.05)',
                                    desc: 'Wider safety margin to reduce missed true origins.',
                                  },
                                ].map((opt) => {
                                  const active = alpha === opt.val;
                                  return (
                                    <button
                                      key={opt.val}
                                      type="button"
                                      onClick={() => onAlphaChange(opt.val)}
                                      className={`rounded-xl border p-3 text-left transition-all cursor-pointer ${active
                                          ? 'border-black bg-black text-[#34D399]'
                                          : 'border-black/20 bg-black/10 text-black hover:bg-black/15'
                                        }`}
                                    >
                                      <div className="font-mono-tech text-sm font-bold">
                                        {opt.title}
                                      </div>
                                      <div
                                        className={`mt-1 text-xs ${active ? 'text-[#34D399]/80' : 'text-black/75'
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
                  </div>
                </motion.section>
              )}
            </div>
          </div>
        </LayoutGroup>

        {/* Bottom Centered Analyze CTA */}
        <div className="flex flex-col items-center gap-2.5 pt-8">
          <button
            type="button"
            onClick={onRun}
            disabled={loading}
            className={`rounded-full px-11 py-3 text-sm font-semibold transition-opacity hover:opacity-90 disabled:opacity-50 cursor-pointer ${isLight ? 'bg-[#111111] text-white' : 'bg-white text-black'
              }`}
          >
            {loading ? 'Analyzing Sample...' : 'Analyze Sample'}
          </button>
          {error && (
            <div
              className={`rounded-xl border px-4 py-2.5 text-xs ${isLight
                  ? 'border-red-500/30 bg-red-50 text-red-700'
                  : 'border-red-500/30 bg-red-500/[0.06] text-red-300'
                }`}
            >
              {error}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
