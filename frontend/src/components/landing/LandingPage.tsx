import { useEffect, useRef, useState } from 'react';
import {
  animate,
  motion,
  useInView,
  useScroll,
  useSpring,
  useTransform,
  type MotionValue,
} from 'framer-motion';
import { ArrowRight } from 'lucide-react';
import { PeekingBunny } from './PeekingBunny';

interface LandingPageProps {
  theme: 'light' | 'dark';
  onStart: () => void;
}

const EASE = [0.16, 1, 0.3, 1] as const;

const METRICS = [
  {
    value: '95.3%',
    from: 0,
    to: 95.3,
    decimals: 1,
    suffix: '%',
    label: 'TCGA Multi-Omics Top-1',
    note: '9,875 primary tumors · RNA + SNV',
  },
  {
    value: '91.8–93.1%',
    from: 0,
    to: 91.8,
    toEnd: 93.1,
    decimals: 1,
    suffix: '%',
    label: 'Clinical RNA Panels',
    note: 'Compact 50–100 gene tests',
  },
  {
    value: '92.9%',
    from: 0,
    to: 92.9,
    decimals: 1,
    suffix: '%',
    label: 'TCGA Macro-F1',
    note: 'Balanced across all 33 cancers',
  },
  {
    value: '33',
    from: 0,
    to: 33,
    decimals: 0,
    suffix: '',
    label: 'Cancer Types Mapped',
    note: 'With Mondrian conformal sets',
  },
];

interface CountUpValueProps {
  from: number;
  to: number;
  toEnd?: number;
  decimals: number;
  suffix: string;
  formatCommas?: boolean;
  active: boolean;
  delay?: number;
}

function formatNumber(val: number, decimals: number, formatCommas?: boolean) {
  if (formatCommas) {
    return Math.round(val).toLocaleString('en-US');
  }
  return val.toFixed(decimals);
}

function CountUpValue({
  from,
  to,
  toEnd,
  decimals,
  suffix,
  formatCommas,
  active,
  delay = 0,
}: CountUpValueProps) {
  const [current, setCurrent] = useState(from);
  const [currentEnd, setCurrentEnd] = useState(from);

  useEffect(() => {
    if (!active) {
      setCurrent(from);
      if (toEnd !== undefined) setCurrentEnd(from);
      return;
    }

    const controls = [
      animate(from, to, {
        duration: 1.5,
        delay,
        ease: EASE,
        onUpdate: (latest) => setCurrent(latest),
      }),
    ];

    if (toEnd !== undefined) {
      controls.push(
        animate(from, toEnd, {
          duration: 1.5,
          delay,
          ease: EASE,
          onUpdate: (latest) => setCurrentEnd(latest),
        })
      );
    }

    return () => {
      controls.forEach((c) => c.stop());
    };
  }, [active, delay, from, to, toEnd]);

  if (toEnd !== undefined) {
    return (
      <>
        {formatNumber(current, decimals, formatCommas)}–{formatNumber(currentEnd, decimals, formatCommas)}
        {suffix}
      </>
    );
  }

  return (
    <>
      {formatNumber(current, decimals, formatCommas)}
      {suffix}
    </>
  );
}

const PROBLEM_LINES = [
  'When a tumor spreads before its primary site is found,',
  'doctors call it Cancer of Unknown Primary (CUP).',
  'Genovaire reads DNA and RNA signals to predict the',
  'true organ of origin, explains the key genes behind',
  'its call, and backs it with calibrated confidence.',
];

const WORKFLOW_STEPS = [
  {
    num: '01',
    title: 'Sample Setup',
    desc: 'Pick a real cohort biopsy or enter your own mutated genes, biopsy site, and target confidence level.',
  },
  {
    num: '02',
    title: 'Origin & Conformal Sets',
    desc: 'Rank likely primary tissues with calibrated prediction sets that guarantee coverage—even on rare cancers.',
  },
  {
    num: '03',
    title: 'Pathway & Driver XAI',
    desc: 'Inspect the exact mutated genes and biological pathways pushing the model toward each predicted organ.',
  },
  {
    num: '04',
    title: 'Clonal Evolution & 3D Map',
    desc: 'Trace tumor progression across mutations and inspect the predicted primary site on an interactive 3D body.',
  },
];

interface CinematicLineProps {
  children: React.ReactNode;
  progress: MotionValue<number>;
  range: [number, number];
  className?: string;
}

function CinematicLine({ children, progress, range, className }: CinematicLineProps) {
  const y = useTransform(progress, range, ['105%', '0%']);
  const opacity = useTransform(progress, range, [0, 1]);
  return (
    <motion.span style={{ y, opacity }} className={className}>
      {children}
    </motion.span>
  );
}

export function LandingPage({ theme, onStart }: LandingPageProps) {
  const isLight = theme === 'light';
  const problemRef = useRef<HTMLDivElement>(null);
  const metricsRef = useRef<HTMLElement>(null);
  const metricsInView = useInView(metricsRef, { once: false, amount: 0.35 });

  const { scrollYProgress: problemScroll } = useScroll({
    target: problemRef,
    offset: ['start start', 'end end'],
  });
  const problemProgress = useSpring(problemScroll, {
    stiffness: 42,
    damping: 22,
    mass: 1.1,
    restDelta: 0.001,
  });

  const scrollToIntro = () => {
    document
      .getElementById('landing-walkthrough')
      ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="w-full">
      {/* Full-bleed Glass DNA Hero */}
      <section className="relative -mt-[76px] flex min-h-[100svh] w-full flex-col items-center justify-center overflow-hidden">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 h-full w-full overflow-hidden"
        >
          <img
            src="/hero-dna-glass.jpg"
            alt=""
            className={`h-full w-full object-cover object-center transition-all duration-500 ${isLight
                ? 'invert contrast-110 brightness-[1.03] mix-blend-multiply opacity-85'
                : 'opacity-90'
              }`}
          />
        </div>

        <div
          aria-hidden="true"
          className={`pointer-events-none absolute inset-0 ${isLight
              ? 'bg-[radial-gradient(ellipse_78%_72%_at_50%_50%,transparent_48%,rgba(250,250,248,0.85)_88%,#FAFAF8_100%)]'
              : 'bg-[radial-gradient(ellipse_78%_72%_at_50%_50%,transparent_48%,rgba(0,0,0,0.82)_88%,#000000_100%)]'
            }`}
        />

        <div
          aria-hidden="true"
          className={`pointer-events-none absolute inset-x-0 bottom-0 h-32 bg-gradient-to-t to-transparent ${isLight
              ? 'from-[#FAFAF8] via-[#FAFAF8]/70'
              : 'from-black via-black/60'
            }`}
        />

        <div
          aria-hidden="true"
          className={`pointer-events-none absolute inset-0 ${isLight
              ? 'bg-[radial-gradient(ellipse_44%_22%_at_50%_50%,rgba(250,250,248,0.78),transparent_80%)]'
              : 'bg-[radial-gradient(ellipse_44%_22%_at_50%_50%,rgba(0,0,0,0.48),transparent_80%)]'
            }`}
        />

        <motion.h1
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: -12 }}
          transition={{ duration: 0.75, ease: EASE }}
          className={`font-wordmark relative z-10 select-none text-center text-[clamp(4.25rem,13vw,11.5rem)] font-bold leading-none lowercase tracking-[-0.055em] ${isLight
              ? 'text-[#111111] drop-shadow-[0_10px_48px_rgba(250,250,248,0.95)]'
              : 'text-[#ECEFE4] drop-shadow-[0_10px_48px_rgba(0,0,0,0.95)]'
            }`}
        >
          genovaire
        </motion.h1>

        <button
          type="button"
          onClick={scrollToIntro}
          aria-label="Scroll to explore Genovaire"
          className={`group absolute bottom-9 z-10 flex flex-col items-center cursor-pointer transition-all duration-300 hover:translate-y-0.5 ${isLight
              ? 'text-[#111111]/55 hover:text-[#111111]/90'
              : 'text-[#ECEFE4]/55 hover:text-[#ECEFE4]/90'
            }`}
        >
          <span className="flex flex-col items-center -space-y-1.5">
            <svg
              className="animate-scroll-chevron h-4 w-4"
              viewBox="0 0 64 40"
              fill="currentColor"
              aria-hidden="true"
            >
              <path d="M11 6C12.2 4.8 14.1 4.8 15.3 6L32 22.7L48.7 6C49.9 4.8 51.8 4.8 53 6L57.2 10.2C58.4 11.4 58.4 13.3 57.2 14.5L34.1 37.6C32.9 38.8 31.1 38.8 29.9 37.6L6.8 14.5C5.6 13.3 5.6 11.4 6.8 10.2L11 6Z" />
            </svg>
            <svg
              className="animate-scroll-chevron-delay h-4 w-4"
              viewBox="0 0 64 40"
              fill="currentColor"
              aria-hidden="true"
            >
              <path d="M11 6C12.2 4.8 14.1 4.8 15.3 6L32 22.7L48.7 6C49.9 4.8 51.8 4.8 53 6L57.2 10.2C58.4 11.4 58.4 13.3 57.2 14.5L34.1 37.6C32.9 38.8 31.1 38.8 29.9 37.6L6.8 14.5C5.6 13.3 5.6 11.4 6.8 10.2L11 6Z" />
            </svg>
          </span>
        </button>
      </section>

      {/* Editorial Walkthrough Content */}
      <div
        id="landing-walkthrough"
        className="mx-auto w-full max-w-[1420px] px-6 sm:px-10 pt-2"
      >
        {/* 01 · Overview */}
        <section
          id="section-problem"
          className={`border-t ${isLight ? 'border-black/[0.12]' : 'border-white/[0.12]'
            }`}
        >
          <div ref={problemRef} className="relative h-[220svh]">
            <div className="sticky top-0 flex h-[100svh] items-center">
              <div className="grid w-full grid-cols-1 gap-8 lg:grid-cols-12 lg:gap-10">
                <div className="lg:col-span-2 pt-3">
                  <div className="overflow-hidden py-0.5 pb-1">
                    <CinematicLine
                      progress={problemProgress}
                      range={[0.0, 0.14]}
                      className={`font-mono-tech inline-block border-b pb-1.5 text-[13px] sm:text-[14px] font-semibold uppercase tracking-[0.14em] ${isLight
                          ? 'border-black/55 text-[#111111]/85'
                          : 'border-white/55 text-[#ECEFE4]/85'
                        }`}
                    >
                      01 · The Problem
                    </CinematicLine>
                  </div>
                </div>
                <div className="lg:col-span-10">
                  <p
                    className={`font-wordmark text-[clamp(1.4rem,2.45vw,2.4rem)] font-semibold leading-[1.18] tracking-[-0.03em] ${isLight ? 'text-[#111111]' : 'text-[#ECEFE4]'
                      }`}
                  >
                    {PROBLEM_LINES.map((line, idx) => {
                      const slot = 0.14;
                      const enterStart = idx * slot;
                      const enterEnd = enterStart + slot;
                      return (
                        <span key={line} className="relative block overflow-hidden py-0.5">
                          <CinematicLine
                            progress={problemProgress}
                            range={[enterStart, enterEnd]}
                            className="block lg:whitespace-nowrap"
                          >
                            {line}
                          </CinematicLine>
                        </span>
                      );
                    })}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 02 · Verified Numbers */}
        <motion.section
          id="section-results"
          ref={metricsRef}
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: false, amount: 0.25 }}
          transition={{ duration: 0.65, ease: EASE }}
          className={`border-t py-20 sm:py-28 ${isLight ? 'border-black/[0.12]' : 'border-white/[0.12]'
            }`}
        >
          <div className="mb-12">
            <span
              className={`font-mono-tech inline-block border-b pb-1.5 text-[13px] sm:text-[14px] font-semibold uppercase tracking-[0.14em] ${isLight
                  ? 'border-black/55 text-[#111111]/85'
                  : 'border-white/55 text-[#ECEFE4]/85'
                }`}
            >
              02 · Verified Results
            </span>
          </div>
          <div className="grid grid-cols-1 gap-x-14 gap-y-14 sm:grid-cols-2">
            {METRICS.map((m, idx) => (
              <div
                key={m.label}
                className={`border-l pl-6 sm:pl-8 ${
                  isLight ? 'border-black/55' : 'border-white/55'
                }`}
              >
            <div
              className={`font-wordmark tabular-nums whitespace-nowrap text-[clamp(3.2rem,5.8vw,5.5rem)] font-bold leading-none tracking-[-0.04em] ${isLight ? 'text-[#111111]' : 'text-[#ECEFE4]'
                }`}
            >
              <CountUpValue
                from={m.from}
                to={m.to}
                toEnd={m.toEnd}
                decimals={m.decimals}
                suffix={m.suffix}
                active={metricsInView}
                delay={idx * 0.08}
              />
            </div>
            <div
              className={`mt-4 text-base sm:text-lg font-medium ${isLight ? 'text-[#111111]' : 'text-[#ECEFE4]'
                }`}
            >
              {m.label}
            </div>
            <div
              className={`font-mono-tech mt-1 text-[12px] ${isLight ? 'text-black/50' : 'text-white/50'
                }`}
            >
              {m.note}
            </div>
          </div>
            ))}
      </div>
    </motion.section>

        {/* 03 · How It Works */ }
  <motion.section
    id="section-inside"
    initial={{ opacity: 0, y: 20 }}
    whileInView={{ opacity: 1, y: 0 }}
    viewport={{ once: false, amount: 0.2 }}
    transition={{ duration: 0.65, ease: EASE }}
    className={`border-t py-20 sm:py-28 ${isLight ? 'border-black/[0.12]' : 'border-white/[0.12]'
      }`}
  >
    <div className="mb-12">
      <span
        className={`font-mono-tech inline-block border-b pb-1.5 text-[13px] sm:text-[14px] font-semibold uppercase tracking-[0.14em] ${isLight
            ? 'border-black/55 text-[#111111]/85'
            : 'border-white/55 text-[#ECEFE4]/85'
          }`}
      >
        03 · Inside Genovaire
      </span>
    </div>
    <div
      className={`divide-y border-y ${isLight
          ? 'divide-black/[0.1] border-black/[0.1]'
          : 'divide-white/[0.1] border-white/[0.1]'
        }`}
    >
      {WORKFLOW_STEPS.map((step) => (
        <div
          key={step.num}
          tabIndex={0}
          className="group relative grid min-h-[132px] sm:min-h-[160px] cursor-default grid-cols-1 items-center gap-4 py-10 sm:py-14 outline-none sm:grid-cols-12"
        >
          <span
            className={`font-mono-tech text-sm sm:text-base font-semibold transition-colors duration-300 sm:col-span-2 ${isLight
                ? 'text-[#111111]/45 group-hover:text-[#111111] group-focus-within:text-[#111111]'
                : 'text-[#ECEFE4]/45 group-hover:text-[#ECEFE4] group-focus-within:text-[#ECEFE4]'
              }`}
          >
            {step.num}
          </span>
          <div className="relative flex items-center sm:col-span-10 min-h-[4.2rem]">
            <h3
              className={`font-wordmark text-[clamp(2rem,4.4vw,4rem)] font-bold leading-[1.06] tracking-[-0.035em] transition-all duration-300 ease-out group-hover:-translate-y-4 group-hover:opacity-0 group-focus-within:-translate-y-4 group-focus-within:opacity-0 ${isLight ? 'text-[#111111]' : 'text-[#ECEFE4]'
                }`}
            >
              {step.title}
            </h3>
            <p
              className={`font-wordmark pointer-events-none absolute inset-x-0 text-[clamp(1.15rem,2vw,1.8rem)] font-medium leading-[1.32] tracking-[-0.02em] opacity-0 translate-y-4 transition-all duration-300 ease-out group-hover:translate-y-0 group-hover:opacity-100 group-focus-within:translate-y-0 group-focus-within:opacity-100 ${isLight ? 'text-[#111111]/85' : 'text-[#ECEFE4]/85'
                }`}
            >
              {step.desc}
            </p>
          </div>
        </div>
      ))}
    </div>
  </motion.section>

      </div >

      {/* Full-Bleed Editorial Footer */}
      <footer className="relative mt-20 w-full overflow-x-clip">
        {/* Smooth Horizon Arch + Integrated Peeking Bunny */}
        <div
          aria-hidden="true"
          className="relative -mb-px w-full pt-12 leading-none select-none sm:pt-16"
        >
          <svg
            viewBox="0 0 1440 160"
            preserveAspectRatio="none"
            className={`relative z-[5] block h-[76px] w-full sm:h-[104px] lg:h-[120px] ${
              isLight ? 'text-[#111111]' : 'text-[#ECEFE4]'
            }`}
          >
            <path
              fill="currentColor"
              d="M0,132 C260,84 480,58 720,58 C960,58 1180,84 1440,132 L1440,160 L0,160 Z"
            />
          </svg>

          {/* Interactive Peeking Bunny (tracks cursor, opens mouth, eats & spits it out) */}
          <PeekingBunny isLight={isLight} />
        </div>

        {/* High-Contrast Inverted Footer Body */}
        <div
          className={`relative z-[5] w-full pt-8 pb-16 sm:pt-10 sm:pb-20 ${
            isLight ? 'bg-[#111111] text-[#ECEFE4]' : 'bg-[#ECEFE4] text-[#111111]'
          }`}
        >
          <div className="mx-auto max-w-[1420px] px-6 sm:px-10">
            <div className="flex flex-col items-center text-center">
              <span className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.2em] opacity-65">
                Ready to begin
              </span>
              <h2 className="font-wordmark mt-3 text-4xl sm:text-6xl font-bold tracking-[-0.04em]">
                Run a sample now.
              </h2>
              <p className="mt-4 max-w-md text-sm sm:text-base opacity-70">
                Start by picking a patient biopsy or entering your own mutated genes.
              </p>
              <button
                type="button"
                onClick={onStart}
                className={`font-wordmark group mt-8 inline-flex items-center gap-2.5 rounded-full px-10 py-4 text-sm sm:text-base font-semibold tracking-[-0.01em] transition-all duration-200 hover:scale-[1.03] active:scale-[0.98] cursor-pointer ${
                  isLight
                    ? 'bg-[#ECEFE4] text-[#111111] hover:bg-white'
                    : 'bg-[#111111] text-[#ECEFE4] hover:bg-black/85'
                }`}
              >
                <span>Start</span>
                <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover:translate-x-1" />
              </button>
            </div>
          </div>
        </div>
      </footer>
    </div >
  );
}
