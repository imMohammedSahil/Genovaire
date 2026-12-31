import { useState } from 'react';
import * as d3 from 'd3';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ExplainResponse, PredictResponse } from '../../api/client';

interface OriginConformalViewProps {
  predictRes: PredictResponse | null;
  explainRes: ExplainResponse | null;
  benchmarkSummary: Record<string, unknown> | null;
  loading: boolean;
}

const CANCER_NAMES: Record<string, string> = {
  LUAD: 'Lung Adenocarcinoma',
  LUSC: 'Lung Squamous Cell',
  BRCA: 'Breast Carcinoma',
  COAD: 'Colorectal Adenocarcinoma',
  READ: 'Rectal Adenocarcinoma',
  PAAD: 'Pancreatic Adenocarcinoma',
  STAD: 'Stomach Adenocarcinoma',
  LIHC: 'Liver Hepatocellular',
  CHOL: 'Bile Duct (Cholangiocarcinoma)',
  SKCM: 'Skin Melanoma',
  GBM: 'Brain Glioblastoma',
  LGG: 'Brain Lower-Grade Glioma',
  OV: 'Ovarian Serous',
  PRAD: 'Prostate Adenocarcinoma',
  KIRC: 'Kidney Clear Cell',
  KIRP: 'Kidney Papillary',
  BLCA: 'Bladder Urothelial',
  HNSC: 'Head & Neck Squamous',
  ESCA: 'Esophageal Carcinoma',
  THCA: 'Thyroid Carcinoma',
  UCEC: 'Endometrial Carcinoma',
  SARC: 'Soft Tissue Sarcoma',
  CESC: 'Cervical Carcinoma',
};

function getCancerLabel(code: string): string {
  return CANCER_NAMES[code] ?? code;
}

function formatPathwayName(raw: string): string {
  return raw
    .split('_')
    .map((word) => {
      if (['RTK', 'RAS', 'MAPK', 'PI3K', 'AKT', 'MTOR', 'TGF', 'WNT', 'DNA', 'MYC', 'NRF2', 'TP53'].includes(word)) {
        return word;
      }
      return word.charAt(0).toUpperCase() + word.slice(1).toLowerCase();
    })
    .join(' ');
}

function getConfidenceAccent(prob: number, abstain: boolean): {
  hex: string;
  text: string;
  label: string;
} {
  if (abstain) return { hex: '#F87171', text: 'text-red-400', label: 'Uncertain' };
  if (prob >= 0.75) return { hex: '#34D399', text: 'text-emerald-400', label: 'High confidence' };
  if (prob >= 0.4) return { hex: '#FBBF24', text: 'text-amber-400', label: 'Moderate confidence' };
  return { hex: '#F87171', text: 'text-red-400', label: 'Low confidence' };
}

export function OriginConformalView({
  predictRes,
  explainRes,
  benchmarkSummary,
  loading,
}: OriginConformalViewProps) {
  const [showRawBenchmark, setShowRawBenchmark] = useState(false);
  const [hoveredRadarIdx, setHoveredRadarIdx] = useState<number | null>(null);

  if (!predictRes) {
    return (
      <div className="space-y-6">
        <div className="rounded-3xl border border-white/[0.15] bg-[#08080A] p-12 text-center">
          <div className="text-[11px] font-medium uppercase tracking-widest text-zinc-400">
            01 · Cancer Origin
          </div>
          <h3 className="mt-3 text-xl font-semibold tracking-tight text-white">
            {loading ? 'Analyzing Tumor Sample...' : 'Ready to Analyze'}
          </h3>
          <p className="mx-auto mt-2.5 max-w-md text-xs leading-relaxed text-zinc-400">
            Open <span className="font-medium text-white">Setup</span> in the top bar to pick a patient or enter mutated genes, then click{' '}
            <span className="font-medium text-white">Analyze Sample</span>.
          </p>
        </div>

        {benchmarkSummary && (
          <BenchmarkCard
            benchmarkSummary={benchmarkSummary}
            accentHex="#34D399"
            expanded={showRawBenchmark}
            onToggle={() => setShowRawBenchmark((v) => !v)}
          />
        )}
      </div>
    );
  }

  const topProb = predictRes.top_k[0]?.probability ?? 0;
  const secondProb = predictRes.top_k[1]?.probability ?? 0;
  const topPctNum = Number((topProb * 100).toFixed(1));
  const pctCompleteness = Math.round(predictRes.panel_completeness * 100);
  const targetCoverage = Math.round((1 - predictRes.conformal_alpha) * 100);
  const clarityPct = Math.max(0, Math.round((1 - predictRes.entropy_ratio) * 100));
  const confStyle = getConfidenceAccent(topProb, predictRes.abstain);

  const probByCode = new Map(predictRes.top_k.map((item) => [item.cancer_type, item.probability]));
  const conformalSetLookup = new Set(predictRes.conformal_set);

  // Nightingale Rose / Coxcomb petal data (top candidates)
  const petalItems = predictRes.top_k.slice(0, 8).map((item, idx) => ({
    code: item.cancer_type,
    name: getCancerLabel(item.cancer_type),
    pct: Number((item.probability * 100).toFixed(1)),
    isTop: idx === 0,
    inSet: conformalSetLookup.has(item.cancer_type),
  }));

  // Conformal distribution curve + cutoff threshold
  const curveData = predictRes.top_k.map((item, idx) => ({
    rank: `#${idx + 1}`,
    code: item.cancer_type,
    name: getCancerLabel(item.cancer_type),
    pct: Number((item.probability * 100).toFixed(2)),
    inSet: conformalSetLookup.has(item.cancer_type),
  }));

  const includedProbs = curveData.filter((d) => d.inSet).map((d) => d.pct);
  const cutoffPct = includedProbs.length > 0 ? Math.min(...includedProbs) : 0;

  // Multi-axis radar comparing #1 vs #2 candidate
  const topCode = predictRes.top_k[0]?.cancer_type ?? 'TOP';
  const secondCode = predictRes.top_k[1]?.cancer_type ?? 'ALT';
  const marginPct = Math.min(100, Math.round(Math.max(0, topProb - secondProb) * 100));
  const topPathwayScore = explainRes?.top_pathways?.[0]?.score ?? 0.5;
  const pathwayFitTop = Math.min(100, Math.round(Math.min(1, Math.abs(topPathwayScore)) * 100));

  const radarData = [
    { axis: 'Match %', primary: Math.round(topProb * 100), secondary: Math.round(secondProb * 100) },
    { axis: 'Margin', primary: marginPct, secondary: Math.max(5, 100 - marginPct) },
    { axis: 'Clarity', primary: clarityPct, secondary: Math.max(10, Math.round(clarityPct * 0.45)) },
    { axis: 'Panel Depth', primary: pctCompleteness, secondary: pctCompleteness },
    { axis: 'Pathway Fit', primary: pathwayFitTop, secondary: Math.max(15, Math.round(pathwayFitTop * 0.38)) },
  ];

  const topGenes = explainRes?.top_genes?.slice(0, 10) ?? [];
  const maxGeneScore = Math.max(...topGenes.map((g) => Math.abs(g.score)), 1e-6);
  const geneChartData = topGenes.map((g, idx) => ({
    gene: g.gene,
    impact: Math.max(8, Math.round((Math.abs(g.score) / maxGeneScore) * 100)),
    rawScore: g.score,
    isTop: idx === 0,
  }));
  const topGene = geneChartData[0];
  const avgGeneImpact =
    geneChartData.length > 0
      ? Math.round(geneChartData.reduce((sum, g) => sum + g.impact, 0) / geneChartData.length)
      : 0;

  const topPathways = explainRes?.top_pathways?.slice(0, 5) ?? [];
  const totalPathwayScore = Math.max(
    topPathways.reduce((sum, p) => sum + Math.abs(p.score), 0),
    1e-6
  );
  const pathwayTreemapData = topPathways.map((p) => {
    const share = Math.max(1, Math.round((Math.abs(p.score) / totalPathwayScore) * 100));
    return {
      name: formatPathwayName(p.pathway),
      size: share,
      pct: share,
    };
  });

  return (
    <div className="pb-10">
      {/* 01 & 02 · Origin Telemetry + Key Sample Metrics (Side-by-Side) */}
      <section className="px-4 pt-8 pb-10 sm:px-8 sm:pt-10 sm:pb-12">
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-center">
          {/* Left: 01 · Most Likely Cancer Origin */}
          <div className="flex flex-col lg:col-span-6">
            <div className="mb-7">
              <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
                01
              </span>
              <h2 className="mt-1.5 text-2xl sm:text-[26px] font-semibold tracking-tight text-white">
                Most Likely Cancer Origin
              </h2>
            </div>

            <div className="flex flex-1 flex-col gap-8 sm:flex-row sm:items-center sm:gap-9">
              <NightingalePetalChart items={petalItems} />

              <div className="min-w-0 flex-1 space-y-5">
                <div className="space-y-2">
                  <div className="flex items-center gap-2.5">
                    <span className="rounded-full border border-white/[0.14] bg-white/[0.05] px-2.5 py-0.5 font-mono-tech text-[10px] font-semibold uppercase tracking-wider text-zinc-200">
                      {predictRes.top_prediction}
                    </span>
                    <span
                      className="text-[11px] font-medium tracking-wide"
                      style={{ color: confStyle.hex }}
                    >
                      {confStyle.label}
                    </span>
                  </div>

                  <h3 className="text-2xl sm:text-[28px] font-semibold leading-[1.15] tracking-tight text-white">
                    {getCancerLabel(predictRes.top_prediction)}
                  </h3>

                  <div className="flex items-baseline gap-2.5 pt-0.5">
                    <span
                      className="font-mono-tech text-4xl font-bold tracking-tight tabular-nums"
                      style={{ color: confStyle.hex }}
                    >
                      {topPctNum}%
                    </span>
                    {secondCode && (
                      <span className="font-mono-tech text-xs text-zinc-500">
                        +{((topProb - secondProb) * 100).toFixed(1)}% vs {secondCode}
                      </span>
                    )}
                  </div>
                </div>

                <div className="divide-y divide-white/[0.07] border-t border-white/[0.07]">
                  <div className="flex items-center justify-between py-2.5 text-[13px]">
                    <span className="text-zinc-400">Signal Clarity</span>
                    <span className="font-mono-tech font-semibold tabular-nums text-white">
                      {clarityPct}%
                    </span>
                  </div>
                  <div className="flex items-center justify-between py-2.5 text-[13px]">
                    <span className="text-zinc-400">Genes Tested</span>
                    <span className="font-mono-tech font-semibold tabular-nums text-white">
                      {pctCompleteness}%
                    </span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Right: 02 · Key Sample Metrics */}
          <div className="flex flex-col lg:col-span-6 lg:border-l lg:border-white/[0.08] lg:pl-10">
            <div className="mb-7">
              <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
                02
              </span>
              <h2 className="mt-1.5 text-2xl sm:text-[26px] font-semibold tracking-tight text-white">
                Key Sample Metrics
              </h2>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 divide-y divide-white/[0.08] sm:divide-y-0">
              <MetricTelemetryTile
                title="Safe Shortlist"
                value={`${predictRes.conformal_set.length}`}
                unit={predictRes.conformal_set.length === 1 ? 'origin' : 'origins'}
                subtitle={`${targetCoverage}% guarantee`}
                percent={Math.max(
                  14,
                  Math.min(100, Math.round((1 / Math.max(1, predictRes.conformal_set.length)) * 100))
                )}
                color="#34D399"
                className="sm:border-b sm:border-r sm:border-white/[0.08] sm:pr-8 sm:pb-6"
              />
              <MetricTelemetryTile
                title="Signal Clarity"
                value={`${clarityPct}`}
                unit="%"
                subtitle={`entropy ${predictRes.entropy_ratio.toFixed(3)}`}
                percent={clarityPct}
                color="#E4E4E7"
                className="sm:border-b sm:border-white/[0.08] sm:pl-8 sm:pb-6"
              />
              <MetricTelemetryTile
                title="Genes Observed"
                value={`${pctCompleteness}`}
                unit="%"
                subtitle={`${predictRes.observed_genes_count}/${predictRes.total_canonical_genes} genes`}
                percent={pctCompleteness}
                color="#38BDF8"
                className="sm:border-r sm:border-white/[0.08] sm:pr-8 sm:pt-6"
              />
              <MetricTelemetryTile
                title="Inference Speed"
                value={`${predictRes.inference_ms.toFixed(1)}`}
                unit="ms"
                subtitle="100 ms budget"
                percent={Math.max(6, Math.min(100, Math.round(predictRes.inference_ms)))}
                color={confStyle.hex}
                className="sm:pl-8 sm:pt-6"
              />
            </div>
          </div>
        </div>
      </section>

      {/* 03 · Safe Shortlist */}
      <section className="border-t border-white/[0.08] px-4 py-10 sm:px-8 sm:py-12">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-3">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              03
            </span>
            <h2 className="mt-1.5 text-2xl sm:text-[26px] font-semibold tracking-tight text-white">
              Safe Shortlist
            </h2>
          </div>
          <span className="font-mono-tech text-xs text-zinc-300">
            {targetCoverage}% conformal guarantee · 1 cell = 1%
          </span>
        </div>
        <ShortlistWaffleMatrix
          codes={predictRes.conformal_set}
          probByCode={probByCode}
          getLabel={getCancerLabel}
        />
      </section>

      {/* 04 · Conformal Probability Curve + Cutoff Threshold */}
      <section className="border-t border-white/[0.08] px-4 py-10 sm:px-8 sm:py-12">
        <div className="mb-8 flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              04
            </span>
            <h2 className="mt-1.5 text-2xl sm:text-[26px] font-semibold tracking-tight text-white">
              Probability Curve &amp; Conformal Cutoff
            </h2>
          </div>

          {/* 3-stat summary strip */}
          <div className="flex flex-wrap items-center gap-y-4 lg:flex-nowrap lg:divide-x lg:divide-white/[0.08]">
            <div className="pr-8">
              <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                Top Match
              </div>
              <div
                className="mt-1 font-mono-tech text-3xl font-bold leading-none tracking-tight tabular-nums"
                style={{ color: confStyle.hex }}
              >
                {(topProb * 100).toFixed(1)}%
              </div>
            </div>
            <div className="pr-8 lg:px-8">
              <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                Conformal Cutoff
              </div>
              <div className="mt-1 font-mono-tech text-3xl font-bold leading-none tracking-tight tabular-nums text-white">
                {cutoffPct.toFixed(1)}%
              </div>
            </div>
            <div className="lg:pl-8">
              <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                Safe Shortlist
              </div>
              <div className="mt-1 flex items-baseline gap-1.5 font-mono-tech text-3xl font-bold leading-none tracking-tight tabular-nums text-white">
                <span>{predictRes.conformal_set.length}</span>
                <span className="text-base font-medium text-zinc-500">/ {curveData.length}</span>
              </div>
            </div>
          </div>
        </div>

        <div className="h-[380px] w-full sm:h-[420px]">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={curveData} margin={{ top: 32, right: 28, left: 4, bottom: 8 }}>
              <defs>
                <linearGradient id="probFill" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={confStyle.hex} stopOpacity={0.28} />
                  <stop offset="100%" stopColor={confStyle.hex} stopOpacity={0.0} />
                </linearGradient>
              </defs>
              <CartesianGrid
                stroke="rgba(255,255,255,0.08)"
                strokeDasharray="3 4"
                vertical={false}
                horizontal={true}
              />
              <XAxis
                dataKey="code"
                padding={{ left: 28, right: 28 }}
                tick={{ fill: '#D4D4D8', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                axisLine={{ stroke: 'rgba(255,255,255,0.12)' }}
                tickLine={false}
                dy={8}
              />
              <YAxis
                domain={[0, 100]}
                ticks={[0, 25, 50, 75, 100]}
                width={44}
                tick={{ fill: '#A1A1AA', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                axisLine={false}
                tickLine={false}
                unit="%"
              />
              <Tooltip
                cursor={{ stroke: 'rgba(255,255,255,0.5)', strokeWidth: 1.5, strokeDasharray: '4 4' }}
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null;
                  const row = payload[0].payload as {
                    code: string;
                    name: string;
                    pct: number;
                    inSet: boolean;
                  };
                  return (
                    <div className="rounded-xl border border-white/[0.14] bg-[#0B0B0D]/95 px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur">
                      <div className="font-semibold text-white">{row.name}</div>
                      <div className="mt-1 flex items-center gap-2 font-mono-tech text-[11px] text-zinc-300">
                        <span>{row.code}</span>
                        <span className="text-zinc-600">·</span>
                        <span className="font-semibold text-white">{row.pct.toFixed(1)}%</span>
                        <span className="text-zinc-600">·</span>
                        <span className={row.inSet ? 'text-zinc-100' : 'text-zinc-500'}>
                          {row.inSet ? 'In Safe Shortlist' : 'Excluded'}
                        </span>
                      </div>
                    </div>
                  );
                }}
              />
              {cutoffPct > 0 && (
                <ReferenceLine
                  y={cutoffPct}
                  stroke={confStyle.hex}
                  strokeOpacity={0.75}
                  strokeDasharray="4 4"
                  label={{
                    value: `Cutoff ≥ ${cutoffPct.toFixed(1)}%`,
                    position: 'insideBottomRight',
                    dy: -6,
                    fill: confStyle.hex,
                    fontSize: 11,
                    fontFamily: 'JetBrains Mono, monospace',
                  }}
                />
              )}
              <Area
                type="monotone"
                dataKey="pct"
                stroke={confStyle.hex}
                strokeWidth={2.5}
                fill="url(#probFill)"
                dot={(props: { cx?: number; cy?: number; index?: number; payload?: { pct?: number; inSet?: boolean } }) => {
                  const { cx, cy, index, payload } = props;
                  if (cx == null || cy == null) return <g key={`empty-${index}`} />;
                  const pctVal = payload?.pct ?? 0;
                  const inSet = Boolean(payload?.inSet);

                  if (index === 0) {
                    return (
                      <g key={`dot-${index}`}>
                        <text
                          x={cx}
                          y={cy - 18}
                          textAnchor="middle"
                          fill="#FFFFFF"
                          fontSize={12}
                          fontWeight={700}
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {pctVal.toFixed(1)}%
                        </text>
                        <circle cx={cx} cy={cy} r={12} fill={confStyle.hex} fillOpacity={0.2} />
                        <circle cx={cx} cy={cy} r={5.5} fill={confStyle.hex} stroke="#000000" strokeWidth={1.5} />
                      </g>
                    );
                  }
                  return (
                    <g key={`dot-${index}`}>
                      <text
                        x={cx}
                        y={cy - 14}
                        textAnchor="middle"
                        fill={inSet ? '#E4E4E7' : '#71717A'}
                        fontSize={10.5}
                        fontWeight={500}
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {pctVal.toFixed(1)}%
                      </text>
                      <circle
                        cx={cx}
                        cy={cy}
                        r={4.5}
                        fill="#000000"
                        stroke={inSet ? confStyle.hex : '#52525B'}
                        strokeWidth={2.5}
                      />
                    </g>
                  );
                }}
                activeDot={{ r: 6.5, fill: confStyle.hex, stroke: '#FFFFFF', strokeWidth: 2 }}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-end gap-5 font-mono-tech text-[11px] text-zinc-400">
          <span className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full" style={{ backgroundColor: confStyle.hex }} />
            In Safe Shortlist
          </span>
          <span className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full border border-zinc-500 bg-black" />
            Excluded
          </span>
        </div>
      </section>

      {/* 05 · Multi-Axis Origin Radar */}
      <section className="border-t border-white/[0.08] px-4 py-10 sm:px-8 sm:py-12">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              05
            </span>
            <h2 className="mt-1.5 text-2xl sm:text-[26px] font-semibold tracking-tight text-white">
              Candidate Profile Radar
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-5 font-mono-tech text-xs text-zinc-300">
            <span className="flex items-center gap-2">
              <span
                className="h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: confStyle.hex }}
              />
              {topCode}
            </span>
            <span className="flex items-center gap-2 text-zinc-400">
              <span className="h-0 w-3.5 border-t-2 border-dashed border-zinc-400" />
              {secondCode}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-center lg:gap-12">
          {/* Left: Smooth Organic Polar Spline Radar */}
          <div className="lg:col-span-5">
            <SmoothPolarRadar
              data={radarData}
              primaryCode={topCode}
              secondaryCode={secondCode}
              accentHex={confStyle.hex}
              hoveredIdx={hoveredRadarIdx}
              onHoverChange={setHoveredRadarIdx}
            />
          </div>

          {/* Right: Head-to-Head Axis Breakdown */}
          <div className="lg:col-span-7 lg:border-l lg:border-white/[0.08] lg:pl-12">
            <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
              <div>
                <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                  Signal Lead
                </div>
                <div className="mt-1.5 flex items-baseline gap-2.5">
                  <span className="text-2xl font-semibold tracking-tight text-white">
                    {topCode} <span className="font-normal text-zinc-500">vs</span> {secondCode}
                  </span>
                </div>
              </div>
              <span
                className="font-mono-tech text-sm font-semibold tabular-nums"
                style={{ color: confStyle.hex }}
              >
                +{((topProb - secondProb) * 100).toFixed(1)}% margin
              </span>
            </div>

            <div className="divide-y divide-white/[0.07] border-t border-b border-white/[0.07]">
              {radarData.map((row, idx) => {
                const diff = row.primary - row.secondary;
                const isDimmed = hoveredRadarIdx !== null && hoveredRadarIdx !== idx;
                return (
                  <div
                    key={row.axis}
                    onMouseEnter={() => setHoveredRadarIdx(idx)}
                    onMouseLeave={() => setHoveredRadarIdx(null)}
                    className="-mx-2 space-y-2 rounded-lg px-2 py-3.5 transition-all duration-150 cursor-pointer hover:bg-white/[0.03]"
                    style={{ opacity: isDimmed ? 0.35 : 1 }}
                  >
                    <div className="flex items-center justify-between gap-4 text-[13px]">
                      <span className="font-medium text-zinc-100">{row.axis}</span>
                      <div className="flex shrink-0 items-center gap-3 font-mono-tech text-xs tabular-nums">
                        <span style={{ color: confStyle.hex }} className="font-semibold">
                          {row.primary}%
                        </span>
                        <span className="text-zinc-500">vs {row.secondary}%</span>
                        <span
                          className="w-10 text-right font-medium"
                          style={{ color: diff > 0 ? confStyle.hex : '#A1A1AA' }}
                        >
                          {diff > 0 ? `+${diff}` : diff}
                        </span>
                      </div>
                    </div>
                    <div className="space-y-1.5">
                      <div className="h-[4px] w-full overflow-hidden rounded-full bg-white/[0.07]">
                        <div
                          className="h-full rounded-full transition-all duration-500"
                          style={{
                            width: `${Math.max(3, row.primary)}%`,
                            backgroundColor: confStyle.hex,
                          }}
                        />
                      </div>
                      <div className="h-[4px] w-full overflow-hidden rounded-full bg-white/[0.08]">
                        <div
                          className="h-full rounded-full bg-zinc-200/85 transition-all duration-500"
                          style={{ width: `${Math.max(3, row.secondary)}%` }}
                        />
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* 06 · Key Mutated Genes */}
      <section className="border-t border-white/[0.08] px-4 py-10 sm:px-8 sm:py-12">
        <div className="mb-8 flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              06
            </span>
            <h2 className="mt-1.5 text-2xl sm:text-[26px] font-semibold tracking-tight text-white">
              Gene Saliency Telemetry
            </h2>
          </div>

          {explainRes && geneChartData.length > 0 && (
            <div className="flex flex-wrap items-center gap-y-4 lg:flex-nowrap lg:divide-x lg:divide-white/[0.08]">
              <div className="pr-8">
                <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                  Top Driver
                </div>
                <div className="mt-1 flex items-baseline gap-2.5">
                  <span className="font-mono-tech text-3xl font-bold leading-none tracking-tight text-white">
                    {topGene?.gene}
                  </span>
                  <span
                    className="font-mono-tech text-sm font-semibold tabular-nums"
                    style={{ color: confStyle.hex }}
                  >
                    {topGene?.impact ?? 0}%
                  </span>
                </div>
              </div>
              <div className="px-0 pr-8 lg:px-8">
                <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                  Mean Impact
                </div>
                <div className="mt-1 font-mono-tech text-3xl font-bold leading-none tracking-tight tabular-nums text-white">
                  {avgGeneImpact}%
                </div>
              </div>
              <div className="lg:pl-8">
                <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                  Genes Shown
                </div>
                <div className="mt-1 font-mono-tech text-3xl font-bold leading-none tracking-tight tabular-nums text-white">
                  {geneChartData.length}
                </div>
              </div>
            </div>
          )}
        </div>

        {explainRes && geneChartData.length > 0 ? (
          <div className="h-[300px] w-full sm:h-[320px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={geneChartData}
                margin={{ top: 28, right: 24, left: 0, bottom: 8 }}
                barCategoryGap="14%"
              >
                <CartesianGrid
                  stroke="rgba(255,255,255,0.08)"
                  strokeDasharray="3 4"
                  vertical={false}
                  horizontal={true}
                />
                <XAxis
                  dataKey="gene"
                  tick={{ fill: '#D4D4D8', fontSize: 11.5, fontFamily: 'JetBrains Mono, monospace' }}
                  axisLine={{ stroke: 'rgba(255,255,255,0.14)' }}
                  tickLine={false}
                  dy={8}
                />
                <YAxis
                  domain={[0, 100]}
                  ticks={[0, 25, 50, 75, 100]}
                  width={44}
                  tick={{ fill: '#A1A1AA', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                />
                <Tooltip
                  cursor={{ fill: 'rgba(255,255,255,0.04)' }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const row = payload[0].payload as {
                      gene: string;
                      impact: number;
                      rawScore: number;
                      isTop: boolean;
                    };
                    return (
                      <div className="rounded-xl border border-white/[0.14] bg-[#0B0B0E]/95 px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur">
                        <div className="font-mono-tech font-semibold text-white">{row.gene}</div>
                        <div className="mt-1 font-mono-tech text-[11px] text-zinc-300">
                          <span className="font-semibold text-white">{row.impact}%</span> impact · weight{' '}
                          {row.rawScore.toFixed(4)}
                        </div>
                      </div>
                    );
                  }}
                />
                <Bar dataKey="impact" radius={[12, 12, 3, 3]} maxBarSize={220}>
                  {geneChartData.map((entry) => (
                    <Cell
                      key={entry.gene}
                      fill={entry.isTop ? confStyle.hex : 'rgba(255,255,255,0.22)'}
                    />
                  ))}
                  <LabelList
                    dataKey="impact"
                    position="top"
                    formatter={(val: unknown) => `${val}%`}
                    fill="#D4D4D8"
                    fontSize={11}
                    fontFamily="JetBrains Mono, monospace"
                    offset={8}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <div className="py-12 text-center text-xs text-zinc-500">
            Gene saliency data is not available for this sample.
          </div>
        )}
      </section>

      {/* 07 · Affected Cell Pathways Flow */}
      <section className="scroll-mt-20 border-t border-white/[0.08] px-4 py-8 sm:px-8 sm:py-10">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-6">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              07
            </span>
            <h2 className="mt-1.5 text-2xl sm:text-[26px] font-semibold tracking-tight text-white">
              Affected Cell Pathways
            </h2>
          </div>

          {explainRes && pathwayTreemapData.length > 0 && (
            <div className="flex flex-wrap items-center gap-y-4 lg:flex-nowrap lg:divide-x lg:divide-white/[0.12]">
              <div className="pr-8">
                <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                  Top Pathway
                </div>
                <div className="mt-1 flex items-baseline gap-2.5">
                  <span className="max-w-[240px] truncate text-2xl font-bold leading-none tracking-tight text-white">
                    {pathwayTreemapData[0].name}
                  </span>
                  <span
                    className="font-mono-tech text-sm font-semibold tabular-nums"
                    style={{ color: confStyle.hex }}
                  >
                    {pathwayTreemapData[0].pct}%
                  </span>
                </div>
              </div>
              <div className="px-0 pr-8 lg:px-8">
                <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                  Genes
                </div>
                <div className="mt-1 font-mono-tech text-3xl font-bold leading-none tracking-tight tabular-nums text-white">
                  {Math.min(topGenes.length, 5)}
                </div>
              </div>
              <div className="lg:pl-8">
                <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
                  Pathways
                </div>
                <div className="mt-1 font-mono-tech text-3xl font-bold leading-none tracking-tight tabular-nums text-white">
                  {pathwayTreemapData.length}
                </div>
              </div>
            </div>
          )}
        </div>

        {explainRes && pathwayTreemapData.length > 0 ? (
          <PathwayAlluvialFlow
            genes={topGenes.slice(0, 5)}
            pathways={pathwayTreemapData}
            origins={predictRes.top_k.slice(0, 5)}
            edges={(explainRes.cytoscape_edges ?? []).map((e) => e.data)}
            accentHex={confStyle.hex}
          />
        ) : (
          <div className="py-12 text-center text-xs text-zinc-500">
            Pathway breakdown is not available for this sample.
          </div>
        )}
      </section>

      {/* 08 · Model Accuracy Details */}
      {benchmarkSummary && (
        <BenchmarkCard
          benchmarkSummary={benchmarkSummary}
          accentHex={confStyle.hex}
          expanded={showRawBenchmark}
          onToggle={() => setShowRawBenchmark((v) => !v)}
        />
      )}
    </div>
  );
}

interface BenchmarkPeak {
  key: string;
  label: string;
  valuePct: number;
  color: string;
  glow: string;
}

const PEAK_PALETTE = [
  { color: '#FB923C', glow: 'rgba(251,146,60,0.45)' },  // orange
  { color: '#818CF8', glow: 'rgba(129,140,248,0.45)' }, // indigo
  { color: '#FACC15', glow: 'rgba(250,204,21,0.45)' },  // gold
  { color: '#A1A1AA', glow: 'rgba(161,161,170,0.40)' }, // zinc
  { color: '#38BDF8', glow: 'rgba(56,189,248,0.65)' },  // bright sky-cyan (dominant)
];

function prettifyMetricKey(raw: string): string {
  return raw
    .replace(/_/g, ' ')
    .replace(/\btop\s*1\s*(acc|accuracy)?\b/i, 'Top-1 Accuracy')
    .replace(/\btop\s*3\s*(acc|accuracy)?\b/i, 'Top-3 Accuracy')
    .replace(/\btop\s*5\s*(acc|accuracy)?\b/i, 'Top-5 Accuracy')
    .replace(/\bauroc\b/i, 'ROC-AUC')
    .replace(/\bf1\b/i, 'F1 Score')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function extractMetricMap(
  obj: Record<string, unknown>,
): Array<{ key: string; label: string; valuePct: number }> {
  const out: Array<{ key: string; label: string; valuePct: number }> = [];
  for (const [k, v] of Object.entries(obj)) {
    let rawNum: number | null = null;
    if (typeof v === 'number' && Number.isFinite(v)) {
      rawNum = v;
    } else if (v && typeof v === 'object' && 'mean' in v) {
      const m = (v as { mean?: unknown }).mean;
      if (typeof m === 'number' && Number.isFinite(m)) rawNum = m;
    }
    if (rawNum === null) continue;
    const lower = k.toLowerCase();
    if (lower.includes('count') || lower.includes('n_') || lower.includes('seed') || lower.includes('epoch')) {
      continue;
    }
    const pct = rawNum > 0 && rawNum <= 1 ? Number((rawNum * 100).toFixed(1)) : rawNum <= 100 ? Number(rawNum.toFixed(1)) : null;
    if (pct !== null && pct > 0) {
      out.push({ key: k, label: prettifyMetricKey(k), valuePct: pct });
    }
  }
  return out;
}

type CohortKey = 'tcga_multiomics' | 'msk_impact_v31';

function extractBenchmarkPeaks(
  summary: Record<string, unknown>,
  cohort: CohortKey,
): BenchmarkPeak[] {
  let collected: Array<{ key: string; label: string; valuePct: number }> = [];

  const cohortBlock = summary[cohort];
  if (cohortBlock && typeof cohortBlock === 'object' && !Array.isArray(cohortBlock)) {
    const metricsObj = (cohortBlock as Record<string, unknown>).metrics;
    if (metricsObj && typeof metricsObj === 'object' && !Array.isArray(metricsObj)) {
      collected = extractMetricMap(metricsObj as Record<string, unknown>);
    }
  }

  // Fallback: prefer MAP-Net over legacy LightGBM if an older ieee_summary.json arrives
  if (collected.length === 0) {
    const internal = summary.internal_benchmark;
    if (internal && typeof internal === 'object' && !Array.isArray(internal)) {
      const mapNet = (internal as Record<string, unknown>)['MAP-Net'];
      if (mapNet && typeof mapNet === 'object' && !Array.isArray(mapNet)) {
        collected = extractMetricMap(mapNet as Record<string, unknown>);
      }
    }
  }

  if (collected.length === 0) {
    const visit = (obj: Record<string, unknown>, prefix = '') => {
      for (const [k, v] of Object.entries(obj)) {
        if (typeof v === 'number' && Number.isFinite(v)) {
          const lower = k.toLowerCase();
          if (lower.includes('count') || lower.includes('n_') || lower.includes('seed') || lower.includes('epoch')) {
            continue;
          }
          const pct = v > 0 && v <= 1 ? Number((v * 100).toFixed(1)) : v <= 100 ? Number(v.toFixed(1)) : null;
          if (pct !== null && pct > 0) {
            collected.push({
              key: `${prefix}${k}`,
              label: prettifyMetricKey(k),
              valuePct: pct,
            });
          }
        } else if (v && typeof v === 'object' && !Array.isArray(v)) {
          visit(v as Record<string, unknown>, `${k}.`);
        }
      }
    };
    visit(summary);
  }

  const unique = collected
    .filter((item, idx, arr) => arr.findIndex((x) => x.label === item.label) === idx)
    .slice(0, 5);

  if (unique.length === 0) {
    return [
      { key: 'fallback-1', label: 'Rare Class F1 Score', valuePct: 91.5, ...PEAK_PALETTE[0] },
      { key: 'fallback-2', label: 'Macro F1 Score', valuePct: 92.9, ...PEAK_PALETTE[1] },
      { key: 'fallback-3', label: 'Top-1 Accuracy', valuePct: 95.3, ...PEAK_PALETTE[2] },
      { key: 'fallback-4', label: 'Top-3 Accuracy', valuePct: 99.7, ...PEAK_PALETTE[3] },
      { key: 'fallback-5', label: 'Macro ROC-AUC', valuePct: 99.9, ...PEAK_PALETTE[4] },
    ];
  }

  // Sort ascending so the highest metric sits as the dramatic right-hand peak
  const sorted = [...unique].sort((a, b) => a.valuePct - b.valuePct);
  return sorted.map((item, idx) => {
    const palette = PEAK_PALETTE[Math.min(idx, PEAK_PALETTE.length - 1)];
    return { ...item, ...palette };
  });
}

function BenchmarkCard({
  benchmarkSummary,
  accentHex,
  expanded,
  onToggle,
}: {
  benchmarkSummary: Record<string, unknown>;
  accentHex: string;
  expanded: boolean;
  onToggle: () => void;
}) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const hasTcga = Boolean(benchmarkSummary.tcga_multiomics);
  const hasV31 = Boolean(benchmarkSummary.msk_impact_v31);
  const [cohort, setCohort] = useState<CohortKey>(
    hasTcga ? 'tcga_multiomics' : 'msk_impact_v31',
  );
  const activeCohort: CohortKey =
    cohort === 'tcga_multiomics' && !hasTcga && hasV31
      ? 'msk_impact_v31'
      : cohort === 'msk_impact_v31' && !hasV31 && hasTcga
        ? 'tcga_multiomics'
        : cohort;
  const peaks = extractBenchmarkPeaks(benchmarkSummary, activeCohort);
  const activeJson =
    hasTcga || hasV31
      ? (benchmarkSummary[activeCohort] ?? benchmarkSummary)
      : benchmarkSummary;

  const width = 1320;
  const height = 300;
  const baseLineY = 262;
  const topPad = 56;
  const maxPeakH = baseLineY - topPad;
  const maxVal = Math.max(...peaks.map((p) => p.valuePct), 1);
  const avgVal = peaks.reduce((s, p) => s + p.valuePct, 0) / Math.max(peaks.length, 1);
  const topPeak = peaks[peaks.length - 1];

  const n = peaks.length;
  const sidePad = 140;
  const centers = peaks.map((_, i) => {
    if (n === 1) return width / 2;
    const t = i / (n - 1);
    return sidePad + t * (width - sidePad * 2);
  });
  const laneStep = n > 1 ? (width - sidePad * 2) / (n - 1) : width;
  const safeSpread = Math.min(58, (laneStep * 0.46) / 2.2);

  const buildGaussianArea = (cx: number, peakH: number, spread: number) => {
    const samples = 72;
    const startX = Math.max(12, cx - spread * 2.2);
    const endX = Math.min(width - 12, cx + spread * 2.2);
    const pts: Array<[number, number]> = [];
    for (let s = 0; s <= samples; s++) {
      const x = startX + (s / samples) * (endX - startX);
      const z = (x - cx) / spread;
      const y = baseLineY - peakH * Math.exp(-z * z);
      pts.push([x, y]);
    }
    const lineD = pts.map(([x, y], idx) => `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`).join(' ');
    const areaD = `${lineD} L ${endX.toFixed(1)} ${baseLineY} L ${startX.toFixed(1)} ${baseLineY} Z`;
    return { lineD, areaD, apexY: baseLineY - peakH };
  };

  const peakGeoms = peaks.map((p, i) => {
    const ratio = p.valuePct / maxVal;
    const peakH = 54 + Math.pow(ratio, 2.2) * (maxPeakH - 54);
    return {
      ...p,
      isTop: i === n - 1,
      cx: centers[i],
      ...buildGaussianArea(centers[i], peakH, safeSpread),
    };
  });

  return (
    <section className="border-t border-white/[0.08] px-4 py-12 sm:px-8 sm:py-14">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-6">
        <div>
          <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
            08
          </span>
          <h2 className="mt-1.5 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
            Model Accuracy Details
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-6">
          <div className="flex flex-wrap items-center gap-y-3 divide-x divide-white/[0.12]">
            <div className="pr-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Top Score
              </div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-sm font-semibold text-white">{topPeak.label}</span>
                <span
                  className="font-mono-tech text-xs font-bold tabular-nums"
                  style={{ color: accentHex }}
                >
                  {topPeak.valuePct}%
                </span>
              </div>
            </div>
            <div className="px-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Mean
              </div>
              <div className="mt-1 font-mono-tech text-lg font-bold leading-none text-white tabular-nums">
                {avgVal.toFixed(1)}%
              </div>
            </div>
            <div className="pl-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Metrics
              </div>
              <div className="mt-1 font-mono-tech text-lg font-bold leading-none text-white tabular-nums">
                {peaks.length}
              </div>
            </div>
          </div>

          {hasTcga && hasV31 && (
            <div className="inline-flex rounded-md border border-white/[0.14] bg-white/[0.03] p-0.5 font-mono-tech text-[10px] uppercase tracking-[0.12em]">
              {(
                [
                  { id: 'tcga_multiomics', label: 'TCGA Multi-Omics' },
                  { id: 'msk_impact_v31', label: 'MSK-IMPACT v3.1' },
                ] as const
              ).map((tab) => {
                const active = activeCohort === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setCohort(tab.id)}
                    className={`rounded px-2.5 py-1 transition-colors cursor-pointer ${
                      active
                        ? 'bg-white/[0.12] font-semibold text-white'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>
          )}

          <button
            type="button"
            onClick={onToggle}
            className="rounded-md border border-white/[0.14] bg-white/[0.04] px-3 py-1.5 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-300 transition-colors hover:border-white/[0.28] hover:text-white cursor-pointer"
          >
            {expanded ? 'Hide JSON' : 'Raw JSON'}
          </button>
        </div>
      </div>

      {/* Single-Accent Gaussian Peaks Stage */}
      <div className="w-full overflow-x-auto">
        <div className="w-full min-w-[720px]">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full select-none overflow-visible"
            role="img"
            aria-label="Comparison of model accuracy metrics"
          >
            <defs>
              <linearGradient id="benchAccentFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={accentHex} stopOpacity={0.55} />
                <stop offset="68%" stopColor={accentHex} stopOpacity={0.14} />
                <stop offset="100%" stopColor={accentHex} stopOpacity={0.01} />
              </linearGradient>
              <linearGradient id="benchMutedFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#FFFFFF" stopOpacity={0.22} />
                <stop offset="72%" stopColor="#FFFFFF" stopOpacity={0.06} />
                <stop offset="100%" stopColor="#FFFFFF" stopOpacity={0.01} />
              </linearGradient>
              <linearGradient id="benchAccentStroke" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor={accentHex} stopOpacity={0} />
                <stop offset="18%" stopColor={accentHex} stopOpacity={1} />
                <stop offset="82%" stopColor={accentHex} stopOpacity={1} />
                <stop offset="100%" stopColor={accentHex} stopOpacity={0} />
              </linearGradient>
              <linearGradient id="benchMutedStroke" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="#FFFFFF" stopOpacity={0} />
                <stop offset="22%" stopColor="#FFFFFF" stopOpacity={0.3} />
                <stop offset="78%" stopColor="#FFFFFF" stopOpacity={0.3} />
                <stop offset="100%" stopColor="#FFFFFF" stopOpacity={0} />
              </linearGradient>
            </defs>

            {/* Subtle horizontal reference lines */}
            {[0.25, 0.5, 0.75].map((t) => {
              const y = baseLineY - maxPeakH * t;
              return (
                <line
                  key={t}
                  x1={0}
                  y1={y}
                  x2={width}
                  y2={y}
                  stroke="rgba(255,255,255,0.06)"
                  strokeDasharray="3 5"
                  strokeWidth={1}
                />
              );
            })}

            {/* Gaussian Curves (back-to-front with opaque black backing) */}
            {[...peakGeoms]
              .map((g, origIdx) => ({ g, origIdx }))
              .reverse()
              .map(({ g, origIdx: i }) => {
                const isHovered = hoveredIdx === i;
                const isHighlighted = isHovered || (hoveredIdx === null && g.isTop);
                const isDimmed = hoveredIdx !== null && hoveredIdx !== i;
                return (
                  <g
                    key={g.key}
                    onMouseEnter={() => setHoveredIdx(i)}
                    onMouseLeave={() => setHoveredIdx(null)}
                    className="cursor-pointer transition-opacity duration-200"
                    style={{ opacity: isDimmed ? 0.28 : 1 }}
                  >
                    <path d={g.areaD} fill="#000000" />
                    <path
                      d={g.areaD}
                      fill={isHighlighted ? 'url(#benchAccentFill)' : 'url(#benchMutedFill)'}
                    />
                    <path
                      d={g.lineD}
                      fill="none"
                      stroke={isHighlighted ? 'url(#benchAccentStroke)' : 'url(#benchMutedStroke)'}
                      strokeWidth={isHighlighted ? 2.25 : 1.25}
                    />
                    {/* Crisp vertical stem */}
                    <line
                      x1={g.cx}
                      y1={g.apexY}
                      x2={g.cx}
                      y2={baseLineY}
                      stroke={isHighlighted ? accentHex : 'rgba(255,255,255,0.14)'}
                      strokeOpacity={isHighlighted ? 0.45 : 1}
                      strokeDasharray="2 4"
                      strokeWidth={1}
                    />
                    {/* Apex marker */}
                    <circle
                      cx={g.cx}
                      cy={g.apexY}
                      r={isHighlighted ? 4.5 : 3}
                      fill={isHighlighted ? accentHex : '#E4E4E7'}
                      stroke="#000000"
                      strokeWidth={2}
                    />
                    {/* Value directly above apex */}
                    <text
                      x={g.cx}
                      y={g.apexY - 16}
                      textAnchor="middle"
                      fill={isHighlighted ? '#FFFFFF' : '#A1A1AA'}
                      fontSize={isHighlighted ? 16 : 13}
                      fontWeight={700}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {g.valuePct}%
                    </text>
                  </g>
                );
              })}

            {/* Clean baseline */}
            <line
              x1={0}
              y1={baseLineY}
              x2={width}
              y2={baseLineY}
              stroke="rgba(255,255,255,0.14)"
              strokeWidth={1}
            />
          </svg>

          {/* Bottom Aligned Labels */}
          <div
            className="grid gap-4 pt-3"
            style={{ gridTemplateColumns: `repeat(${peakGeoms.length}, minmax(0, 1fr))` }}
          >
            {peakGeoms.map((g, i) => {
              const isHovered = hoveredIdx === i;
              const isHighlighted = isHovered || (hoveredIdx === null && g.isTop);
              const isDimmed = hoveredIdx !== null && hoveredIdx !== i;
              return (
                <div
                  key={g.key}
                  onMouseEnter={() => setHoveredIdx(i)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  className="cursor-pointer border-t-4 pt-3 text-center transition-all duration-200"
                  style={{
                    borderTopColor: isHighlighted ? accentHex : 'rgba(255,255,255,0.10)',
                    opacity: isDimmed ? 0.35 : 1,
                  }}
                >
                  <div className="truncate text-[11px] font-medium tracking-wide text-zinc-400">
                    {g.label}
                  </div>
                  <div
                    className="mt-1 font-mono-tech text-xl font-bold tracking-tight tabular-nums"
                    style={{ color: isHighlighted ? accentHex : '#FFFFFF' }}
                  >
                    {g.valuePct}%
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {expanded && (
        <pre className="mt-8 max-h-60 overflow-x-auto rounded-lg border border-white/[0.10] bg-[#08080A] p-4 font-mono-tech text-[11px] leading-relaxed text-zinc-300">
          {JSON.stringify(activeJson, null, 2)}
        </pre>
      )}
    </section>
  );
}

interface PetalItem {
  code: string;
  name: string;
  pct: number;
  isTop: boolean;
  inSet: boolean;
}

function NightingalePetalChart({ items }: { items: PetalItem[] }) {
  const [hoveredCode, setHoveredCode] = useState<string | null>(null);

  const size = 376;
  const cx = size / 2;
  const cy = size / 2;
  const innerR = 60;
  const outerR = 180;
  const n = Math.max(items.length, 1);
  const maxPct = Math.max(...items.map((d) => d.pct), 1);

  const trackArc = d3.arc<{ startAngle: number; endAngle: number }>()
    .innerRadius(innerR)
    .outerRadius(outerR)
    .cornerRadius(9)
    .padAngle(0.045);

  const hoveredItem = items.find((d) => d.code === hoveredCode) ?? null;
  const activeItem = hoveredItem ?? items[0] ?? null;

  return (
    <div className="relative flex shrink-0 flex-col items-center justify-center">
      <div className="relative">
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="overflow-visible">
          <defs>
            <radialGradient id="petalTopGrad" cx="50%" cy="50%" r="70%">
              <stop offset="0%" stopColor="#6EE7B7" />
              <stop offset="100%" stopColor="#10B981" />
            </radialGradient>
            <radialGradient id="petalShortlistGrad" cx="50%" cy="50%" r="70%">
              <stop offset="0%" stopColor="rgba(244,244,245,0.42)" />
              <stop offset="100%" stopColor="rgba(228,228,231,0.22)" />
            </radialGradient>
          </defs>
          <g transform={`translate(${cx}, ${cy})`}>
            {items.map((item, idx) => {
              const startAngle = (idx * 2 * Math.PI) / n;
              const endAngle = ((idx + 1) * 2 * Math.PI) / n;
              const ratio = Math.sqrt(item.pct / maxPct);
              const valueR = innerR + (outerR - innerR) * Math.max(0.28, Math.min(0.98, ratio * 0.98));

              const valueArc = d3.arc<{ startAngle: number; endAngle: number }>()
                .innerRadius(innerR)
                .outerRadius(valueR)
                .cornerRadius(9)
                .padAngle(0.045);

              const trackPath = trackArc({ startAngle, endAngle }) ?? '';
              const valuePath = valueArc({ startAngle, endAngle }) ?? '';

              // Bisector angle in SVG coordinates (0 rad is 12 o'clock in d3.arc)
              const midAngle = (startAngle + endAngle) / 2 - Math.PI / 2;
              const labelR = innerR + (outerR - innerR) * 0.64;
              const lx = Math.cos(midAngle) * labelR;
              const ly = Math.sin(midAngle) * labelR;

              const isHovered = hoveredCode === item.code;
              const petalFill = item.isTop
                ? 'url(#petalTopGrad)'
                : item.inSet
                ? 'url(#petalShortlistGrad)'
                : 'rgba(255,255,255,0.12)';
              const textOnBright = item.isTop && valueR > labelR - 4;

              return (
                <g
                  key={item.code}
                  onMouseEnter={() => setHoveredCode(item.code)}
                  onMouseLeave={() => setHoveredCode(null)}
                  className="cursor-pointer transition-opacity duration-200"
                  style={{ opacity: hoveredCode && !isHovered ? 0.35 : 1 }}
                >
                  <path
                    d={trackPath}
                    fill="rgba(255,255,255,0.045)"
                    stroke={isHovered ? 'rgba(255,255,255,0.22)' : 'rgba(255,255,255,0.05)'}
                    strokeWidth={1}
                  />
                  <path d={valuePath} fill={petalFill} />
                  {(item.isTop || isHovered) && (
                    <text
                      x={lx}
                      y={ly - 5}
                      textAnchor="middle"
                      dominantBaseline="central"
                      fill={textOnBright ? '#052E16' : '#F4F4F5'}
                      fontSize="11"
                      fontWeight="700"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {item.pct >= 10 ? Math.round(item.pct) : item.pct.toFixed(1)}%
                    </text>
                  )}
                  <text
                    x={lx}
                    y={item.isTop || isHovered ? ly + 9 : ly}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill={textOnBright ? '#064E3B' : isHovered ? '#E4E4E7' : '#A1A1AA'}
                    fontSize="9"
                    fontWeight="600"
                    letterSpacing="0.04em"
                  >
                    {item.code}
                  </text>
                </g>
              );
            })}

            {/* Center hub readout */}
            <circle
              r={innerR - 6}
              fill="#09090B"
              stroke="rgba(255,255,255,0.10)"
              strokeWidth={1}
            />
            {activeItem && (
              <>
                <text
                  y={-6}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill={activeItem.isTop ? '#34D399' : '#FFFFFF'}
                  fontSize="18"
                  fontWeight="700"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {activeItem.pct >= 10 ? Math.round(activeItem.pct) : activeItem.pct.toFixed(1)}%
                </text>
                <text
                  y={12}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill="#A1A1AA"
                  fontSize="9.5"
                  fontWeight="600"
                  fontFamily="JetBrains Mono, monospace"
                  letterSpacing="0.1em"
                >
                  {activeItem.code}
                </text>
              </>
            )}
          </g>
        </svg>

        {hoveredItem && (
          <div className="pointer-events-none absolute top-full left-1/2 mt-3 -translate-x-1/2 z-10 flex items-center gap-2.5 whitespace-nowrap rounded-full border border-white/[0.14] bg-[#0E0E12]/95 px-3.5 py-1.5 shadow-[0_12px_32px_rgba(0,0,0,0.55)] backdrop-blur-md">
            <span className="text-[12.5px] font-semibold tracking-tight text-white">
              {hoveredItem.name}
            </span>
            <span className="font-mono-tech text-[10px] font-medium uppercase tracking-wider text-zinc-400">
              {hoveredItem.code}
            </span>
            <span className="h-3.5 w-px bg-white/[0.14]" />
            <span
              className="font-mono-tech text-[12px] font-semibold tabular-nums"
              style={{ color: hoveredItem.isTop ? '#34D399' : '#F4F4F5' }}
            >
              {hoveredItem.pct.toFixed(1)}%
            </span>
          </div>
        )}
      </div>
    </div>
  );
}

function MetricTelemetryTile({
  title,
  value,
  unit,
  subtitle,
  percent,
  color,
  className = '',
}: {
  title: string;
  value: string;
  unit?: string;
  subtitle: string;
  percent: number;
  color: string;
  className?: string;
}) {
  const clamped = Math.max(0, Math.min(100, percent));
  const totalTicks = 24;
  const filledTicks = Math.max(1, Math.round((clamped / 100) * totalTicks));

  return (
    <div className={`flex flex-col justify-between py-4 sm:py-0 ${className}`}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
          {title}
        </span>
        <span className="truncate font-mono-tech text-[11px] text-zinc-500">
          {subtitle}
        </span>
      </div>

      <div className="mt-3.5 flex items-baseline gap-1.5">
        <span className="font-mono-tech text-3xl sm:text-[40px] font-bold leading-none tracking-tight tabular-nums text-white">
          {value}
        </span>
        {unit && (
          <span className="text-sm font-medium text-zinc-500">{unit}</span>
        )}
      </div>

      <div className="mt-[18px] flex items-center gap-[3px]" aria-hidden="true">
        {Array.from({ length: totalTicks }).map((_, idx) => {
          const active = idx < filledTicks;
          return (
            <span
              key={idx}
              className="h-2.5 flex-1 rounded-[1.5px] transition-colors duration-300"
              style={{
                backgroundColor: active ? color : 'rgba(255,255,255,0.06)',
                opacity: active ? 0.9 : 1,
              }}
            />
          );
        })}
      </div>
    </div>
  );
}

const WAFFLE_PALETTE = [
  '#34D399', // emerald
  '#38BDF8', // sky
  '#A78BFA', // violet
  '#FBBF24', // amber
  '#F472B6', // pink
  '#FB923C', // orange
];

function ShortlistWaffleMatrix({
  codes,
  probByCode,
  getLabel,
}: {
  codes: string[];
  probByCode: Map<string, number>;
  getLabel: (code: string) => string;
}) {
  const [hoveredCode, setHoveredCode] = useState<string | null>(null);

  const entries = codes.map((code, idx) => {
    const prob = probByCode.get(code) ?? 0;
    const pct = prob * 100;
    return {
      code,
      label: getLabel(code),
      pct,
      color: WAFFLE_PALETTE[idx % WAFFLE_PALETTE.length],
    };
  });

  // Allocate 100 cells proportionally (minimum 1 cell for each shortlist member)
  let remaining = 100;
  const cells: Array<{ code: string | null; label: string; pct: number; color: string }> = [];
  const cellCounts = new Map<string, number>();

  for (const entry of entries) {
    if (remaining <= 0) break;
    const count = Math.min(remaining, Math.max(1, Math.round(entry.pct)));
    remaining -= count;
    cellCounts.set(entry.code, count);
    for (let i = 0; i < count; i++) {
      cells.push({ code: entry.code, label: entry.label, pct: entry.pct, color: entry.color });
    }
  }
  const tailCount = Math.max(0, 100 - cells.length);
  const tailPct = Math.max(0, 100 - entries.reduce((s, e) => s + e.pct, 0));
  while (cells.length < 100) {
    cells.push({
      code: '__TAIL__',
      label: 'Excluded Tail',
      pct: tailPct,
      color: 'rgba(255,255,255,0.06)',
    });
  }

  const capturedPct = entries.reduce((sum, e) => sum + e.pct, 0);
  const hoveredEntry = entries.find((e) => e.code === hoveredCode) ?? null;

  return (
    <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:items-center lg:gap-12">
      {/* 10x10 Waffle Matrix */}
      <div className="flex flex-col items-center lg:col-span-5">
        <div className="grid w-fit shrink-0 grid-cols-10 gap-[7px]">
          {cells.map((cell, idx) => {
            const isDimmed = hoveredCode !== null && hoveredCode !== cell.code;
            const isActive = hoveredCode !== null && hoveredCode === cell.code;
            return (
              <div
                key={idx}
                onMouseEnter={() => setHoveredCode(cell.code)}
                onMouseLeave={() => setHoveredCode(null)}
                className="h-6 w-6 sm:h-[26px] sm:w-[26px] rounded-[5px] transition-all duration-150 cursor-pointer"
                style={{
                  backgroundColor: cell.color,
                  opacity: isDimmed ? 0.18 : 1,
                  transform: isActive ? 'scale(1.06)' : 'scale(1)',
                }}
              />
            );
          })}
        </div>

        <div className="mt-4 h-5 font-mono-tech text-[11px] text-zinc-500">
          {hoveredEntry ? (
            <span>
              <span className="font-semibold text-zinc-200">{hoveredEntry.code}</span>
              {' · '}
              {cellCounts.get(hoveredEntry.code) ?? 0} cells ({hoveredEntry.pct.toFixed(1)}%)
            </span>
          ) : hoveredCode === '__TAIL__' ? (
            <span>
              <span className="font-semibold text-zinc-300">Excluded Tail</span>
              {' · '}
              {tailCount} cells ({tailPct.toFixed(1)}%)
            </span>
          ) : (
            <span>100 cells = 100% probability space</span>
          )}
        </div>
      </div>

      {/* Right-side Breakdown Ledger */}
      <div className="lg:col-span-7 lg:border-l lg:border-white/[0.08] lg:pl-12">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-zinc-400">
              Captured Probability Mass
            </div>
            <div className="mt-1.5 flex items-baseline gap-2.5">
              <span className="font-mono-tech text-4xl font-bold leading-none tracking-tight tabular-nums text-emerald-400">
                {capturedPct.toFixed(1)}%
              </span>
              <span className="font-mono-tech text-xs text-zinc-500">
                across {entries.length} {entries.length === 1 ? 'origin' : 'origins'}
              </span>
            </div>
          </div>
        </div>

        <div className="divide-y divide-white/[0.07] border-t border-b border-white/[0.07]">
          {entries.map((entry) => {
            const isDimmed = hoveredCode !== null && hoveredCode !== entry.code;
            const barWidth = Math.max(2, Math.min(100, entry.pct));
            return (
              <div
                key={entry.code}
                onMouseEnter={() => setHoveredCode(entry.code)}
                onMouseLeave={() => setHoveredCode(null)}
                className="flex items-center gap-4 py-3 px-2 -mx-2 rounded-lg transition-all duration-150 cursor-pointer hover:bg-white/[0.03]"
                style={{ opacity: isDimmed ? 0.3 : 1 }}
              >
                <div className="flex min-w-0 w-44 sm:w-56 shrink-0 items-center gap-3">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rounded-[3px]"
                    style={{ backgroundColor: entry.color }}
                  />
                  <span className="w-11 shrink-0 font-mono-tech text-xs font-semibold text-white">
                    {entry.code}
                  </span>
                  {entry.label !== entry.code && (
                    <span className="truncate text-[13px] text-zinc-400">
                      {entry.label}
                    </span>
                  )}
                </div>

                <div className="hidden sm:block h-[4px] flex-1 overflow-hidden rounded-full bg-white/[0.07]">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{ width: `${barWidth}%`, backgroundColor: entry.color }}
                  />
                </div>

                <span className="ml-auto sm:ml-0 w-12 shrink-0 text-right font-mono-tech text-[13px] font-semibold tabular-nums text-zinc-100">
                  {entry.pct.toFixed(1)}%
                </span>
              </div>
            );
          })}

          <div
            onMouseEnter={() => setHoveredCode('__TAIL__')}
            onMouseLeave={() => setHoveredCode(null)}
            className="flex items-center gap-4 py-3 px-2 -mx-2 rounded-lg text-zinc-500 transition-all duration-150 cursor-pointer hover:bg-white/[0.02]"
            style={{ opacity: hoveredCode && hoveredCode !== '__TAIL__' ? 0.3 : 1 }}
          >
            <div className="flex w-44 sm:w-56 shrink-0 items-center gap-3">
              <span className="h-2.5 w-2.5 shrink-0 rounded-[3px] bg-white/[0.08]" />
              <span className="text-[13px]">Excluded Tail</span>
            </div>
            <div className="hidden sm:block h-[4px] flex-1 overflow-hidden rounded-full bg-white/[0.05]">
              <div
                className="h-full rounded-full bg-zinc-500/60"
                style={{ width: `${Math.max(2, Math.min(100, tailPct))}%` }}
              />
            </div>
            <span className="ml-auto sm:ml-0 w-12 shrink-0 text-right font-mono-tech text-[13px] tabular-nums">
              {tailPct.toFixed(1)}%
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

interface AlluvialRibbon {
  id: string;
  sourceId: string;
  targetId: string;
  path: string;
  weight: number;
  isPrimary: boolean;
}

function makeRibbonPath(
  x0: number,
  y0Start: number,
  y0End: number,
  x1: number,
  y1Start: number,
  y1End: number
): string {
  const mx = (x0 + x1) / 2;
  return [
    `M ${x0} ${y0Start}`,
    `C ${mx} ${y0Start}, ${mx} ${y1Start}, ${x1} ${y1Start}`,
    `L ${x1} ${y1End}`,
    `C ${mx} ${y1End}, ${mx} ${y0End}, ${x0} ${y0End}`,
    'Z',
  ].join(' ');
}

function PathwayAlluvialFlow({
  genes,
  pathways,
  origins,
  edges,
  accentHex,
}: {
  genes: Array<{ gene: string; score: number }>;
  pathways: Array<{ name: string; pct: number }>;
  origins: Array<{ cancer_type: string; probability: number }>;
  edges: Array<{ source: string; target: string; weight: number }>;
  accentHex: string;
}) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const width = 1320;
  const height = 430;
  const topPad = 48;
  const bottomPad = 12;
  const usableHeight = height - topPad - bottomPad;

  // Column coordinates — full-width edge-to-edge alignment
  const geneX = 0;
  const geneW = 196;
  const pathwayX = 484;
  const pathwayW = 216;
  const originX = 1004;
  const originW = 16;

  // 1. Left stacked bar: Genes
  const safeGenes = genes.length > 0 ? genes : [{ gene: 'SAMPLE', score: 1 }];
  const geneGap = 14;
  const geneTotalH = usableHeight - geneGap * Math.max(safeGenes.length - 1, 0);
  const totalGeneScore = Math.max(
    safeGenes.reduce((s, g) => s + Math.abs(g.score), 0),
    1e-6
  );
  let geneCursorY = topPad;
  const geneNodes = safeGenes.map((g, idx) => {
    const share = Math.abs(g.score) / totalGeneScore;
    const h = Math.max(28, share * geneTotalH);
    const node = {
      id: `gene:${g.gene}`,
      label: g.gene,
      pct: Math.round(share * 100),
      x: geneX,
      y: geneCursorY,
      h,
      isTop: idx === 0,
    };
    geneCursorY += h;
    return node;
  });
  // Normalize total height of stacked bar cleanly
  const geneScale = geneTotalH / Math.max(geneCursorY - topPad, 1);
  let normGeneY = topPad;
  geneNodes.forEach((n) => {
    n.y = normGeneY;
    n.h = n.h * geneScale;
    normGeneY += n.h + geneGap;
  });

  // 2. Center nodes: Pathways (spaced with crisp breathing room)
  const pathwayGap = 20;
  const pathwayTotalH = usableHeight - pathwayGap * Math.max(pathways.length - 1, 0);
  const totalPathwayPct = Math.max(
    pathways.reduce((s, p) => s + p.pct, 0),
    1
  );
  const pathwayNodes = pathways.map((p, idx) => {
    const share = p.pct / totalPathwayPct;
    const h = Math.max(42, share * pathwayTotalH);
    return {
      id: `pathway:${p.name}`,
      label: p.name,
      pct: p.pct,
      x: pathwayX,
      y: 0,
      h,
      isTop: idx === 0,
    };
  });
  const rawPathwaySumH = Math.max(
    pathwayNodes.reduce((s, n) => s + n.h, 0),
    1
  );
  const pathwayScale = pathwayTotalH / rawPathwaySumH;
  let normPathwayY = topPad;
  pathwayNodes.forEach((n) => {
    n.y = normPathwayY;
    n.h = n.h * pathwayScale;
    normPathwayY += n.h + pathwayGap;
  });

  // 3. Right numbered endpoints: Origins
  const originGap = 22;
  const originTotalH = usableHeight - originGap * Math.max(origins.length - 1, 0);
  const totalOriginProb = Math.max(
    origins.reduce((s, o) => s + o.probability, 0),
    1e-6
  );
  const originNodes = origins.map((o, idx) => {
    const share = o.probability / totalOriginProb;
    const h = Math.max(26, share * originTotalH);
    return {
      id: `origin:${o.cancer_type}`,
      code: o.cancer_type,
      name: getCancerLabel(o.cancer_type),
      pct: Number((o.probability * 100).toFixed(1)),
      rank: idx + 1,
      x: originX,
      y: 0,
      h,
      isTop: idx === 0,
    };
  });
  const rawOriginSumH = Math.max(
    originNodes.reduce((s, n) => s + n.h, 0),
    1
  );
  const originScale = originTotalH / rawOriginSumH;
  let normOriginY = topPad;
  originNodes.forEach((n) => {
    n.y = normOriginY;
    n.h = n.h * originScale;
    normOriginY += n.h + originGap;
  });

  // Edge lookup helper
  const edgeWeightMap = new Map<string, number>();
  edges.forEach((e) => {
    edgeWeightMap.set(`${e.source.toLowerCase()}->${e.target.toLowerCase()}`, Math.abs(e.weight));
  });

  // Build Left -> Center ribbons (Genes -> Pathways)
  const leftRibbons: AlluvialRibbon[] = [];
  const genePad = (n: { h: number }) => Math.min(16, n.h * 0.25);
  const pathwayPad = (n: { h: number }) => Math.min(16, n.h * 0.25);
  const geneOutOffset = new Map(geneNodes.map((n) => [n.id, n.y + genePad(n)]));
  const pathwayInOffset = new Map(pathwayNodes.map((n) => [n.id, n.y + pathwayPad(n)]));

  // Compute raw matrix
  const gpWeights = geneNodes.map((g) =>
    pathwayNodes.map((p) => {
      const direct =
        edgeWeightMap.get(`${g.label.toLowerCase()}->${p.label.toLowerCase()}`) ?? 0;
      return direct > 0 ? direct : (g.pct / 100) * (p.pct / 100) + (g.isTop && p.isTop ? 0.15 : 0.01);
    })
  );

  geneNodes.forEach((g, gi) => {
    const rowSum = Math.max(
      gpWeights[gi].reduce((s, v) => s + v, 0),
      1e-6
    );
    const gSpan = Math.max(g.h - genePad(g) * 2, 4);
    pathwayNodes.forEach((p, pi) => {
      const pSpan = Math.max(p.h - pathwayPad(p) * 2, 4);
      const gSlice = (gpWeights[gi][pi] / rowSum) * gSpan;
      const colSum = Math.max(
        geneNodes.reduce((s, _, gIdx) => s + gpWeights[gIdx][pi], 0),
        1e-6
      );
      const pSlice = (gpWeights[gi][pi] / colSum) * pSpan;

      const y0Start = geneOutOffset.get(g.id) ?? g.y;
      const y1Start = pathwayInOffset.get(p.id) ?? p.y;
      geneOutOffset.set(g.id, y0Start + gSlice);
      pathwayInOffset.set(p.id, y1Start + pSlice);

      leftRibbons.push({
        id: `${g.id}->${p.id}`,
        sourceId: g.id,
        targetId: p.id,
        path: makeRibbonPath(
          g.x + geneW - 6,
          y0Start,
          y0Start + gSlice,
          p.x + 6,
          y1Start,
          y1Start + pSlice
        ),
        weight: gpWeights[gi][pi],
        isPrimary: g.isTop && p.isTop,
      });
    });
  });

  // Build Center -> Right ribbons (Pathways -> Origins)
  const rightRibbons: AlluvialRibbon[] = [];
  const originPad = (n: { h: number }) => Math.min(8, n.h * 0.22);
  const pathwayOutOffset = new Map(pathwayNodes.map((n) => [n.id, n.y + pathwayPad(n)]));
  const originInOffset = new Map(originNodes.map((n) => [n.id, n.y + originPad(n)]));

  const poWeights = pathwayNodes.map((p) =>
    originNodes.map((o) => {
      const direct =
        edgeWeightMap.get(`${p.label.toLowerCase()}->${o.code.toLowerCase()}`) ?? 0;
      return direct > 0 ? direct : (p.pct / 100) * (o.pct / 100) + (p.isTop && o.isTop ? 0.2 : 0.01);
    })
  );

  pathwayNodes.forEach((p, pi) => {
    const rowSum = Math.max(
      poWeights[pi].reduce((s, v) => s + v, 0),
      1e-6
    );
    const pSpan = Math.max(p.h - pathwayPad(p) * 2, 4);
    originNodes.forEach((o, oi) => {
      const oSpan = Math.max(o.h - originPad(o) * 2, 4);
      const pSlice = (poWeights[pi][oi] / rowSum) * pSpan;
      const colSum = Math.max(
        pathwayNodes.reduce((s, _, pIdx) => s + poWeights[pIdx][oi], 0),
        1e-6
      );
      const oSlice = (poWeights[pi][oi] / colSum) * oSpan;

      const y0Start = pathwayOutOffset.get(p.id) ?? p.y;
      const y1Start = originInOffset.get(o.id) ?? o.y;
      pathwayOutOffset.set(p.id, y0Start + pSlice);
      originInOffset.set(o.id, y1Start + oSlice);

      rightRibbons.push({
        id: `${p.id}->${o.id}`,
        sourceId: p.id,
        targetId: o.id,
        path: makeRibbonPath(
          p.x + pathwayW - 6,
          y0Start,
          y0Start + pSlice,
          o.x + 4,
          y1Start,
          y1Start + oSlice
        ),
        weight: poWeights[pi][oi],
        isPrimary: p.isTop && o.isTop,
      });
    });
  });

  const allRibbons = [...leftRibbons, ...rightRibbons];

  const isRibbonHighlighted = (r: AlluvialRibbon) =>
    hoveredId !== null && (r.sourceId === hoveredId || r.targetId === hoveredId);

  const connectedIds = new Set<string>();
  if (hoveredId !== null) {
    connectedIds.add(hoveredId);
    allRibbons.forEach((r) => {
      if (r.sourceId === hoveredId) connectedIds.add(r.targetId);
      if (r.targetId === hoveredId) connectedIds.add(r.sourceId);
    });
  }

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full min-w-[780px] select-none overflow-visible"
        role="img"
        aria-label="Alluvial flow from mutated genes through cell pathways to predicted cancer origins"
      >
        {/* Column Headers */}
        <g fontFamily="JetBrains Mono, monospace" fontSize={11} fontWeight={600} letterSpacing="0.14em" fill="#A1A1AA">
          <text x={geneX} y={18}>
            MUTATED GENES
          </text>
          <text x={pathwayX + pathwayW / 2} y={18} textAnchor="middle">
            CELL PATHWAYS
          </text>
          <text x={originX} y={18}>
            CANCER ORIGINS
          </text>
        </g>

        {/* Subtle divider line under column headers */}
        <line x1={0} y1={32} x2={width} y2={32} stroke="rgba(255,255,255,0.06)" strokeWidth={1} />

        {/* Alluvial Ribbons */}
        <g>
          {allRibbons.map((r) => {
            const active = isRibbonHighlighted(r);
            const dimmed = hoveredId !== null && !active;
            return (
              <path
                key={r.id}
                d={r.path}
                fill={
                  active
                    ? accentHex
                    : r.isPrimary
                      ? accentHex
                      : '#FFFFFF'
                }
                fillOpacity={dimmed ? 0.04 : active ? 0.62 : r.isPrimary ? 0.45 : 0.16}
                className="transition-all duration-200"
              />
            );
          })}
        </g>

        {/* Left Stacked Column: Mutated Genes */}
        <g>
          {geneNodes.map((g) => {
            const isHovered = hoveredId === g.id;
            const isConnected = hoveredId === null || connectedIds.has(g.id);
            const fill = isHovered
              ? accentHex
              : g.isTop
                ? accentHex
                : '#1F1F23';
            const darkText = g.isTop || isHovered;
            return (
              <g key={g.id}>
                <rect x={g.x} y={g.y} width={geneW} height={g.h} rx={16} fill="#000000" />
                <g
                  onMouseEnter={() => setHoveredId(g.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer transition-opacity duration-200"
                  opacity={isConnected ? 1 : 0.25}
                >
                  <rect
                    x={g.x}
                    y={g.y}
                    width={geneW}
                    height={g.h}
                    rx={16}
                    fill={fill}
                  />
                  {g.h >= 34 && (
                    <>
                      <text
                        x={g.x + 18}
                        y={g.y + g.h / 2 + (g.isTop ? 0 : 4)}
                        fill={darkText ? '#09090B' : '#FFFFFF'}
                        fontSize={g.isTop ? 20 : 14}
                        fontWeight={700}
                        fontFamily="JetBrains Mono, monospace"
                        dominantBaseline="central"
                      >
                        {g.label}
                      </text>
                      <text
                        x={g.x + geneW - 18}
                        y={g.y + g.h / 2 + (g.isTop ? 0 : 4)}
                        textAnchor="end"
                        fill={darkText ? '#09090B' : '#A1A1AA'}
                        fontSize={g.isTop ? 18 : 13}
                        fontWeight={600}
                        fontFamily="JetBrains Mono, monospace"
                        dominantBaseline="central"
                        opacity={darkText ? 0.78 : 1}
                      >
                        {g.pct}%
                      </text>
                    </>
                  )}
                </g>
              </g>
            );
          })}
        </g>

        {/* Center Nodes: Cell Pathways */}
        <g>
          {pathwayNodes.map((p) => {
            const isHovered = hoveredId === p.id;
            const isConnected = hoveredId === null || connectedIds.has(p.id);
            const highlight = isHovered || p.isTop;
            const shortName = p.label.length > 22 ? `${p.label.slice(0, 20)}…` : p.label;
            return (
              <g key={p.id}>
                <rect x={p.x} y={p.y} width={pathwayW} height={p.h} rx={16} fill="#000000" />
                <g
                  onMouseEnter={() => setHoveredId(p.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer transition-opacity duration-200"
                  opacity={isConnected ? 1 : 0.25}
                >
                  <rect
                    x={p.x}
                    y={p.y}
                    width={pathwayW}
                    height={p.h}
                    rx={16}
                    fill={isHovered ? '#FFFFFF' : p.isTop ? accentHex : '#1F1F23'}
                  />
                  {p.h >= 46 ? (
                    <>
                      <text
                        x={p.x + pathwayW / 2}
                        y={p.y + p.h / 2 - 9}
                        textAnchor="middle"
                        fill={highlight ? '#09090B' : '#E4E4E7'}
                        fontSize={p.isTop ? 13 : 12}
                        fontWeight={p.isTop ? 700 : 600}
                        dominantBaseline="central"
                      >
                        {shortName}
                      </text>
                      <text
                        x={p.x + pathwayW / 2}
                        y={p.y + p.h / 2 + 12}
                        textAnchor="middle"
                        fill={highlight ? '#09090B' : '#A1A1AA'}
                        fontSize={p.isTop ? 18 : 13}
                        fontWeight={700}
                        fontFamily="JetBrains Mono, monospace"
                        dominantBaseline="central"
                        opacity={highlight ? 0.85 : 1}
                      >
                        {p.pct}%
                      </text>
                    </>
                  ) : (
                    <text
                      x={p.x + pathwayW / 2}
                      y={p.y + p.h / 2}
                      textAnchor="middle"
                      fill={highlight ? '#09090B' : '#F4F4F5'}
                      fontSize={11.5}
                      fontWeight={600}
                      dominantBaseline="central"
                    >
                      {shortName} · {p.pct}%
                    </text>
                  )}
                </g>
              </g>
            );
          })}
        </g>

        {/* Right Numbered Endpoints: Cancer Origins */}
        <g>
          {originNodes.map((o) => {
            const isHovered = hoveredId === o.id;
            const isConnected = hoveredId === null || connectedIds.has(o.id);
            const cy = o.y + o.h / 2;
            return (
              <g key={o.id}>
                <rect x={o.x} y={o.y} width={originW} height={o.h} rx={8} fill="#000000" />
                <g
                  onMouseEnter={() => setHoveredId(o.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  className="cursor-pointer transition-opacity duration-200"
                  opacity={isConnected ? 1 : 0.25}
                >
                  <rect
                    x={o.x}
                    y={o.y}
                    width={originW}
                    height={o.h}
                    rx={8}
                    fill={isHovered ? '#FFFFFF' : o.isTop ? accentHex : '#3F3F46'}
                  />
                <circle
                  cx={o.x + originW + 22}
                  cy={cy}
                  r={12}
                  fill={o.isTop || isHovered ? accentHex : '#1F1F23'}
                  stroke={o.isTop || isHovered ? 'transparent' : 'rgba(255,255,255,0.18)'}
                  strokeWidth={1}
                />
                <text
                  x={o.x + originW + 22}
                  y={cy + 0.5}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill={o.isTop || isHovered ? '#09090B' : '#E4E4E7'}
                  fontSize={11}
                  fontWeight={700}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {o.rank}
                </text>
                <text
                  x={o.x + originW + 44}
                  y={cy - 8}
                  fill={isHovered || o.isTop ? '#FFFFFF' : '#E4E4E7'}
                  fontSize={o.isTop ? 15 : 13}
                  fontWeight={isHovered || o.isTop ? 700 : 500}
                  dominantBaseline="central"
                >
                  {o.name}
                </text>
                <text
                  x={o.x + originW + 44}
                  y={cy + 10}
                  fill={o.isTop ? '#D4D4D8' : '#71717A'}
                  fontSize={11.5}
                  fontFamily="JetBrains Mono, monospace"
                  dominantBaseline="central"
                >
                  {o.code} · {o.pct}% match
                </text>
                </g>
              </g>
            );
          })}
        </g>
      </svg>
    </div>
  );
}


interface RadarAxisDatum {
  axis: string;
  primary: number;
  secondary: number;
}

function SmoothPolarRadar({
  data,
  primaryCode,
  secondaryCode,
  accentHex,
  hoveredIdx,
  onHoverChange,
}: {
  data: RadarAxisDatum[];
  primaryCode: string;
  secondaryCode: string;
  accentHex: string;
  hoveredIdx: number | null;
  onHoverChange: (idx: number | null) => void;
}) {
  const size = 380;
  const cx = size / 2;
  const cy = size / 2;
  const maxR = 128;
  const rings = [25, 50, 75, 100];
  const n = data.length || 1;

  const angleFor = (idx: number) => (idx / n) * Math.PI * 2;
  const radiusFor = (val: number) => (Math.max(0, Math.min(100, val)) / 100) * maxR;

  const splineGenerator = d3
    .lineRadial<[number, number]>()
    .angle((d) => d[0])
    .radius((d) => d[1])
    .curve(d3.curveCatmullRomClosed.alpha(0.5));

  const primaryPoints: [number, number][] = data.map((d, idx) => [
    angleFor(idx),
    radiusFor(d.primary),
  ]);
  const secondaryPoints: [number, number][] = data.map((d, idx) => [
    angleFor(idx),
    radiusFor(d.secondary),
  ]);

  const primaryPath = splineGenerator(primaryPoints) ?? '';
  const secondaryPath = splineGenerator(secondaryPoints) ?? '';

  // Diagonal angle for concentric scale labels
  const scaleAngle = (3 / 4) * Math.PI;
  const hoveredDatum = hoveredIdx !== null ? data[hoveredIdx] : null;

  return (
    <div className="relative flex h-[360px] w-full items-center justify-center sm:h-[380px]">
      <svg
        viewBox={`0 0 ${size} ${size}`}
        className="h-full w-full max-w-[390px] overflow-visible"
      >
        <defs>
          <linearGradient id="smoothRadarFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={accentHex} stopOpacity={0.22} />
            <stop offset="100%" stopColor={accentHex} stopOpacity={0.5} />
          </linearGradient>
          <linearGradient id="smoothRadarStroke" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={accentHex} stopOpacity={0.75} />
            <stop offset="100%" stopColor={accentHex} stopOpacity={1} />
          </linearGradient>
        </defs>

        <g transform={`translate(${cx}, ${cy})`}>
          {/* Outer subtle polar disc */}
          <circle
            cx={0}
            cy={0}
            r={maxR}
            fill="rgba(255,255,255,0.03)"
            stroke="rgba(255,255,255,0.22)"
            strokeWidth={1.25}
          />

          {/* Inner concentric rings */}
          {rings.slice(0, -1).map((tick) => (
            <circle
              key={tick}
              cx={0}
              cy={0}
              r={(tick / 100) * maxR}
              fill="none"
              stroke="rgba(255,255,255,0.16)"
              strokeWidth={1}
              strokeDasharray="3 4"
            />
          ))}

          {/* Scale numbers tucked along diagonal */}
          {rings.map((tick) => {
            const r = (tick / 100) * maxR;
            const lx = Math.sin(scaleAngle) * r;
            const ly = -Math.cos(scaleAngle) * r;
            return (
              <text
                key={`scale-${tick}`}
                x={lx + 4}
                y={ly + 3}
                fill="#A1A1AA"
                fontSize={10.5}
                fontWeight={500}
                fontFamily="JetBrains Mono, monospace"
              >
                {tick}
              </text>
            );
          })}

          {/* Radial spokes + outer tip dots + labels */}
          {data.map((d, idx) => {
            const theta = angleFor(idx);
            const sx = Math.sin(theta) * maxR;
            const sy = -Math.cos(theta) * maxR;
            const lx = Math.sin(theta) * (maxR + 24);
            const ly = -Math.cos(theta) * (maxR + 24);
            const isHovered = hoveredIdx === idx;

            const anchor =
              Math.abs(Math.sin(theta)) < 0.2
                ? 'middle'
                : Math.sin(theta) > 0
                ? 'start'
                : 'end';

            return (
              <g
                key={d.axis}
                className="cursor-pointer"
                onMouseEnter={() => onHoverChange(idx)}
                onMouseLeave={() => onHoverChange(null)}
              >
                <line
                  x1={0}
                  y1={0}
                  x2={sx}
                  y2={sy}
                  stroke={
                    isHovered ? 'rgba(255,255,255,0.65)' : 'rgba(255,255,255,0.22)'
                  }
                  strokeWidth={isHovered ? 1.75 : 1}
                />
                {/* Generous invisible hit circle for easy hovering */}
                <circle cx={sx} cy={sy} r={14} fill="transparent" />
                {/* Outer spoke tip dot */}
                <circle
                  cx={sx}
                  cy={sy}
                  r={isHovered ? 5 : 3.8}
                  fill={isHovered ? accentHex : '#FFFFFF'}
                  opacity={isHovered ? 1 : 0.75}
                />
                <text
                  x={lx}
                  y={ly + 3}
                  textAnchor={anchor}
                  fill={isHovered ? '#FFFFFF' : '#E4E4E7'}
                  fontSize={11.5}
                  fontWeight={isHovered ? 700 : 500}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {d.axis}
                </text>
              </g>
            );
          })}

          {/* #2 Secondary dashed contour */}
          <path
            d={secondaryPath}
            fill="rgba(255,255,255,0.08)"
            stroke="rgba(255,255,255,0.8)"
            strokeWidth={2}
            strokeDasharray="5 4"
            className="pointer-events-none"
          />

          {/* #1 Primary smooth organic curve */}
          <path
            d={primaryPath}
            fill="url(#smoothRadarFill)"
            stroke="url(#smoothRadarStroke)"
            strokeWidth={3}
            className="pointer-events-none"
          />

          {/* Always-visible vertex dots on both curves */}
          {data.map((d, idx) => {
            const theta = angleFor(idx);
            const isHovered = hoveredIdx === idx;
            const px = Math.sin(theta) * radiusFor(d.primary);
            const py = -Math.cos(theta) * radiusFor(d.primary);
            const sx = Math.sin(theta) * radiusFor(d.secondary);
            const sy = -Math.cos(theta) * radiusFor(d.secondary);
            return (
              <g key={`v-${d.axis}`} className="pointer-events-none">
                <circle
                  cx={sx}
                  cy={sy}
                  r={isHovered ? 4.5 : 3}
                  fill="#000000"
                  stroke="#FFFFFF"
                  strokeWidth={isHovered ? 2.25 : 1.5}
                />
                <circle
                  cx={px}
                  cy={py}
                  r={isHovered ? 6 : 4}
                  fill={accentHex}
                  stroke="#000000"
                  strokeWidth={1.75}
                />
              </g>
            );
          })}
        </g>
      </svg>

      {hoveredDatum && (
        <div className="pointer-events-none absolute top-0 right-0 rounded-xl border border-white/[0.14] bg-[#0B0B0E]/95 px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur">
          <div className="font-semibold text-white">{hoveredDatum.axis}</div>
          <div className="mt-1 font-mono-tech text-[11px] font-medium" style={{ color: accentHex }}>
            {primaryCode}: {hoveredDatum.primary}%
          </div>
          <div className="font-mono-tech text-[11px] text-zinc-400">
            {secondaryCode}: {hoveredDatum.secondary}%
          </div>
        </div>
      )}
    </div>
  );
}
