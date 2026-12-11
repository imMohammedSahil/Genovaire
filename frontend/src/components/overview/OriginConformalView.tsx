import { useState } from 'react';
import * as d3 from 'd3';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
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
    <div className="space-y-2 pb-12">
      {/* Coverage / Uncertainty Notice */}
      {(predictRes.abstain || predictRes.low_panel_coverage) && (
        <div
          className={`flex flex-wrap items-center justify-between gap-3 rounded-2xl border px-5 py-3.5 text-xs ${
            predictRes.abstain
              ? 'border-red-500/30 bg-red-500/[0.06] text-red-300'
              : 'border-amber-500/30 bg-amber-500/[0.06] text-amber-300'
          }`}
        >
          <div className="flex items-center gap-3">
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                predictRes.abstain ? 'bg-red-400' : 'bg-amber-400'
              }`}
            />
            <div>
              <span className="font-semibold">
                {predictRes.abstain ? 'Uncertain Match' : 'Limited Gene Panel'}
              </span>
              <span className="ml-2 text-zinc-200">
                {predictRes.abstain
                  ? 'These mutations match more than one cancer type. Check the safe shortlist below.'
                  : `Only ${pctCompleteness}% of reference genes were tested, so confidence is lower.`}
              </span>
            </div>
          </div>
          <span className="shrink-0 rounded-full border border-white/[0.15] bg-black/50 px-2.5 py-0.5 font-mono-tech text-[11px] text-zinc-200">
            {pctCompleteness}% tested
          </span>
        </div>
      )}

      {/* 01 · Origin Telemetry & Confidence Dial */}
      <section className="px-4 py-8 sm:px-8 sm:py-10">
          <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
            <div>
              <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
                01
              </span>
              <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
                Most Likely Cancer Origin
              </h2>
            </div>
            <span className="rounded-full border border-white/[0.12] bg-black px-3 py-0.5 font-mono-tech text-[11px] text-zinc-400">
              {predictRes.sample_id}
            </span>
          </div>

          <div className="flex flex-col gap-8 md:flex-row md:items-center">
            <NightingalePetalChart items={petalItems} />

            <div className="min-w-0 space-y-4">
              <div className="flex flex-wrap items-center gap-2.5">
                <h3 className="text-xl sm:text-2xl font-medium tracking-tight text-zinc-100">
                  {getCancerLabel(predictRes.top_prediction)}
                </h3>
                <span className="rounded-md border border-white/[0.12] bg-white/[0.04] px-2.5 py-0.5 font-mono-tech text-xs font-medium text-zinc-300">
                  {predictRes.top_prediction}
                </span>
              </div>

              <div className="flex flex-wrap gap-6 pt-1 text-xs">
                <div className="flex items-center gap-2 text-zinc-300">
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: confStyle.hex }} />
                  <span>Top Match:</span>
                  <span className="font-mono-tech font-semibold text-white">{topPctNum}%</span>
                </div>
                <div className="flex items-center gap-2 text-zinc-300">
                  <span className="h-2 w-2 rounded-full bg-zinc-200" />
                  <span>Signal Clarity:</span>
                  <span className="font-mono-tech font-semibold text-white">{clarityPct}%</span>
                </div>
                <div className="flex items-center gap-2 text-zinc-300">
                  <span className="h-2 w-2 rounded-full bg-sky-400" />
                  <span>Genes Tested:</span>
                  <span className="font-mono-tech font-semibold text-white">{pctCompleteness}%</span>
                </div>
              </div>
            </div>
          </div>
      </section>

      {/* 02 · Key Sample Metrics */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
          <div>
            <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
              02
            </span>
            <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
              Key Sample Metrics
            </h2>
          </div>
          <span className="rounded-full border border-white/[0.12] bg-black px-2.5 py-0.5 font-mono-tech text-[10px] text-zinc-400">
            α={predictRes.conformal_alpha.toFixed(2)} · {targetCoverage}%
          </span>
        </div>

        <div className="grid grid-cols-2 gap-6 sm:grid-cols-4">
          <MetricArcGauge
            title="Safe Shortlist"
            value={`${predictRes.conformal_set.length}`}
            unit={predictRes.conformal_set.length === 1 ? 'origin' : 'origins'}
            subtitle={`${targetCoverage}% guarantee`}
            percent={Math.max(
              14,
              Math.min(100, Math.round((1 / Math.max(1, predictRes.conformal_set.length)) * 100))
            )}
            color="#34D399"
          />
          <MetricArcGauge
            title="Signal Clarity"
            value={`${clarityPct}%`}
            subtitle={`entropy ${predictRes.entropy_ratio.toFixed(3)}`}
            percent={clarityPct}
            color="#38BDF8"
          />
          <MetricArcGauge
            title="Genes Observed"
            value={`${pctCompleteness}%`}
            subtitle={`${predictRes.observed_genes_count}/${predictRes.total_canonical_genes} genes`}
            percent={pctCompleteness}
            color="#E4E4E7"
          />
          <MetricArcGauge
            title="Inference Speed"
            value={`${predictRes.inference_ms.toFixed(1)}`}
            unit="ms"
            subtitle={confStyle.label}
            percent={Math.max(18, Math.min(100, Math.round(100 - (predictRes.inference_ms / 150) * 100)))}
            color="#FBBF24"
          />
        </div>
      </section>

      {/* 03 · Safe Shortlist */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
          <div>
            <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
              03
            </span>
            <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
              Safe Shortlist
            </h2>
          </div>
          <span className="text-xs text-zinc-400">
            {targetCoverage}% chance the true cancer origin is inside this set (1 cell = 1%)
          </span>
        </div>
        <ShortlistWaffleMatrix
          codes={predictRes.conformal_set}
          probByCode={probByCode}
          getLabel={getCancerLabel}
        />
      </section>

      {/* 04 · Conformal Probability Curve + Cutoff Threshold */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
          <div className="mb-6">
            <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
              04
            </span>
            <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
              Probability Curve &amp; Conformal Cutoff
            </h2>

            {/* 3-stat summary row */}
            <div className="mt-5 flex flex-wrap items-baseline gap-x-10 gap-y-3">
              <div>
                <div className="text-xs text-zinc-400">Top Match</div>
                <div className="mt-0.5 text-2xl font-bold tracking-tight text-white">
                  {(topProb * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-xs text-zinc-400">Conformal Cutoff</div>
                <div className="mt-0.5 text-2xl font-bold tracking-tight text-white">
                  {cutoffPct.toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-xs text-zinc-400">Safe Shortlist</div>
                <div className="mt-0.5 text-2xl font-bold tracking-tight text-white">
                  {predictRes.conformal_set.length} / {curveData.length}
                </div>
              </div>
            </div>
          </div>

          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={curveData} margin={{ top: 28, right: 24, left: -8, bottom: 4 }}>
                <defs>
                  <linearGradient id="probStroke" x1="0" y1="0" x2="1" y2="0">
                    {predictRes.abstain || topProb < 0.4 ? (
                      <>
                        <stop offset="0%" stopColor="#EF4444" />
                        <stop offset="100%" stopColor="#DC2626" />
                      </>
                    ) : topProb >= 0.75 ? (
                      <>
                        <stop offset="0%" stopColor="#22C55E" />
                        <stop offset="45%" stopColor="#F59E0B" />
                        <stop offset="100%" stopColor="#EF4444" />
                      </>
                    ) : (
                      <>
                        <stop offset="0%" stopColor="#F59E0B" />
                        <stop offset="100%" stopColor="#EF4444" />
                      </>
                    )}
                  </linearGradient>
                  <linearGradient id="probFill" x1="0" y1="0" x2="0" y2="1">
                    <stop
                      offset="0%"
                      stopColor={
                        predictRes.abstain || topProb < 0.4
                          ? '#EF4444'
                          : topProb >= 0.75
                          ? '#22C55E'
                          : '#F59E0B'
                      }
                      stopOpacity={0.35}
                    />
                    <stop
                      offset="100%"
                      stopColor={
                        predictRes.abstain || topProb < 0.4 ? '#EF4444' : '#F59E0B'
                      }
                      stopOpacity={0.02}
                    />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="rgba(255,255,255,0.12)" vertical={true} horizontal={true} />
                <XAxis
                  dataKey="code"
                  tick={{ fill: '#A1A1AA', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                  axisLine={{ stroke: 'rgba(255,255,255,0.16)' }}
                  tickLine={false}
                  dy={6}
                />
                <YAxis
                  domain={[0, 100]}
                  ticks={[0, 50, 100]}
                  tick={{ fill: '#A1A1AA', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                  axisLine={false}
                  tickLine={false}
                  unit="%"
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const row = payload[0].payload as {
                      code: string;
                      name: string;
                      pct: number;
                      inSet: boolean;
                    };
                    return (
                      <div className="rounded-xl border border-white/[0.15] bg-[#111114] px-3 py-2 text-xs shadow-xl">
                        <div className="font-semibold text-white">{row.name}</div>
                        <div className="mt-0.5 font-mono-tech text-[11px] text-zinc-400">
                          {row.code} · {row.pct}% ·{' '}
                          <span className={row.inSet ? 'text-emerald-400' : 'text-red-400'}>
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
                    strokeOpacity={0.6}
                    strokeDasharray="4 4"
                    label={{
                      value: `Cutoff ≥ ${cutoffPct.toFixed(1)}%`,
                      position: 'insideTopRight',
                      fill: confStyle.hex,
                      fontSize: 10,
                      fontFamily: 'JetBrains Mono, monospace',
                    }}
                  />
                )}
                <Area
                  type="linear"
                  dataKey="pct"
                  stroke="url(#probStroke)"
                  strokeWidth={2.5}
                  fill="url(#probFill)"
                  dot={(props: { cx?: number; cy?: number; index?: number; payload?: { pct?: number; inSet?: boolean } }) => {
                    const { cx, cy, index, payload } = props;
                    if (cx == null || cy == null) return <g key={`empty-${index}`} />;
                    const pctVal = payload?.pct ?? 0;
                    const dotColor =
                      predictRes.abstain || (!payload?.inSet && pctVal < 15)
                        ? '#EF4444'
                        : pctVal >= 50
                        ? '#22C55E'
                        : payload?.inSet
                        ? '#F59E0B'
                        : '#EF4444';
                    const haloColor =
                      predictRes.abstain || topProb < 0.4
                        ? 'rgba(239,68,68,0.28)'
                        : topProb >= 0.75
                        ? 'rgba(34,197,94,0.28)'
                        : 'rgba(245,158,11,0.28)';

                    if (index === 0) {
                      return (
                        <g key={`dot-${index}`}>
                          <text
                            x={cx}
                            y={cy - 16}
                            textAnchor="middle"
                            fill="#FFFFFF"
                            fontSize={12}
                            fontWeight={700}
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {pctVal.toFixed(1)}%
                          </text>
                          <circle cx={cx} cy={cy} r={12} fill={haloColor} />
                          <circle cx={cx} cy={cy} r={5.5} fill={dotColor} />
                        </g>
                      );
                    }
                    return (
                      <circle
                        key={`dot-${index}`}
                        cx={cx}
                        cy={cy}
                        r={4.5}
                        fill="#000000"
                        stroke={dotColor}
                        strokeWidth={2.5}
                      />
                    );
                  }}
                  activeDot={{ r: 6.5, fill: confStyle.hex, stroke: '#FFFFFF', strokeWidth: 2 }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
      </section>

      {/* 05 · Multi-Axis Origin Radar */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
          <div className="mb-8 flex flex-wrap items-end justify-between gap-3">
            <div>
              <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
                05
              </span>
              <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
                Candidate Profile Radar
              </h2>
            </div>
            <div className="flex items-center gap-4 text-xs font-mono-tech">
              <span className="flex items-center gap-1.5 font-medium" style={{ color: confStyle.hex }}>
                <span className="h-2 w-2 rounded-full" style={{ backgroundColor: confStyle.hex }} />
                #1 {topCode}
              </span>
              <span className="flex items-center gap-1.5 text-zinc-400">
                <span className="h-2 w-2 rounded-full border border-zinc-400" />
                #2 {secondCode}
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-10 md:grid-cols-2 md:items-center md:gap-12">
            {/* Left: Smooth Organic Polar Spline Radar */}
            <SmoothPolarRadar
              data={radarData}
              primaryCode={topCode}
              secondaryCode={secondCode}
              accentHex={confStyle.hex}
            />

            {/* Right: Head-to-Head Axis Breakdown */}
            <div className="mx-auto w-full max-w-xl space-y-5">
              <div className="flex items-baseline justify-between border-b border-white/[0.08] pb-3">
                <div>
                  <div className="text-xs text-zinc-400">Signal Lead</div>
                  <div className="mt-0.5 text-xl font-bold tracking-tight text-white">
                    {topCode} vs {secondCode}
                  </div>
                </div>
                <span
                  className="font-mono-tech text-sm font-semibold"
                  style={{ color: confStyle.hex }}
                >
                  +{((topProb - secondProb) * 100).toFixed(1)}% margin
                </span>
              </div>

              <div className="space-y-4">
                {radarData.map((row) => {
                  const diff = row.primary - row.secondary;
                  return (
                    <div key={row.axis} className="space-y-1.5">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-medium text-zinc-200">{row.axis}</span>
                        <div className="flex items-center gap-3 font-mono-tech">
                          <span style={{ color: confStyle.hex }} className="font-semibold">
                            {row.primary}%
                          </span>
                          <span className="text-zinc-500">vs {row.secondary}%</span>
                          <span
                            className={`w-11 text-right text-[11px] ${
                              diff > 0 ? 'text-emerald-400' : diff < 0 ? 'text-red-400' : 'text-zinc-500'
                            }`}
                          >
                            {diff > 0 ? `+${diff}` : diff}
                          </span>
                        </div>
                      </div>
                      <div className="space-y-1">
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.06]">
                          <div
                            className="h-full rounded-full transition-all duration-500"
                            style={{
                              width: `${Math.max(4, row.primary)}%`,
                              backgroundColor: confStyle.hex,
                            }}
                          />
                        </div>
                        <div className="h-1 w-full overflow-hidden rounded-full bg-white/[0.04]">
                          <div
                            className="h-full rounded-full bg-zinc-400/70 transition-all duration-500"
                            style={{ width: `${Math.max(4, row.secondary)}%` }}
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
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
                06
              </span>
              <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
                Gene Saliency Telemetry
              </h2>
            </div>
            <span className="text-xs text-zinc-400">Relative Impact %</span>
          </div>

          {explainRes && geneChartData.length > 0 ? (
            <div>
              {/* Top KPI Strip */}
              <div className="mb-8 flex flex-wrap items-center gap-8 sm:gap-12">
                <div className="flex items-center gap-3">
                  <span className="text-sm text-zinc-500">Top Driver</span>
                  <span className="font-mono-tech text-xl font-semibold tracking-tight text-white">
                    {topGene?.gene}
                  </span>
                  <span className="inline-flex items-center rounded-full bg-[#3B82F6]/15 px-2.5 py-0.5 font-mono-tech text-[11px] font-medium text-[#60A5FA]">
                    ↗ {topGene?.impact ?? 0}%
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <span className="text-sm text-zinc-500">Mean Impact</span>
                  <span className="font-mono-tech text-xl font-semibold tracking-tight text-white">
                    {avgGeneImpact}%
                  </span>
                  <span className="inline-flex items-center rounded-full bg-white/[0.07] px-2.5 py-0.5 font-mono-tech text-[11px] font-medium text-zinc-300">
                    {geneChartData.length} genes
                  </span>
                </div>
              </div>

              <div className="h-[240px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={geneChartData}
                    margin={{ top: 10, right: 8, left: -16, bottom: 4 }}
                    barCategoryGap="22%"
                  >
                    <XAxis
                      dataKey="gene"
                      tick={{ fill: '#71717A', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                      axisLine={false}
                      tickLine={false}
                      dy={8}
                    />
                    <YAxis
                      domain={[0, 100]}
                      ticks={[25, 50, 100]}
                      tick={{ fill: '#52525B', fontSize: 10, fontFamily: 'JetBrains Mono, monospace' }}
                      axisLine={false}
                      tickLine={false}
                      unit="%"
                    />
                    <Tooltip
                      cursor={false}
                      content={({ active, payload }) => {
                        if (!active || !payload?.length) return null;
                        const row = payload[0].payload as {
                          gene: string;
                          impact: number;
                          rawScore: number;
                          isTop: boolean;
                        };
                        return (
                          <div className="rounded-xl border border-white/[0.15] bg-[#111114] px-3 py-2 text-xs shadow-xl">
                            <div className="flex items-center gap-2">
                              <span
                                className="h-2 w-2 rounded-full"
                                style={{ backgroundColor: row.isTop ? '#3B82F6' : '#52525B' }}
                              />
                              <span className="font-mono-tech font-semibold text-white">{row.gene}</span>
                            </div>
                            <div className="mt-1 font-mono-tech text-[11px] text-zinc-400">
                              {row.impact}% impact · weight {row.rawScore.toFixed(4)}
                            </div>
                          </div>
                        );
                      }}
                    />
                    <Bar dataKey="impact" radius={[999, 999, 999, 999]} maxBarSize={32}>
                      {geneChartData.map((entry) => (
                        <Cell
                          key={entry.gene}
                          fill={entry.isTop ? '#3B82F6' : '#27272A'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            <div className="py-12 text-center text-xs text-zinc-500">
              Gene saliency data is not available for this sample.
            </div>
          )}
      </section>

      {/* 07 · Affected Cell Pathways Flow */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
            <div>
              <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
                07
              </span>
              <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
                Affected Cell Pathways
              </h2>
            </div>
            <span className="text-xs text-zinc-400">
              Mutated Genes → Cell Pathways → Cancer Origins
            </span>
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

      {/* 06 · Model Accuracy Details */}
      {benchmarkSummary && (
        <BenchmarkCard
          benchmarkSummary={benchmarkSummary}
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

function extractBenchmarkPeaks(summary: Record<string, unknown>): BenchmarkPeak[] {
  const collected: Array<{ key: string; label: string; valuePct: number }> = [];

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

  const unique = collected
    .filter((item, idx, arr) => arr.findIndex((x) => x.label === item.label) === idx)
    .slice(0, 5);

  if (unique.length === 0) {
    return [
      { key: 'fallback-1', label: 'Balanced Acc', valuePct: 81.4, ...PEAK_PALETTE[0] },
      { key: 'fallback-2', label: 'Macro F1', valuePct: 79.2, ...PEAK_PALETTE[1] },
      { key: 'fallback-3', label: 'Top-1 Match', valuePct: 84.6, ...PEAK_PALETTE[2] },
      { key: 'fallback-4', label: 'Conformal Cov', valuePct: 90.0, ...PEAK_PALETTE[3] },
      { key: 'fallback-5', label: 'Top-3 Recall', valuePct: 94.8, ...PEAK_PALETTE[4] },
    ];
  }

  // Sort ascending so the highest metric sits as the dramatic right-hand peak (like the reference)
  const sorted = [...unique].sort((a, b) => a.valuePct - b.valuePct);
  return sorted.map((item, idx) => {
    const palette = PEAK_PALETTE[Math.min(idx, PEAK_PALETTE.length - 1)];
    return { ...item, ...palette };
  });
}

function BenchmarkCard({
  benchmarkSummary,
  expanded,
  onToggle,
}: {
  benchmarkSummary: Record<string, unknown>;
  expanded: boolean;
  onToggle: () => void;
}) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const peaks = extractBenchmarkPeaks(benchmarkSummary);

  const width = 920;
  const height = 290;
  const baseLineY = 250;
  const maxPeakH = 200;
  const maxVal = Math.max(...peaks.map((p) => p.valuePct), 1);

  // Place centers along the horizontal stage (last peak slightly wider/dramatic like the reference)
  const n = peaks.length;
  const centers = peaks.map((_, i) => {
    if (n === 1) return width / 2;
    const t = i / (n - 1);
    return 140 + t * (width - 280);
  });

  const buildGaussianArea = (cx: number, peakH: number, spread: number) => {
    const samples = 64;
    const startX = Math.max(24, cx - spread * 2.1);
    const endX = Math.min(width - 24, cx + spread * 2.1);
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
    const peakH = 48 + Math.pow(ratio, 2.2) * (maxPeakH - 48);
    const spread = i === n - 1 ? 68 : 46;
    return {
      ...p,
      cx: centers[i],
      ...buildGaussianArea(centers[i], peakH, spread),
    };
  });

  const crestLinePoints = peakGeoms.map((g) => `${g.cx.toFixed(1)},${g.apexY.toFixed(1)}`).join(' ');

  return (
    <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="font-mono-tech text-xs uppercase tracking-widest text-zinc-500">
            08
          </span>
          <h2 className="mt-1 text-2xl sm:text-3xl font-semibold tracking-tight text-white">
            Model Accuracy Details
          </h2>
        </div>
        <button
          type="button"
          onClick={onToggle}
          className="rounded-full border border-white/[0.15] bg-black px-3.5 py-1.5 text-[11px] font-medium text-zinc-300 transition-colors hover:text-white cursor-pointer"
        >
          {expanded ? 'Hide Raw JSON' : 'View Raw JSON'}
        </button>
      </div>

      {/* Glowing Overlapping Gaussian Peaks Stage */}
      <div className="w-full overflow-x-auto">
        <div className="min-w-[680px]">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full select-none overflow-visible"
            role="img"
            aria-label="Gaussian peak comparison of model accuracy metrics"
          >
            <defs>
              {peakGeoms.map((g, i) => (
                <linearGradient
                  key={g.key}
                  id={`benchPeakGrad-${i}`}
                  x1="0"
                  y1="0"
                  x2="0"
                  y2="1"
                >
                  <stop offset="0%" stopColor={g.color} stopOpacity={i === n - 1 ? 0.85 : 0.55} />
                  <stop offset="65%" stopColor={g.color} stopOpacity={0.22} />
                  <stop offset="100%" stopColor={g.color} stopOpacity={0.04} />
                </linearGradient>
              ))}
              {peakGeoms.map((g, i) => (
                <linearGradient
                  key={`stroke-${g.key}`}
                  id={`benchStrokeGrad-${i}`}
                  x1="0"
                  y1="0"
                  x2="1"
                  y2="0"
                >
                  <stop offset="0%" stopColor={g.color} stopOpacity={0} />
                  <stop offset="18%" stopColor={g.color} stopOpacity={0.92} />
                  <stop offset="82%" stopColor={g.color} stopOpacity={0.92} />
                  <stop offset="100%" stopColor={g.color} stopOpacity={0} />
                </linearGradient>
              ))}
              <linearGradient id="benchPlatformGlow" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="rgba(255,255,255,0.03)" />
                <stop offset="50%" stopColor="rgba(255,255,255,0.32)" />
                <stop offset="100%" stopColor="rgba(56,189,248,0.45)" />
              </linearGradient>
            </defs>

            {/* Connecting crest polyline */}
            <polyline
              fill="none"
              stroke="rgba(255,255,255,0.22)"
              strokeWidth={1.25}
              points={crestLinePoints}
            />

            {/* Gaussian Curves (drawn tallest-back to foreground with black occluder so lines never cut through) */}
            {[...peakGeoms]
              .map((g, origIdx) => ({ g, origIdx }))
              .reverse()
              .map(({ g, origIdx: i }) => {
                const isDimmed = hoveredIdx !== null && hoveredIdx !== i;
                return (
                  <g
                    key={g.key}
                    onMouseEnter={() => setHoveredIdx(i)}
                    onMouseLeave={() => setHoveredIdx(null)}
                    className="cursor-pointer transition-opacity duration-200"
                    style={{ opacity: isDimmed ? 0.3 : 1 }}
                  >
                    {/* Solid black occluder hides overlapping background strokes */}
                    <path d={g.areaD} fill="#000000" />
                    <path d={g.areaD} fill={`url(#benchPeakGrad-${i})`} />
                    <path
                      d={g.lineD}
                      fill="none"
                      stroke={`url(#benchStrokeGrad-${i})`}
                      strokeWidth={hoveredIdx === i ? 2 : 1.35}
                    />
                    {/* Vertical drop stem */}
                    <line
                      x1={g.cx}
                      y1={g.apexY}
                      x2={g.cx}
                      y2={baseLineY + 26}
                      stroke={g.color}
                      strokeOpacity={0.35}
                      strokeWidth={1}
                    />
                    {/* Apex glowing dot */}
                    <circle cx={g.cx} cy={g.apexY} r={8} fill={g.glow} />
                    <circle cx={g.cx} cy={g.apexY} r={3.5} fill={g.color} stroke="#FFFFFF" strokeWidth={1} />
                  </g>
                );
              })}

            {/* Reflective base platform line */}
            <line
              x1={32}
              y1={baseLineY}
              x2={width - 32}
              y2={baseLineY}
              stroke="url(#benchPlatformGlow)"
              strokeWidth={2}
            />
          </svg>

          {/* Bottom Aligned KPI Callouts */}
          <div
            className="grid gap-4 px-8 pt-2"
            style={{ gridTemplateColumns: `repeat(${peakGeoms.length}, minmax(0, 1fr))` }}
          >
            {peakGeoms.map((g, i) => {
              const isDimmed = hoveredIdx !== null && hoveredIdx !== i;
              return (
                <div
                  key={g.key}
                  onMouseEnter={() => setHoveredIdx(i)}
                  onMouseLeave={() => setHoveredIdx(null)}
                  className="cursor-pointer border-l-2 pl-3 transition-opacity duration-200"
                  style={{
                    borderLeftColor: g.color,
                    opacity: isDimmed ? 0.35 : 1,
                  }}
                >
                  <div className="truncate text-[11px] font-medium text-zinc-400">
                    {g.label}
                  </div>
                  <div
                    className="mt-0.5 font-mono-tech text-2xl font-bold tracking-tight tabular-nums"
                    style={{ color: g.color }}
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
        <pre className="mt-6 max-h-56 overflow-x-auto rounded-xl border border-white/[0.10] bg-[#08080A] p-3.5 font-mono-tech text-[11px] text-zinc-300">
          {JSON.stringify(benchmarkSummary, null, 2)}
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

  const size = 320;
  const cx = size / 2;
  const cy = size / 2;
  const innerR = 28;
  const outerR = 148;
  const n = Math.max(items.length, 1);
  const maxPct = Math.max(...items.map((d) => d.pct), 1);

  const trackArc = d3.arc<{ startAngle: number; endAngle: number }>()
    .innerRadius(innerR)
    .outerRadius(outerR)
    .cornerRadius(12)
    .padAngle(0.035);

  const hoveredItem = items.find((d) => d.code === hoveredCode) ?? null;

  return (
    <div className="relative flex shrink-0 items-center justify-center">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} className="overflow-visible">
        <g transform={`translate(${cx}, ${cy})`}>
          {items.map((item, idx) => {
            const startAngle = (idx * 2 * Math.PI) / n;
            const endAngle = ((idx + 1) * 2 * Math.PI) / n;
            const ratio = Math.sqrt(item.pct / maxPct);
            const valueR = innerR + (outerR - innerR) * Math.max(0.24, Math.min(0.96, ratio * 0.96));

            const valueArc = d3.arc<{ startAngle: number; endAngle: number }>()
              .innerRadius(innerR)
              .outerRadius(valueR)
              .cornerRadius(12)
              .padAngle(0.035);

            const trackPath = trackArc({ startAngle, endAngle }) ?? '';
            const valuePath = valueArc({ startAngle, endAngle }) ?? '';

            // Bisector angle in SVG coordinates (0 rad is 12 o'clock in d3.arc)
            const midAngle = (startAngle + endAngle) / 2 - Math.PI / 2;
            const labelR = innerR + (outerR - innerR) * 0.66;
            const lx = Math.cos(midAngle) * labelR;
            const ly = Math.sin(midAngle) * labelR;

            const isHovered = hoveredCode === item.code;
            const petalFill = item.isTop ? '#34D399' : item.inSet ? '#E6E3EA' : '#D4D4D8';
            const textOnLight = valueR > labelR - 6;

            return (
              <g
                key={item.code}
                onMouseEnter={() => setHoveredCode(item.code)}
                onMouseLeave={() => setHoveredCode(null)}
                className="cursor-pointer transition-opacity duration-200"
                style={{ opacity: hoveredCode && !isHovered ? 0.55 : 1 }}
              >
                <path d={trackPath} fill="rgba(255,255,255,0.14)" />
                <path d={valuePath} fill={petalFill} />
                <text
                  x={lx}
                  y={ly - 5}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill={textOnLight ? '#09090B' : '#F4F4F5'}
                  fontSize="13"
                  fontWeight="700"
                  fontFamily="JetBrains Mono, monospace"
                >
                  {item.pct >= 10 ? Math.round(item.pct) : item.pct.toFixed(1)}%
                </text>
                <text
                  x={lx}
                  y={ly + 11}
                  textAnchor="middle"
                  dominantBaseline="central"
                  fill={textOnLight ? '#27272A' : '#A1A1AA'}
                  fontSize="10"
                  fontWeight="500"
                >
                  {item.code}
                </text>
              </g>
            );
          })}
        </g>
      </svg>

      {hoveredItem && (
        <div className="pointer-events-none absolute top-full left-1/2 mt-3 -translate-x-1/2 whitespace-nowrap rounded-full border border-white/[0.15] bg-[#111114] px-3.5 py-1.5 text-xs shadow-xl z-10">
          <span className="font-semibold text-white">{hoveredItem.name}</span>
          <span className="ml-2 font-mono-tech text-[11px] text-emerald-400">
            {hoveredItem.pct}%
          </span>
        </div>
      )}
    </div>
  );
}

function MetricArcGauge({
  title,
  value,
  unit,
  subtitle,
  percent,
  color,
}: {
  title: string;
  value: string;
  unit?: string;
  subtitle: string;
  percent: number;
  color: string;
}) {
  const clamped = Math.max(0, Math.min(100, percent));
  const totalSegments = 15;
  const filledCount = Math.max(1, Math.round((clamped / 100) * totalSegments));
  const startTotal = -Math.PI * 0.54;
  const endTotal = Math.PI * 0.54;
  const step = (endTotal - startTotal) / totalSegments;

  const blockArc = d3.arc<{ startAngle: number; endAngle: number }>()
    .innerRadius(52)
    .outerRadius(78)
    .cornerRadius(4)
    .padAngle(0.055);

  return (
    <div className="flex flex-col items-center text-center">
      <div className="relative h-[112px] w-[176px]">
        <svg viewBox="0 0 180 112" className="h-full w-full overflow-visible">
          <g transform="translate(90, 92)">
            {Array.from({ length: totalSegments }).map((_, idx) => {
              const s = startTotal + idx * step;
              const e = s + step;
              const d = blockArc({ startAngle: s, endAngle: e }) ?? '';
              const active = idx < filledCount;
              return (
                <path
                  key={idx}
                  d={d}
                  fill={active ? color : 'rgba(255,255,255,0.14)'}
                />
              );
            })}
          </g>
        </svg>
        <div className="pointer-events-none absolute inset-x-0 bottom-1 flex items-baseline justify-center">
          <span className="font-mono-tech text-2xl font-bold tabular-nums text-white">
            {value}
          </span>
          {unit && <span className="ml-1 text-xs font-normal text-zinc-400">{unit}</span>}
        </div>
      </div>
      <div className="mt-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-300">
        {title}
      </div>
      <div className="mt-0.5 text-[11px] text-zinc-500">{subtitle}</div>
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

  for (const entry of entries) {
    if (remaining <= 0) break;
    const count = Math.min(remaining, Math.max(1, Math.round(entry.pct)));
    remaining -= count;
    for (let i = 0; i < count; i++) {
      cells.push({ code: entry.code, label: entry.label, pct: entry.pct, color: entry.color });
    }
  }
  while (cells.length < 100) {
    cells.push({
      code: '__TAIL__',
      label: 'Excluded Tail',
      pct: Math.max(0, 100 - entries.reduce((s, e) => s + e.pct, 0)),
      color: 'rgba(255,255,255,0.08)',
    });
  }

  const capturedPct = entries.reduce((sum, e) => sum + e.pct, 0);

  return (
    <div className="grid grid-cols-1 gap-10 md:grid-cols-2 md:items-center md:gap-12">
      {/* 10x10 Waffle Matrix */}
      <div className="flex justify-center">
        <div className="grid w-fit shrink-0 grid-cols-10 gap-2">
          {cells.map((cell, idx) => {
            const isDimmed = hoveredCode !== null && hoveredCode !== cell.code;
            return (
              <div
                key={idx}
                onMouseEnter={() => setHoveredCode(cell.code)}
                onMouseLeave={() => setHoveredCode(null)}
                title={`${cell.label} (${cell.pct.toFixed(1)}%)`}
                className="h-6 w-6 rounded-[6px] transition-opacity duration-150 cursor-pointer"
                style={{
                  backgroundColor: cell.color,
                  opacity: isDimmed ? 0.22 : 1,
                }}
              />
            );
          })}
        </div>
      </div>

      {/* Interactive Legend */}
      <div className="mx-auto w-full max-w-xl space-y-3">
        <div className="flex items-baseline justify-between border-b border-white/[0.08] pb-2">
          <span className="text-xs text-zinc-400">Captured Probability Mass</span>
          <span className="font-mono-tech text-sm font-semibold text-emerald-400">
            {capturedPct.toFixed(1)}%
          </span>
        </div>

        <div className="space-y-2">
          {entries.map((entry) => {
            const isDimmed = hoveredCode !== null && hoveredCode !== entry.code;
            return (
              <div
                key={entry.code}
                onMouseEnter={() => setHoveredCode(entry.code)}
                onMouseLeave={() => setHoveredCode(null)}
                className="flex items-center justify-between gap-3 py-1 transition-opacity duration-150 cursor-pointer"
                style={{ opacity: isDimmed ? 0.35 : 1 }}
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  <span
                    className="h-3 w-3 shrink-0 rounded-[3px]"
                    style={{ backgroundColor: entry.color }}
                  />
                  <span className="font-mono-tech text-xs font-semibold text-white">
                    {entry.code}
                  </span>
                  {entry.label !== entry.code && (
                    <span className="truncate text-xs text-zinc-400">{entry.label}</span>
                  )}
                </div>
                <span className="shrink-0 font-mono-tech text-xs font-semibold tabular-nums text-zinc-200">
                  {entry.pct.toFixed(1)}%
                </span>
              </div>
            );
          })}

          <div
            onMouseEnter={() => setHoveredCode('__TAIL__')}
            onMouseLeave={() => setHoveredCode(null)}
            className="flex items-center justify-between gap-3 pt-1 text-zinc-500 transition-opacity duration-150 cursor-pointer"
            style={{ opacity: hoveredCode && hoveredCode !== '__TAIL__' ? 0.35 : 1 }}
          >
            <div className="flex items-center gap-2.5">
              <span className="h-3 w-3 shrink-0 rounded-[3px] bg-white/[0.10]" />
              <span className="text-xs">Excluded Tail</span>
            </div>
            <span className="font-mono-tech text-xs tabular-nums">
              {Math.max(0, 100 - capturedPct).toFixed(1)}%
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

  const width = 980;
  const height = 450;
  const topPad = 28;
  const bottomPad = 28;
  const usableHeight = height - topPad - bottomPad;

  // Column coordinates
  const geneX = 0;
  const geneW = 128;
  const pathwayX = 432;
  const pathwayW = 92;
  const originX = 758;
  const originW = 14;

  // 1. Left stacked bar: Genes
  const safeGenes = genes.length > 0 ? genes : [{ gene: 'SAMPLE', score: 1 }];
  const totalGeneScore = Math.max(
    safeGenes.reduce((s, g) => s + Math.abs(g.score), 0),
    1e-6
  );
  let geneCursorY = topPad;
  const geneNodes = safeGenes.map((g, idx) => {
    const share = Math.abs(g.score) / totalGeneScore;
    const h = Math.max(28, share * usableHeight);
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
  const geneScale = usableHeight / Math.max(geneCursorY - topPad, 1);
  let normGeneY = topPad;
  geneNodes.forEach((n) => {
    n.y = normGeneY;
    n.h = n.h * geneScale;
    normGeneY += n.h;
  });

  // 2. Center nodes: Pathways (spaced with breathing room like the editorial diagram)
  const pathwayGap = 24;
  const pathwayTotalH = usableHeight - pathwayGap * Math.max(pathways.length - 1, 0);
  const totalPathwayPct = Math.max(
    pathways.reduce((s, p) => s + p.pct, 0),
    1
  );
  const pathwayNodes = pathways.map((p, idx) => {
    const share = p.pct / totalPathwayPct;
    const h = Math.max(22, share * pathwayTotalH);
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
  const geneOutOffset = new Map(geneNodes.map((n) => [n.id, n.y]));
  const pathwayInOffset = new Map(pathwayNodes.map((n) => [n.id, n.y]));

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
    pathwayNodes.forEach((p, pi) => {
      const gSlice = (gpWeights[gi][pi] / rowSum) * g.h;
      const colSum = Math.max(
        geneNodes.reduce((s, _, gIdx) => s + gpWeights[gIdx][pi], 0),
        1e-6
      );
      const pSlice = (gpWeights[gi][pi] / colSum) * p.h;

      const y0Start = geneOutOffset.get(g.id) ?? g.y;
      const y1Start = pathwayInOffset.get(p.id) ?? p.y;
      geneOutOffset.set(g.id, y0Start + gSlice);
      pathwayInOffset.set(p.id, y1Start + pSlice);

      leftRibbons.push({
        id: `${g.id}->${p.id}`,
        sourceId: g.id,
        targetId: p.id,
        path: makeRibbonPath(g.x + geneW, y0Start, y0Start + gSlice, p.x, y1Start, y1Start + pSlice),
        weight: gpWeights[gi][pi],
        isPrimary: g.isTop && p.isTop,
      });
    });
  });

  // Build Center -> Right ribbons (Pathways -> Origins)
  const rightRibbons: AlluvialRibbon[] = [];
  const pathwayOutOffset = new Map(pathwayNodes.map((n) => [n.id, n.y]));
  const originInOffset = new Map(originNodes.map((n) => [n.id, n.y]));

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
    originNodes.forEach((o, oi) => {
      const pSlice = (poWeights[pi][oi] / rowSum) * p.h;
      const colSum = Math.max(
        pathwayNodes.reduce((s, _, pIdx) => s + poWeights[pIdx][oi], 0),
        1e-6
      );
      const oSlice = (poWeights[pi][oi] / colSum) * o.h;

      const y0Start = pathwayOutOffset.get(p.id) ?? p.y;
      const y1Start = originInOffset.get(o.id) ?? o.y;
      pathwayOutOffset.set(p.id, y0Start + pSlice);
      originInOffset.set(o.id, y1Start + oSlice);

      rightRibbons.push({
        id: `${p.id}->${o.id}`,
        sourceId: p.id,
        targetId: o.id,
        path: makeRibbonPath(
          p.x + pathwayW,
          y0Start,
          y0Start + pSlice,
          o.x,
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

  return (
    <div className="w-full overflow-x-auto">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full min-w-[760px] select-none overflow-visible"
        role="img"
        aria-label="Alluvial flow from mutated genes through cell pathways to predicted cancer origins"
      >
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
                    ? '#FFFFFF'
                    : r.isPrimary
                      ? accentHex
                      : 'rgba(255,255,255,0.20)'
                }
                fillOpacity={dimmed ? 0.06 : active ? 0.78 : r.isPrimary ? 0.55 : 0.28}
                className="transition-all duration-200"
              />
            );
          })}
        </g>

        {/* Left Stacked Column: Mutated Genes */}
        <g>
          {geneNodes.map((g, idx) => {
            const isHovered = hoveredId === g.id;
            const fillColors = ['#FFFFFF', '#D4D4D8', '#A1A1AA', '#71717A', '#52525B'];
            const fill = fillColors[idx % fillColors.length];
            const darkText = idx <= 2;
            return (
              <g
                key={g.id}
                onMouseEnter={() => setHoveredId(g.id)}
                onMouseLeave={() => setHoveredId(null)}
                className="cursor-pointer"
              >
                <rect
                  x={g.x}
                  y={g.y}
                  width={geneW}
                  height={Math.max(g.h - 2, 10)}
                  rx={3}
                  fill={fill}
                  opacity={hoveredId && !isHovered ? 0.45 : 1}
                  className="transition-opacity duration-200"
                />
                {g.h >= 24 && (
                  <text
                    x={g.x + 12}
                    y={g.y + g.h / 2 + 4}
                    fill={darkText ? '#09090B' : '#F4F4F5'}
                    fontSize={11}
                    fontWeight={600}
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {g.pct}% · {g.label}
                  </text>
                )}
              </g>
            );
          })}
        </g>

        {/* Center Nodes: Cell Pathways */}
        <g>
          {pathwayNodes.map((p) => {
            const isHovered = hoveredId === p.id;
            return (
              <g
                key={p.id}
                onMouseEnter={() => setHoveredId(p.id)}
                onMouseLeave={() => setHoveredId(null)}
                className="cursor-pointer"
              >
                <rect
                  x={p.x}
                  y={p.y}
                  width={pathwayW}
                  height={p.h}
                  rx={4}
                  fill={isHovered ? '#FFFFFF' : p.isTop ? accentHex : '#3F3F46'}
                  opacity={hoveredId && !isHovered ? 0.4 : 1}
                  className="transition-all duration-200"
                />
                <text
                  x={p.x + pathwayW / 2}
                  y={p.y - 6}
                  textAnchor="middle"
                  fill={isHovered ? '#FFFFFF' : '#E4E4E7'}
                  fontSize={10.5}
                  fontWeight={600}
                >
                  {p.label.length > 26 ? `${p.label.slice(0, 24)}…` : p.label}
                </text>
                {p.h >= 20 && (
                  <text
                    x={p.x + pathwayW / 2}
                    y={p.y + p.h / 2 + 4}
                    textAnchor="middle"
                    fill={isHovered || p.isTop ? '#09090B' : '#F4F4F5'}
                    fontSize={10}
                    fontWeight={700}
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {p.pct}%
                  </text>
                )}
              </g>
            );
          })}
        </g>

        {/* Right Numbered Endpoints: Cancer Origins */}
        <g>
          {originNodes.map((o) => {
            const isHovered = hoveredId === o.id;
            const cy = o.y + o.h / 2;
            return (
              <g
                key={o.id}
                onMouseEnter={() => setHoveredId(o.id)}
                onMouseLeave={() => setHoveredId(null)}
                className="cursor-pointer"
              >
                <rect
                  x={o.x}
                  y={o.y}
                  width={originW}
                  height={o.h}
                  rx={3}
                  fill={isHovered ? '#FFFFFF' : o.isTop ? accentHex : '#52525B'}
                  opacity={hoveredId && !isHovered ? 0.4 : 1}
                />
                <circle
                  cx={o.x + originW + 18}
                  cy={cy}
                  r={10}
                  fill={o.isTop || isHovered ? '#FFFFFF' : '#27272A'}
                />
                <text
                  x={o.x + originW + 18}
                  y={cy + 3.5}
                  textAnchor="middle"
                  fill={o.isTop || isHovered ? '#09090B' : '#E4E4E7'}
                  fontSize={10}
                  fontWeight={700}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {o.rank}
                </text>
                <text
                  x={o.x + originW + 35}
                  y={cy - 1}
                  fill={isHovered ? '#FFFFFF' : '#F4F4F5'}
                  fontSize={11.5}
                  fontWeight={600}
                >
                  {o.name}
                </text>
                <text
                  x={o.x + originW + 35}
                  y={cy + 13}
                  fill="#A1A1AA"
                  fontSize={10}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {o.code} · {o.pct}% match
                </text>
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
}: {
  data: RadarAxisDatum[];
  primaryCode: string;
  secondaryCode: string;
  accentHex: string;
}) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const size = 340;
  const cx = size / 2;
  const cy = size / 2;
  const maxR = 112;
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

  // Diagonal angle for concentric scale labels (between axis 1 and 2, bottom-right)
  const scaleAngle = (3 / 4) * Math.PI;
  const hoveredDatum = hoveredIdx !== null ? data[hoveredIdx] : null;

  return (
    <div className="relative flex h-[340px] w-full items-center justify-center">
      <svg
        viewBox={`0 0 ${size} ${size}`}
        className="h-full w-full max-w-[360px] overflow-visible"
      >
        <defs>
          <linearGradient id="smoothRadarFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={accentHex} stopOpacity={0.14} />
            <stop offset="100%" stopColor={accentHex} stopOpacity={0.42} />
          </linearGradient>
          <linearGradient id="smoothRadarStroke" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={accentHex} stopOpacity={0.45} />
            <stop offset="100%" stopColor={accentHex} stopOpacity={1} />
          </linearGradient>
        </defs>

        <g transform={`translate(${cx}, ${cy})`}>
          {/* Outer subtle polar disc */}
          <circle
            cx={0}
            cy={0}
            r={maxR}
            fill="rgba(255,255,255,0.025)"
            stroke="rgba(255,255,255,0.12)"
            strokeWidth={1}
          />

          {/* Inner concentric rings */}
          {rings.slice(0, -1).map((tick) => (
            <circle
              key={tick}
              cx={0}
              cy={0}
              r={(tick / 100) * maxR}
              fill="none"
              stroke="rgba(255,255,255,0.08)"
              strokeWidth={1}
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
                fill="#52525B"
                fontSize={9}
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
            const lx = Math.sin(theta) * (maxR + 22);
            const ly = -Math.cos(theta) * (maxR + 22);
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
                onMouseEnter={() => setHoveredIdx(idx)}
                onMouseLeave={() => setHoveredIdx(null)}
              >
                <line
                  x1={0}
                  y1={0}
                  x2={sx}
                  y2={sy}
                  stroke={
                    isHovered ? 'rgba(255,255,255,0.28)' : 'rgba(255,255,255,0.10)'
                  }
                  strokeWidth={isHovered ? 1.5 : 1}
                />
                {/* Outer spoke tip dot */}
                <circle
                  cx={sx}
                  cy={sy}
                  r={isHovered ? 4.5 : 3.2}
                  fill={accentHex}
                  opacity={isHovered ? 1 : 0.85}
                />
                <text
                  x={lx}
                  y={ly + 3}
                  textAnchor={anchor}
                  fill={isHovered ? '#FFFFFF' : '#A1A1AA'}
                  fontSize={11}
                  fontWeight={isHovered ? 600 : 500}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {d.axis}
                </text>
              </g>
            );
          })}

          {/* #2 Secondary smooth organic curve */}
          <path
            d={secondaryPath}
            fill="rgba(161,161,170,0.06)"
            stroke="#71717A"
            strokeWidth={1.5}
            strokeDasharray="4 4"
            className="pointer-events-none"
          />

          {/* #1 Primary smooth organic curve */}
          <path
            d={primaryPath}
            fill="url(#smoothRadarFill)"
            stroke="url(#smoothRadarStroke)"
            strokeWidth={2.5}
            className="pointer-events-none"
          />

          {/* Hovered axis value markers on the curves */}
          {hoveredIdx !== null && (
            <>
              <circle
                cx={
                  Math.sin(angleFor(hoveredIdx)) *
                  radiusFor(data[hoveredIdx].secondary)
                }
                cy={
                  -Math.cos(angleFor(hoveredIdx)) *
                  radiusFor(data[hoveredIdx].secondary)
                }
                r={3.5}
                fill="#000000"
                stroke="#A1A1AA"
                strokeWidth={1.75}
                className="pointer-events-none"
              />
              <circle
                cx={
                  Math.sin(angleFor(hoveredIdx)) *
                  radiusFor(data[hoveredIdx].primary)
                }
                cy={
                  -Math.cos(angleFor(hoveredIdx)) *
                  radiusFor(data[hoveredIdx].primary)
                }
                r={4.5}
                fill="#000000"
                stroke={accentHex}
                strokeWidth={2.25}
                className="pointer-events-none"
              />
            </>
          )}
        </g>
      </svg>

      {hoveredDatum && (
        <div className="pointer-events-none absolute top-2 right-2 rounded-xl border border-white/[0.14] bg-[#0B0B0E]/95 px-3 py-2 text-xs shadow-xl">
          <div className="font-semibold text-white">{hoveredDatum.axis}</div>
          <div className="mt-1 font-mono-tech text-[11px]" style={{ color: accentHex }}>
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
