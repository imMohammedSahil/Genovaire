import { useEffect, useMemo, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import { ExplainResponse } from '../../api/client';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';

interface Props {
  explain: ExplainResponse | null;
  loading: boolean;
}

interface SelectedNodeInfo {
  id: string;
  label: string;
  type: string;
  score?: number;
}

const ORIGIN_COLORS = ['#22C55E', '#38BDF8', '#F59E0B', '#F43F5E'];

function formatImpact(score?: number): string {
  if (score === undefined || Number.isNaN(score)) return '—';
  return score.toFixed(3);
}

/**
 * Node-based workflow pipeline SVG + HTML card canvas inspired by dark-mode
 * signal-routing diagrams (Gene Triggers -> Cell Pathways -> Cancer Origin Decision).
 */
function PathwayWorkflowCanvas({
  explain,
  selectedId,
  hoveredId,
  onSelect,
  onHover,
}: {
  explain: ExplainResponse;
  selectedId: string | null;
  hoveredId: string | null;
  onSelect: (node: SelectedNodeInfo | null) => void;
  onHover: (id: string | null) => void;
}) {
  const activeId = hoveredId ?? selectedId;

  const { geneNodes, pathwayNodes, originNodes, edges } = useMemo(() => {
    const rawNodes = explain.cytoscape_nodes ?? [];
    const rawEdges = explain.cytoscape_edges ?? [];

    const genes = rawNodes
      .filter((n) => n.data.type === 'gene')
      .sort((a, b) => (b.data.score ?? 0) - (a.data.score ?? 0))
      .slice(0, 4);

    const pathways = rawNodes
      .filter((n) => n.data.type === 'pathway')
      .sort((a, b) => (b.data.score ?? 0) - (a.data.score ?? 0))
      .slice(0, 4);

    const origins = rawNodes
      .filter((n) => n.data.type === 'origin')
      .sort((a, b) => (b.data.score ?? 0) - (a.data.score ?? 0))
      .slice(0, 4);

    const visibleIds = new Set([
      ...genes.map((n) => n.data.id),
      ...pathways.map((n) => n.data.id),
      ...origins.map((n) => n.data.id),
    ]);

    const filteredEdges = rawEdges
      .map((e) => e.data)
      .filter((e) => visibleIds.has(e.source) && visibleIds.has(e.target));

    return {
      geneNodes: genes.map((n) => n.data),
      pathwayNodes: pathways.map((n) => n.data),
      originNodes: origins.map((n) => n.data),
      edges: filteredEdges,
    };
  }, [explain]);

  // Fixed SVG coordinate system (1120 x 540) aligned with 3-column card layout
  const W = 1120;
  const H = 540;
  const cardW = 248;

  const colX = {
    gene: 32,
    pathway: 436,
    origin: 836,
  };

  const layoutColumn = <T extends { id: string }>(
    items: T[],
    x: number,
    cardH: number,
    gap: number
  ) => {
    const totalH = items.length * cardH + Math.max(0, items.length - 1) * gap;
    const startY = Math.max(24, (H - totalH) / 2);
    return items.map((item, idx) => {
      const y = startY + idx * (cardH + gap);
      return {
        item,
        x,
        y,
        w: cardW,
        h: cardH,
        inX: x,
        inY: y + cardH / 2,
        outX: x + cardW,
        outY: y + cardH / 2,
      };
    });
  };

  const geneLayout = layoutColumn(geneNodes, colX.gene, 102, 22);
  const pathwayLayout = layoutColumn(pathwayNodes, colX.pathway, 102, 22);
  const originLayout = layoutColumn(originNodes, colX.origin, 118, 28);

  const posMap = new Map<
    string,
    { inX: number; inY: number; outX: number; outY: number }
  >();
  [...geneLayout, ...pathwayLayout, ...originLayout].forEach((n) => {
    posMap.set(n.item.id, {
      inX: n.inX,
      inY: n.inY,
      outX: n.outX,
      outY: n.outY,
    });
  });

  const connectedToActive = useMemo(() => {
    if (!activeId) return null;
    const set = new Set<string>([activeId]);
    edges.forEach((e) => {
      if (e.source === activeId) set.add(e.target);
      if (e.target === activeId) set.add(e.source);
    });
    return set;
  }, [activeId, edges]);

  const maxEdgeWeight = Math.max(
    ...edges.map((e) => Math.abs(e.weight || 0)),
    0.001
  );

  // Origin index lookup for color-coded right-hand decision branches
  const originColorMap = new Map<string, string>();
  originLayout.forEach((o, i) => {
    originColorMap.set(o.item.id, ORIGIN_COLORS[i % ORIGIN_COLORS.length]);
  });

  const countLinks = (id: string) =>
    edges.filter((e) => e.source === id || e.target === id).length;

  return (
    <div
      className="relative w-full overflow-x-auto rounded-2xl border border-white/[0.10] bg-[#040406]"
      style={{
        backgroundImage:
          'radial-gradient(circle, rgba(255,255,255,0.11) 1px, transparent 1px)',
        backgroundSize: '20px 20px',
      }}
    >
      <div className="relative min-w-[960px]" style={{ height: `${H}px` }}>
        {/* Column stage pills */}
        <div className="pointer-events-none absolute top-3.5 left-8 right-8 flex justify-between text-[11px] font-mono-tech uppercase tracking-widest text-zinc-500">
          <span className="rounded-full border border-white/[0.10] bg-black/80 px-2.5 py-0.5 text-sky-300">
            01 · Mutated Genes
          </span>
          <span className="rounded-full border border-white/[0.10] bg-black/80 px-2.5 py-0.5 text-zinc-300">
            02 · Cell Pathways
          </span>
          <span className="rounded-full border border-white/[0.10] bg-black/80 px-2.5 py-0.5 text-emerald-300">
            03 · Cancer Origin
          </span>
        </div>

        {/* SVG Bezier Wires */}
        <svg
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-0 h-full w-full"
        >
          {edges.map((edge, idx) => {
            const src = posMap.get(edge.source);
            const tgt = posMap.get(edge.target);
            if (!src || !tgt) return null;

            const dx = Math.abs(tgt.inX - src.outX) * 0.52;
            const d = `M ${src.outX} ${src.outY} C ${src.outX + dx} ${src.outY}, ${
              tgt.inX - dx
            } ${tgt.inY}, ${tgt.inX} ${tgt.inY}`;

            const isHighlighted =
              !activeId ||
              edge.source === activeId ||
              edge.target === activeId;
            const normW = Math.min(1, Math.abs(edge.weight || 0) / maxEdgeWeight);

            const originColor = originColorMap.get(edge.target);
            const strokeColor = originColor
              ? originColor
              : isHighlighted
              ? '#E4E4E7'
              : '#3F3F46';

            return (
              <g
                key={`${edge.source}-${edge.target}-${idx}`}
                style={{
                  opacity: activeId ? (isHighlighted ? 0.95 : 0.14) : 0.72,
                  transition: 'opacity 180ms ease',
                }}
              >
                <path
                  d={d}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={1.6 + normW * 2.4}
                  strokeLinecap="round"
                />
                {/* Start & End Port Dots */}
                <circle
                  cx={src.outX}
                  cy={src.outY}
                  r={3.5}
                  fill="#09090B"
                  stroke={strokeColor}
                  strokeWidth={1.75}
                />
                <circle
                  cx={tgt.inX}
                  cy={tgt.inY}
                  r={3.5}
                  fill="#09090B"
                  stroke={strokeColor}
                  strokeWidth={1.75}
                />
              </g>
            );
          })}
        </svg>

        {/* Stage 1: Gene Trigger Cards */}
        {geneLayout.map(({ item, x, y, w, h }) => {
          const isSelected = selectedId === item.id;
          const isHovered = hoveredId === item.id;
          const isFilled = isHovered || isSelected;
          const dimmed =
            connectedToActive !== null && !connectedToActive.has(item.id);
          return (
            <button
              key={item.id}
              type="button"
              onClick={() =>
                onSelect(
                  isSelected
                    ? null
                    : {
                        id: item.id,
                        label: item.label,
                        type: 'gene',
                        score: item.score,
                      }
                )
              }
              onMouseEnter={() => onHover(item.id)}
              onMouseLeave={() => onHover(null)}
              style={{
                left: `${(x / W) * 100}%`,
                top: `${y}px`,
                width: `${(w / W) * 100}%`,
                height: `${h}px`,
                opacity: dimmed ? 0.3 : 1,
                backgroundColor: isFilled ? '#38BDF8' : '#09090C',
                borderColor: isFilled ? '#38BDF8' : 'rgba(255,255,255,0.14)',
              }}
              className="absolute flex flex-col justify-between rounded-xl border p-3 text-left transition-all duration-150"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className={`h-2 w-2 shrink-0 rounded-full ${
                      isFilled ? 'bg-black' : 'bg-sky-400'
                    }`}
                  />
                  <span
                    className={`truncate font-mono-tech text-xs font-semibold ${
                      isFilled ? 'text-black' : 'text-white'
                    }`}
                  >
                    {item.label}
                  </span>
                </div>
                <span
                  className={`text-[10px] font-mono-tech uppercase tracking-wider ${
                    isFilled ? 'text-black/70 font-semibold' : 'text-zinc-500'
                  }`}
                >
                  Gene
                </span>
              </div>

              <div
                className={`rounded-lg border px-2.5 py-1.5 text-[11px] space-y-1 ${
                  isFilled
                    ? 'border-black/15 bg-black/10'
                    : 'border-white/[0.07] bg-black/50'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className={isFilled ? 'text-black/75' : 'text-zinc-500'}>
                    Impact
                  </span>
                  <span
                    className={`font-mono-tech font-medium ${
                      isFilled ? 'text-black' : 'text-sky-300'
                    }`}
                  >
                    {formatImpact(item.score)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className={isFilled ? 'text-black/75' : 'text-zinc-500'}>
                    Connections
                  </span>
                  <span
                    className={`font-mono-tech ${
                      isFilled ? 'text-black font-medium' : 'text-zinc-200'
                    }`}
                  >
                    {countLinks(item.id)} pathways
                  </span>
                </div>
              </div>
            </button>
          );
        })}

        {/* Stage 2: Pathway Processor Cards */}
        {pathwayLayout.map(({ item, x, y, w, h }) => {
          const isSelected = selectedId === item.id;
          const isHovered = hoveredId === item.id;
          const isFilled = isHovered || isSelected;
          const dimmed =
            connectedToActive !== null && !connectedToActive.has(item.id);
          return (
            <button
              key={item.id}
              type="button"
              onClick={() =>
                onSelect(
                  isSelected
                    ? null
                    : {
                        id: item.id,
                        label: item.label,
                        type: 'pathway',
                        score: item.score,
                      }
                )
              }
              onMouseEnter={() => onHover(item.id)}
              onMouseLeave={() => onHover(null)}
              style={{
                left: `${(x / W) * 100}%`,
                top: `${y}px`,
                width: `${(w / W) * 100}%`,
                height: `${h}px`,
                opacity: dimmed ? 0.3 : 1,
                backgroundColor: isFilled ? '#FFFFFF' : '#09090C',
                borderColor: isFilled ? '#FFFFFF' : 'rgba(255,255,255,0.14)',
              }}
              className="absolute flex flex-col justify-between rounded-xl border p-3 text-left transition-all duration-150"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className={`h-2 w-2 shrink-0 rounded-sm ${
                      isFilled ? 'bg-black' : 'bg-zinc-200'
                    }`}
                  />
                  <span
                    className={`truncate text-xs font-semibold ${
                      isFilled ? 'text-black' : 'text-white'
                    }`}
                  >
                    {item.label}
                  </span>
                </div>
                <span
                  className={`text-[10px] font-mono-tech uppercase tracking-wider ${
                    isFilled ? 'text-black/70 font-semibold' : 'text-zinc-500'
                  }`}
                >
                  Pathway
                </span>
              </div>

              <div
                className={`rounded-lg border px-2.5 py-1.5 text-[11px] space-y-1 ${
                  isFilled
                    ? 'border-black/15 bg-black/10'
                    : 'border-white/[0.07] bg-black/50'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className={isFilled ? 'text-black/75' : 'text-zinc-500'}>
                    Signal Weight
                  </span>
                  <span
                    className={`font-mono-tech font-medium ${
                      isFilled ? 'text-black' : 'text-white'
                    }`}
                  >
                    {formatImpact(item.score)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className={isFilled ? 'text-black/75' : 'text-zinc-500'}>
                    Active Links
                  </span>
                  <span
                    className={`font-mono-tech ${
                      isFilled ? 'text-black font-medium' : 'text-zinc-300'
                    }`}
                  >
                    {countLinks(item.id)} edges
                  </span>
                </div>
              </div>
            </button>
          );
        })}

        {/* Stage 3: Origin Decision Cards */}
        {originLayout.map(({ item, x, y, w, h }, idx) => {
          const isSelected = selectedId === item.id;
          const isHovered = hoveredId === item.id;
          const isFilled = isHovered || isSelected;
          const dimmed =
            connectedToActive !== null && !connectedToActive.has(item.id);
          const color = ORIGIN_COLORS[idx % ORIGIN_COLORS.length];
          const isPrimary =
            item.label === explain.predicted_origin || idx === 0;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() =>
                onSelect(
                  isSelected
                    ? null
                    : {
                        id: item.id,
                        label: item.label,
                        type: 'origin',
                        score: item.score,
                      }
                )
              }
              onMouseEnter={() => onHover(item.id)}
              onMouseLeave={() => onHover(null)}
              style={{
                left: `${(x / W) * 100}%`,
                top: `${y}px`,
                width: `${(w / W) * 100}%`,
                height: `${h}px`,
                opacity: dimmed ? 0.3 : 1,
                backgroundColor: isFilled ? color : '#0A0A0D',
                borderColor: isFilled ? color : 'rgba(255,255,255,0.16)',
              }}
              className="absolute flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all duration-150"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="h-2.5 w-2.5 shrink-0 rotate-45 rounded-[2px]"
                    style={{ backgroundColor: isFilled ? '#000000' : color }}
                  />
                  <span
                    className={`truncate text-xs font-semibold ${
                      isFilled ? 'text-black' : 'text-white'
                    }`}
                  >
                    {item.label}
                  </span>
                </div>
                <span
                  className="rounded-full px-2 py-0.5 text-[10px] font-mono-tech uppercase font-semibold"
                  style={
                    isFilled
                      ? {
                          color: '#000000',
                          backgroundColor: 'rgba(0,0,0,0.14)',
                        }
                      : {
                          color,
                          backgroundColor: `${color}1A`,
                        }
                  }
                >
                  {isPrimary ? 'Top Match' : 'Candidate'}
                </span>
              </div>

              <div
                className={`rounded-lg border px-2.5 py-2 text-[11px] space-y-1 ${
                  isFilled
                    ? 'border-black/15 bg-black/10'
                    : 'border-white/[0.07] bg-black/55'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className={isFilled ? 'text-black/75' : 'text-zinc-500'}>
                    Origin Score
                  </span>
                  <span
                    className="font-mono-tech font-medium"
                    style={{ color: isFilled ? '#000000' : color }}
                  >
                    {item.score !== undefined
                      ? `${(item.score * 100).toFixed(1)}%`
                      : 'Matched'}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className={isFilled ? 'text-black/75' : 'text-zinc-500'}>
                    Input Pathways
                  </span>
                  <span
                    className={`font-mono-tech ${
                      isFilled ? 'text-black font-medium' : 'text-zinc-200'
                    }`}
                  >
                    {countLinks(item.id)} active
                  </span>
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

/**
 * Interactive Cytoscape graph fallback / toggle for pan, zoom, and free node inspection.
 */
function CytoscapeEvidenceCanvas({
  explain,
  onSelect,
}: {
  explain: ExplainResponse;
  onSelect: (node: SelectedNodeInfo | null) => void;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const elements = [
      ...explain.cytoscape_nodes.map((n) => ({ data: { ...n.data } })),
      ...explain.cytoscape_edges.map((e, idx) => ({
        data: { id: `e-${idx}`, ...e.data },
      })),
    ];

    const cy = cytoscape({
      container: containerRef.current,
      elements,
      style: [
        {
          selector: 'node',
          style: {
            label: 'data(label)',
            color: '#f4f4f5',
            'font-size': '11px',
            'font-weight': 600,
            'text-valign': 'bottom',
            'text-margin-y': 6,
            'text-outline-color': '#000000',
            'text-outline-width': 2,
            width: 30,
            height: 30,
          },
        },
        {
          selector: 'node[type="gene"]',
          style: {
            'background-color': '#38bdf8',
            'border-color': '#bae6fd',
            'border-width': 2,
            shape: 'ellipse',
          },
        },
        {
          selector: 'node[type="pathway"]',
          style: {
            'background-color': '#e4e4e7',
            'border-color': '#ffffff',
            'border-width': 2,
            shape: 'round-rectangle',
            width: 36,
            height: 30,
          },
        },
        {
          selector: 'node[type="origin"]',
          style: {
            'background-color': '#22c55e',
            'border-color': '#bbf7d0',
            'border-width': 3,
            shape: 'diamond',
            width: 46,
            height: 46,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 'mapData(weight, 0, 1, 1.5, 4.5)',
            'line-color': '#52525b',
            'target-arrow-color': '#a1a1aa',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
            opacity: 0.8,
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-color': '#f59e0b',
            'border-width': 4,
          },
        },
      ],
      layout: {
        name: 'breadthfirst',
        directed: true,
        padding: 32,
        spacingFactor: 1.3,
      },
    });

    cy.on('tap', 'node', (evt) => {
      const d = evt.target.data();
      onSelect({
        id: d.id,
        label: d.label,
        type: d.type,
        score: typeof d.score === 'number' ? d.score : undefined,
      });
    });

    return () => {
      cy.destroy();
    };
  }, [explain, onSelect]);

  return (
    <div
      ref={containerRef}
      className="h-[540px] w-full rounded-2xl border border-white/[0.10] bg-[#040406]"
    />
  );
}

export function PathwayNetwork({ explain, loading }: Props) {
  const [viewMode, setViewMode] = useState<'workflow' | 'graph'>('workflow');
  const [selectedNode, setSelectedNode] = useState<SelectedNodeInfo | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  useEffect(() => {
    setSelectedNode(null);
    setHoveredId(null);
  }, [explain]);

  if (loading) {
    return (
      <div className="py-24 text-center text-sm text-zinc-400">
        Building gene-to-pathway signal network...
      </div>
    );
  }

  if (!explain) {
    return (
      <div className="py-24 text-center text-sm text-zinc-500">
        Analyze a sample first to explore how mutated genes activate cell pathways.
      </div>
    );
  }

  const pathwayData = explain.top_pathways.slice(0, 8).map((p, idx) => ({
    name: p.pathway,
    score: Number(Math.abs(p.score).toFixed(4)),
    isTop: idx === 0,
  }));

  const geneData = explain.top_genes.slice(0, 8).map((g, idx) => ({
    name: g.gene,
    score: Number(Math.abs(g.score).toFixed(4)),
    isTop: idx === 0,
  }));

  const sortedEdges = [...explain.cytoscape_edges]
    .map((e) => e.data)
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, 12);

  const nodeLabelById = new Map(
    explain.cytoscape_nodes.map((n) => [n.data.id, n.data])
  );

  const activeNodeLinks = selectedNode
    ? explain.cytoscape_edges
        .map((e) => e.data)
        .filter(
          (e) => e.source === selectedNode.id || e.target === selectedNode.id
        )
    : [];

  return (
    <div className="w-full space-y-2">
      {/* 01 · Signal Flow Pipeline */}
      <section className="px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div className="flex items-start gap-4">
            <span className="mt-1 font-mono-tech text-xs text-zinc-500">01</span>
            <div>
              <h2 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
                Signal Flow Network
              </h2>
              <p className="mt-1 text-sm text-zinc-400">
                How mutated genes trigger cell pathways to point toward{' '}
                <span className="font-medium text-white">
                  {explain.predicted_origin}
                </span>
                .
              </p>
            </div>
          </div>

          <div className="inline-flex rounded-full border border-white/[0.12] bg-[#0A0A0D] p-1">
            <button
              type="button"
              onClick={() => setViewMode('workflow')}
              className={`rounded-full px-3.5 py-1 text-xs font-medium transition-colors ${
                viewMode === 'workflow'
                  ? 'bg-white text-black'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              Flow Canvas
            </button>
            <button
              type="button"
              onClick={() => setViewMode('graph')}
              className={`rounded-full px-3.5 py-1 text-xs font-medium transition-colors ${
                viewMode === 'graph'
                  ? 'bg-white text-black'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              Interactive Graph
            </button>
          </div>
        </div>

        {viewMode === 'workflow' ? (
          <PathwayWorkflowCanvas
            explain={explain}
            selectedId={selectedNode?.id ?? null}
            hoveredId={hoveredId}
            onSelect={setSelectedNode}
            onHover={setHoveredId}
          />
        ) : (
          <CytoscapeEvidenceCanvas explain={explain} onSelect={setSelectedNode} />
        )}

        {/* Selected Node Detail Strip */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] pt-4 text-xs">
          {selectedNode ? (
            <>
              <div className="flex flex-wrap items-center gap-3">
                <span className="rounded-full border border-white/[0.14] px-2.5 py-0.5 font-mono-tech uppercase text-zinc-300">
                  {selectedNode.type}
                </span>
                <span className="text-sm font-semibold text-white">
                  {selectedNode.label}
                </span>
                {selectedNode.score !== undefined && (
                  <span className="font-mono-tech text-sky-300">
                    Impact {selectedNode.score.toFixed(4)}
                  </span>
                )}
                <span className="text-zinc-500">
                  · {activeNodeLinks.length} connected edges
                </span>
              </div>
              <button
                type="button"
                onClick={() => setSelectedNode(null)}
                className="text-zinc-400 hover:text-white"
              >
                Clear selection
              </button>
            </>
          ) : (
            <span className="text-zinc-500">
              {viewMode === 'workflow'
                ? 'Hover or click any node card to trace its active signal path.'
                : 'Click any node to inspect its score, or drag and scroll to explore.'}
            </span>
          )}
        </div>
      </section>

      {/* 02 · Pathway & Gene Impact Comparison */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-8 flex items-start gap-4">
          <span className="mt-1 font-mono-tech text-xs text-zinc-500">02</span>
          <div>
            <h2 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              Top Pathways &amp; Driver Genes
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              Strongest biological pathways and mutated genes driving this prediction.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-10 lg:grid-cols-2">
          {/* Left: Top Pathways Bar Chart */}
          <div>
            <div className="mb-4 flex items-baseline justify-between">
              <h3 className="text-sm font-medium text-zinc-200">
                Most Active Cell Pathways
              </h3>
              <span className="font-mono-tech text-xs text-zinc-500">
                {pathwayData.length} shown
              </span>
            </div>
            <div className="h-[280px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={pathwayData}
                  layout="vertical"
                  margin={{ top: 4, right: 24, left: 8, bottom: 4 }}
                >
                  <XAxis
                    type="number"
                    tick={{ fill: '#71717a', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={150}
                    tick={{ fill: '#e4e4e7', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.04)' }}
                    contentStyle={{
                      backgroundColor: '#09090b',
                      border: '1px solid rgba(255,255,255,0.14)',
                      borderRadius: '10px',
                      fontSize: '12px',
                      color: '#fff',
                    }}
                  />
                  <Bar dataKey="score" radius={[0, 8, 8, 0]} barSize={18}>
                    {pathwayData.map((entry, idx) => (
                      <Cell
                        key={entry.name}
                        fill={idx === 0 ? '#22C55E' : '#3F3F46'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Right: Top Genes Bar Chart */}
          <div>
            <div className="mb-4 flex items-baseline justify-between">
              <h3 className="text-sm font-medium text-zinc-200">
                Top Mutated Genes
              </h3>
              <span className="font-mono-tech text-xs text-zinc-500">
                {geneData.length} shown
              </span>
            </div>
            <div className="h-[280px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={geneData}
                  layout="vertical"
                  margin={{ top: 4, right: 24, left: 8, bottom: 4 }}
                >
                  <XAxis
                    type="number"
                    tick={{ fill: '#71717a', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={90}
                    tick={{ fill: '#e4e4e7', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.04)' }}
                    contentStyle={{
                      backgroundColor: '#09090b',
                      border: '1px solid rgba(255,255,255,0.14)',
                      borderRadius: '10px',
                      fontSize: '12px',
                      color: '#fff',
                    }}
                  />
                  <Bar dataKey="score" radius={[0, 8, 8, 0]} barSize={18}>
                    {geneData.map((entry, idx) => (
                      <Cell
                        key={entry.name}
                        fill={idx === 0 ? '#38BDF8' : '#3F3F46'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </section>

      {/* 03 · Strongest Signal Links */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-8 flex items-start gap-4">
          <span className="mt-1 font-mono-tech text-xs text-zinc-500">03</span>
          <div>
            <h2 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              Strongest Signal Connections
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              Individual gene-to-pathway and pathway-to-origin link weights.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-x-10 gap-y-4 sm:grid-cols-2 lg:grid-cols-3">
          {sortedEdges.map((edge, idx) => {
            const src = nodeLabelById.get(edge.source);
            const tgt = nodeLabelById.get(edge.target);
            const maxW = Math.max(
              ...sortedEdges.map((x) => Math.abs(x.weight)),
              0.001
            );
            const pct = Math.min(100, (Math.abs(edge.weight) / maxW) * 100);
            return (
              <div
                key={`${edge.source}-${edge.target}-${idx}`}
                className="border-b border-white/[0.07] pb-3"
              >
                <div className="mb-1.5 flex items-center justify-between gap-2 text-xs">
                  <span className="truncate text-zinc-200">
                    <span className="font-medium text-white">
                      {src?.label ?? edge.source}
                    </span>{' '}
                    <span className="text-zinc-500">→</span>{' '}
                    <span className="text-zinc-300">
                      {tgt?.label ?? edge.target}
                    </span>
                  </span>
                  <span className="shrink-0 font-mono-tech text-zinc-400">
                    {edge.weight.toFixed(3)}
                  </span>
                </div>
                <div className="h-1 w-full overflow-hidden rounded-full bg-white/[0.07]">
                  <div
                    className="h-full rounded-full bg-zinc-200"
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
