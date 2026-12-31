import { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { ExplainResponse } from '../../api/client';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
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

const ACCENT_HEX = '#34D399';
const ORIGIN_COLORS = [ACCENT_HEX, '#A1A1AA', '#71717A', '#52525B'];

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
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [canvasScale, setCanvasScale] = useState<number>(1);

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

  // Fixed SVG coordinate system (1120 x 440) scaled to fit both width and viewport height
  const W = 1120;
  const H = 440;
  const cardW = 256;

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const update = () => {
      const cw = el.clientWidth;
      const maxH = Math.max(280, window.innerHeight - 250);
      if (cw > 0) setCanvasScale(Math.min(1, cw / W, maxH / H));
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    window.addEventListener('resize', update);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', update);
    };
  }, []);

  const colX = {
    gene: 32,
    pathway: 432,
    origin: 832,
  };

  const layoutColumn = <T extends { id: string }>(
    items: T[],
    x: number,
    cardH: number,
    gap: number
  ) => {
    const totalH = items.length * cardH + Math.max(0, items.length - 1) * gap;
    const startY = Math.max(46, 38 + (H - 38 - totalH) / 2);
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

  const geneLayout = layoutColumn(geneNodes, colX.gene, 82, 16);
  const pathwayLayout = layoutColumn(pathwayNodes, colX.pathway, 82, 16);
  const originLayout = layoutColumn(originNodes, colX.origin, 88, 16);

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
      ref={wrapRef}
      className="relative w-full overflow-hidden rounded-xl bg-[#040406]"
      style={{
        height: `${Math.round(H * canvasScale)}px`,
        backgroundImage:
          'radial-gradient(circle, rgba(255,255,255,0.06) 1px, transparent 1px)',
        backgroundSize: '24px 24px',
      }}
    >
      <div
        className="mx-auto flex justify-center"
        style={{
          width: `${Math.round(W * canvasScale)}px`,
          height: `${Math.round(H * canvasScale)}px`,
        }}
      >
      <div
        className="relative shrink-0 origin-top-left"
        style={{
          width: `${W}px`,
          height: `${H}px`,
          transform: `scale(${canvasScale})`,
        }}
      >
        {/* Clean column headers */}
        <div className="pointer-events-none absolute top-4 left-8 right-8 grid grid-cols-3 font-mono-tech text-[11px] font-semibold uppercase tracking-[0.16em] text-zinc-400">
          <span>Mutated Genes</span>
          <span className="text-center">Cell Pathways</span>
          <span className="text-right">Cancer Origins</span>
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

            const isOutgoing = Boolean(activeId && edge.source === activeId);
            const isIncoming = Boolean(activeId && edge.target === activeId);
            const isHighlighted = !activeId || isOutgoing || isIncoming;
            const normW = Math.min(1, Math.abs(edge.weight || 0) / maxEdgeWeight);

            const isTopOriginEdge = originLayout[0]?.item.id === edge.target;
            const strokeColor = activeId
              ? isOutgoing || isIncoming
                ? ACCENT_HEX
                : '#27272A'
              : isTopOriginEdge
                ? ACCENT_HEX
                : 'rgba(255,255,255,0.22)';

            return (
              <g
                key={`${edge.source}-${edge.target}-${idx}`}
                style={{
                  opacity: activeId ? (isHighlighted ? 0.95 : 0.12) : isTopOriginEdge ? 0.85 : 0.55,
                  transition: 'opacity 180ms ease',
                }}
              >
                <path
                  d={d}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={isTopOriginEdge || (activeId && isHighlighted) ? 1.8 + normW * 2.2 : 1.1 + normW * 1.4}
                  strokeLinecap="round"
                />
                {/* Start & End Port Dots */}
                <circle
                  cx={src.outX}
                  cy={src.outY}
                  r={3}
                  fill="#040406"
                  stroke={strokeColor}
                  strokeWidth={1.5}
                />
                <circle
                  cx={tgt.inX}
                  cy={tgt.inY}
                  r={3}
                  fill="#040406"
                  stroke={strokeColor}
                  strokeWidth={1.5}
                />
              </g>
            );
          })}
        </svg>

        {/* Stage 1: Gene Trigger Cards */}
        {geneLayout.map(({ item, x, y, w, h }, idx) => {
          const isSelected = selectedId === item.id;
          const isHovered = hoveredId === item.id;
          const isFilled = isHovered || isSelected;
          const isTopGene = idx === 0;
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
                opacity: dimmed ? 0.24 : 1,
                backgroundColor: isFilled ? ACCENT_HEX : '#0A0A0C',
                borderColor: isFilled
                  ? ACCENT_HEX
                  : isTopGene
                    ? 'rgba(52,211,153,0.85)'
                    : 'rgba(255,255,255,0.12)',
              }}
              className={`absolute flex flex-col justify-between rounded-xl p-3.5 text-left transition-all duration-150 cursor-pointer ${
                isTopGene ? 'border-2' : 'border'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`truncate font-mono-tech text-sm font-bold tracking-tight ${
                    isFilled ? 'text-black' : 'text-white'
                  }`}
                >
                  {item.label}
                </span>
                <span
                  className={`font-mono-tech text-xs font-bold tabular-nums ${
                    isFilled ? 'text-black' : isTopGene ? 'text-emerald-400' : 'text-zinc-300'
                  }`}
                >
                  {formatImpact(item.score)}
                </span>
              </div>

              <div className="flex items-center justify-between border-t pt-2.5 text-[11px]"
                style={{ borderColor: isFilled ? 'rgba(0,0,0,0.14)' : 'rgba(255,255,255,0.08)' }}
              >
                <span className={isFilled ? 'text-black/70 font-medium' : 'text-zinc-500'}>
                  Gene · {countLinks(item.id)} pathways
                </span>
                <span className={`font-mono-tech text-[10px] uppercase tracking-wider ${isFilled ? 'text-black/75 font-semibold' : 'text-zinc-500'}`}>
                  #{idx + 1}
                </span>
              </div>
            </button>
          );
        })}

        {/* Stage 2: Pathway Processor Cards */}
        {pathwayLayout.map(({ item, x, y, w, h }, idx) => {
          const isSelected = selectedId === item.id;
          const isHovered = hoveredId === item.id;
          const isFilled = isHovered || isSelected;
          const isTopPathway = idx === 0;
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
                opacity: dimmed ? 0.24 : 1,
                backgroundColor: isFilled ? '#FFFFFF' : '#0A0A0C',
                borderColor: isFilled
                  ? '#FFFFFF'
                  : isTopPathway
                    ? 'rgba(255,255,255,0.32)'
                    : 'rgba(255,255,255,0.12)',
              }}
              className="absolute flex flex-col justify-between rounded-xl border p-3.5 text-left transition-all duration-150 cursor-pointer"
            >
              <div className="flex items-start justify-between gap-2">
                <span
                  className={`line-clamp-1 text-sm font-semibold leading-tight ${
                    isFilled ? 'text-black' : 'text-white'
                  }`}
                >
                  {item.label}
                </span>
                <span
                  className={`shrink-0 font-mono-tech text-xs font-bold tabular-nums ${
                    isFilled ? 'text-black' : 'text-zinc-200'
                  }`}
                >
                  {formatImpact(item.score)}
                </span>
              </div>

              <div className="flex items-center justify-between border-t pt-2.5 text-[11px]"
                style={{ borderColor: isFilled ? 'rgba(0,0,0,0.14)' : 'rgba(255,255,255,0.08)' }}
              >
                <span className={isFilled ? 'text-black/70 font-medium' : 'text-zinc-500'}>
                  Pathway · {countLinks(item.id)} links
                </span>
                <span className={`font-mono-tech text-[10px] uppercase tracking-wider ${isFilled ? 'text-black/75 font-semibold' : 'text-zinc-500'}`}>
                  #{idx + 1}
                </span>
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
          const isPrimary =
            item.label === explain.predicted_origin || idx === 0;
          const accent = isPrimary ? ACCENT_HEX : '#E4E4E7';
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
                opacity: dimmed ? 0.24 : 1,
                backgroundColor: isFilled ? accent : '#0A0A0C',
                borderColor: isFilled
                  ? accent
                  : isPrimary
                    ? 'rgba(52,211,153,0.85)'
                    : 'rgba(255,255,255,0.12)',
              }}
              className={`absolute flex flex-col justify-between rounded-xl p-3.5 text-left transition-all duration-150 cursor-pointer ${
                isPrimary ? 'border-2' : 'border'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <span
                  className={`truncate text-sm font-semibold ${
                    isFilled ? 'text-black' : 'text-white'
                  }`}
                >
                  {item.label}
                </span>
                <span
                  className={`shrink-0 rounded px-1.5 py-0.5 font-mono-tech text-[9px] font-semibold uppercase tracking-[0.12em] ${
                    isFilled
                      ? 'bg-black/15 text-black'
                      : isPrimary
                        ? 'bg-emerald-500/15 text-emerald-400'
                        : 'bg-white/[0.06] text-zinc-400'
                  }`}
                >
                  {isPrimary ? 'Top' : `#${idx + 1}`}
                </span>
              </div>

              <div className="flex items-baseline justify-between border-t pt-2.5"
                style={{ borderColor: isFilled ? 'rgba(0,0,0,0.14)' : 'rgba(255,255,255,0.08)' }}
              >
                <span className={`text-[11px] ${isFilled ? 'text-black/70 font-medium' : 'text-zinc-500'}`}>
                  {countLinks(item.id)} active inputs
                </span>
                <span
                  className="font-mono-tech text-lg font-bold leading-none tabular-nums"
                  style={{ color: isFilled ? '#000000' : isPrimary ? ACCENT_HEX : '#FFFFFF' }}
                >
                  {item.score !== undefined
                    ? `${(item.score * 100).toFixed(1)}%`
                    : '—'}
                </span>
              </div>
            </button>
          );
        })}
      </div>
      </div>
    </div>
  );
}

interface OrbitalNodeData {
  id: string;
  label: string;
  type: 'gene' | 'pathway' | 'origin';
  score?: number;
  position: THREE.Vector3;
  radius: number;
  style: 'core' | 'bright' | 'matte' | 'dotted';
}

function createGlowTexture(): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(
    size / 2,
    size / 2,
    4,
    size / 2,
    size / 2,
    size / 2
  );
  grad.addColorStop(0, 'rgba(255, 255, 255, 0.95)');
  grad.addColorStop(0.28, 'rgba(226, 232, 240, 0.35)');
  grad.addColorStop(0.6, 'rgba(148, 163, 184, 0.08)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function createDottedSphere(radius: number, pointCount = 320): THREE.Points {
  const positions = new Float32Array(pointCount * 3);
  const phi = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < pointCount; i++) {
    const y = 1 - (i / (pointCount - 1)) * 2;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = phi * i;
    positions[i * 3] = Math.cos(theta) * r * radius;
    positions[i * 3 + 1] = y * radius;
    positions[i * 3 + 2] = Math.sin(theta) * r * radius;
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  const mat = new THREE.PointsMaterial({
    color: 0xd4d4d8,
    size: 0.045,
    transparent: true,
    opacity: 0.72,
    sizeAttenuation: true,
  });
  return new THREE.Points(geom, mat);
}

/**
 * Interactive 3D orbital sphere constellation graph inspired by monochrome
 * spatial knowledge networks: central origin core, orbiting pathways & genes,
 * solid/dashed signal vectors, and dotted wireframe spheres.
 */
function OrbitalNetworkGraph({
  explain,
  selectedId,
  onSelect,
}: {
  explain: ExplainResponse;
  selectedId: string | null;
  onSelect: (node: SelectedNodeInfo | null) => void;
}) {
  const graphWrapRef = useRef<HTMLDivElement | null>(null);
  const mountRef = useRef<HTMLDivElement | null>(null);
  const labelsRef = useRef<Map<string, HTMLDivElement>>(new Map());
  const [hoveredNode, setHoveredNode] = useState<string | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const resetTriggerRef = useRef<(() => void) | null>(null);
  const selectedIdRef = useRef<string | null>(selectedId);
  selectedIdRef.current = selectedId;

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(document.fullscreenElement === graphWrapRef.current);
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const toggleFullscreen = () => {
    const el = graphWrapRef.current;
    if (!el) return;
    if (document.fullscreenElement === el) {
      void document.exitFullscreen();
    } else if (el.requestFullscreen) {
      void el.requestFullscreen();
    }
  };

  const graphData = useMemo(() => {
    const rawNodes = explain.cytoscape_nodes ?? [];
    const rawEdges = explain.cytoscape_edges ?? [];

    const origins = rawNodes
      .filter((n) => n.data.type === 'origin')
      .sort((a, b) => (b.data.score ?? 0) - (a.data.score ?? 0));
    const pathways = rawNodes
      .filter((n) => n.data.type === 'pathway')
      .sort((a, b) => (b.data.score ?? 0) - (a.data.score ?? 0))
      .slice(0, 7);
    const genes = rawNodes
      .filter((n) => n.data.type === 'gene')
      .sort((a, b) => (b.data.score ?? 0) - (a.data.score ?? 0))
      .slice(0, 10);

    const nodes: OrbitalNodeData[] = [];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    // Primary predicted origin at center (0, 0, 0)
    const primaryOrigin =
      origins.find((o) => o.data.label === explain.predicted_origin) ??
      origins[0];
    if (primaryOrigin) {
      nodes.push({
        id: primaryOrigin.data.id,
        label: primaryOrigin.data.label,
        type: 'origin',
        score: primaryOrigin.data.score,
        position: new THREE.Vector3(0, 0, 0),
        radius: 0.72,
        style: 'core',
      });
    }

    // Pathways in inner 3D spherical shell (r = 3.2 - 3.9)
    pathways.forEach((p, i) => {
      const t = (i + 0.5) / Math.max(1, pathways.length);
      const y = 1 - 2 * t;
      const rSlice = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * i * 1.4 + 0.5;
      const shellR = 3.25 + (i % 2) * 0.45;
      const score = p.data.score ?? 0.2;
      nodes.push({
        id: p.data.id,
        label: p.data.label,
        type: 'pathway',
        score: p.data.score,
        position: new THREE.Vector3(
          Math.cos(theta) * rSlice * shellR * 1.15,
          y * shellR * 0.72,
          Math.sin(theta) * rSlice * shellR
        ),
        radius: Math.min(0.46, Math.max(0.22, 0.22 + score * 0.35)),
        style: i < 2 ? 'bright' : i % 2 === 0 ? 'matte' : 'dotted',
      });
    });

    // Genes in outer 3D spherical shell (r = 5.4 - 6.6)
    genes.forEach((g, i) => {
      const t = (i + 0.5) / Math.max(1, genes.length);
      const y = 1 - 2 * t;
      const rSlice = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = goldenAngle * (i + 3) * 1.7;
      const shellR = 5.4 + (i % 3) * 0.48;
      const score = g.data.score ?? 0.15;
      nodes.push({
        id: g.data.id,
        label: g.data.label,
        type: 'gene',
        score: g.data.score,
        position: new THREE.Vector3(
          Math.cos(theta) * rSlice * shellR * 1.25,
          y * shellR * 0.68,
          Math.sin(theta) * rSlice * shellR
        ),
        radius: Math.min(0.44, Math.max(0.16, 0.16 + score * 0.45)),
        style: i < 3 ? 'bright' : i % 2 === 0 ? 'dotted' : 'matte',
      });
    });

    // Secondary candidate origins as outer dotted spheres
    origins
      .filter((o) => o.data.id !== primaryOrigin?.data.id)
      .slice(0, 3)
      .forEach((o, i) => {
        const angle = (i / 3) * Math.PI * 2 + 1.1;
        const shellR = 6.2;
        nodes.push({
          id: o.data.id,
          label: o.data.label,
          type: 'origin',
          score: o.data.score,
          position: new THREE.Vector3(
            Math.cos(angle) * shellR,
            (i - 1) * 1.4,
            Math.sin(angle) * shellR * 0.7
          ),
          radius: 0.34,
          style: 'dotted',
        });
      });

    const nodeMap = new Map(nodes.map((n) => [n.id, n]));
    const edges = rawEdges
      .map((e) => e.data)
      .filter((e) => nodeMap.has(e.source) && nodeMap.has(e.target));

    return { nodes, nodeMap, edges };
  }, [explain]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 960;
    const height = container.clientHeight || 540;

    const scene = new THREE.Scene();

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.1, 100);
    const spherical = { theta: 0.45, phi: 1.25, radius: 13.5 };
    const targetSpherical = { theta: 0.45, phi: 1.25, radius: 13.5 };
    const updateCameraPos = () => {
      camera.position.set(
        spherical.radius * Math.sin(spherical.phi) * Math.sin(spherical.theta),
        spherical.radius * Math.cos(spherical.phi),
        spherical.radius * Math.sin(spherical.phi) * Math.cos(spherical.theta)
      );
      camera.lookAt(0, 0, 0);
      camera.updateMatrixWorld(true);
    };
    updateCameraPos();

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    // Subtle studio lighting for pearl-white & matte-grey 3D spheres
    scene.add(new THREE.AmbientLight(0xffffff, 0.45));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.4);
    keyLight.position.set(6, 8, 8);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x94a3b8, 0.65);
    rimLight.position.set(-7, -4, -6);
    scene.add(rimLight);

    const rootGroup = new THREE.Group();
    scene.add(rootGroup);

    // Subtle orbital guide rings (inner = Pathways, outer = Genes)
    const addOrbitRing = (rx: number, rz: number, opacity: number) => {
      const pts: THREE.Vector3[] = [];
      const segs = 96;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * rx, 0, Math.sin(a) * rz));
      }
      const geom = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity,
      });
      rootGroup.add(new THREE.Line(geom, mat));
    };
    addOrbitRing(3.9, 3.3, 0.08);
    addOrbitRing(7.0, 5.6, 0.05);

    // Subtle background starfield dust
    const starCount = 240;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      starPos[i * 3] = (Math.random() - 0.5) * 32;
      starPos[i * 3 + 1] = (Math.random() - 0.5) * 20;
      starPos[i * 3 + 2] = (Math.random() - 0.5) * 26;
    }
    const starGeom = new THREE.BufferGeometry();
    starGeom.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0xffffff,
      size: 0.045,
      transparent: true,
      opacity: 0.38,
    });
    scene.add(new THREE.Points(starGeom, starMat));

    const glowTexture = createGlowTexture();
    const hitMeshes: THREE.Mesh[] = [];
    const nodeGroups = new Map<string, THREE.Group>();

    // Build 3D node spheres
    graphData.nodes.forEach((node) => {
      const group = new THREE.Group();
      group.position.copy(node.position);

      if (node.style === 'core') {
        const coreMat = new THREE.MeshStandardMaterial({
          color: 0xf8fafc,
          emissive: 0xffffff,
          emissiveIntensity: 0.25,
          roughness: 0.22,
          metalness: 0.08,
        });
        const mesh = new THREE.Mesh(
          new THREE.SphereGeometry(node.radius, 40, 40),
          coreMat
        );
        mesh.userData = { node };
        group.add(mesh);
        hitMeshes.push(mesh);

        const spriteMat = new THREE.SpriteMaterial({
          map: glowTexture,
          color: 0x34d399,
          transparent: true,
          opacity: 0.72,
          depthWrite: false,
        });
        const halo = new THREE.Sprite(spriteMat);
        halo.scale.set(node.radius * 5.6, node.radius * 5.6, 1);
        group.add(halo);
      } else if (node.style === 'bright') {
        const mat = new THREE.MeshStandardMaterial({
          color: 0xffffff,
          emissive: 0xe2e8f0,
          emissiveIntensity: 0.32,
          roughness: 0.18,
          metalness: 0.05,
        });
        const mesh = new THREE.Mesh(
          new THREE.SphereGeometry(node.radius, 32, 32),
          mat
        );
        mesh.userData = { node };
        group.add(mesh);
        hitMeshes.push(mesh);

        const halo = new THREE.Sprite(
          new THREE.SpriteMaterial({
            map: glowTexture,
            color: 0xffffff,
            transparent: true,
            opacity: 0.45,
            depthWrite: false,
          })
        );
        halo.scale.set(node.radius * 4.2, node.radius * 4.2, 1);
        group.add(halo);
      } else if (node.style === 'dotted') {
        const dotted = createDottedSphere(node.radius);
        group.add(dotted);
        // Invisible hit sphere for smooth picking
        const hitMesh = new THREE.Mesh(
          new THREE.SphereGeometry(node.radius * 1.15, 16, 16),
          new THREE.MeshBasicMaterial({ visible: false })
        );
        hitMesh.userData = { node };
        group.add(hitMesh);
        hitMeshes.push(hitMesh);
      } else {
        const mat = new THREE.MeshStandardMaterial({
          color: 0x71717a,
          roughness: 0.45,
          metalness: 0.12,
          transparent: true,
          opacity: 0.82,
        });
        const mesh = new THREE.Mesh(
          new THREE.SphereGeometry(node.radius, 28, 28),
          mat
        );
        mesh.userData = { node };
        group.add(mesh);
        hitMeshes.push(mesh);
      }

      rootGroup.add(group);
      nodeGroups.set(node.id, group);
    });

    // Build 3D edge lines (solid white for strong links, dashed for secondary)
    const maxWeight = Math.max(
      ...graphData.edges.map((e) => Math.abs(e.weight || 0)),
      0.001
    );
    const edgeObjects: Array<{
      line: THREE.Line;
      source: string;
      target: string;
      baseOpacity: number;
      baseColor: number;
    }> = [];

    graphData.edges.forEach((edge) => {
      const src = graphData.nodeMap.get(edge.source);
      const tgt = graphData.nodeMap.get(edge.target);
      if (!src || !tgt) return;

      const geom = new THREE.BufferGeometry().setFromPoints([
        src.position.clone(),
        tgt.position.clone(),
      ]);
      const norm = Math.abs(edge.weight || 0) / maxWeight;
      const isStrong = norm >= 0.42;

      const mat = isStrong
        ? new THREE.LineBasicMaterial({
            color: 0xf4f4f5,
            transparent: true,
            opacity: 0.78,
          })
        : new THREE.LineDashedMaterial({
            color: 0xa1a1aa,
            dashSize: 0.14,
            gapSize: 0.12,
            transparent: true,
            opacity: 0.42,
          });

      const line = new THREE.Line(geom, mat);
      if (!isStrong) line.computeLineDistances();
      rootGroup.add(line);
      edgeObjects.push({
        line,
        source: edge.source,
        target: edge.target,
        baseOpacity: isStrong ? 0.78 : 0.42,
        baseColor: isStrong ? 0xf4f4f5 : 0xa1a1aa,
      });
    });

    // Interaction state (drag orbit + wheel zoom + hover/click raycast)
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2(-99, -99);
    let isDragging = false;
    let movedDuringDrag = false;
    let prevX = 0;
    let prevY = 0;
    let currentHover: string | null = null;

    resetTriggerRef.current = () => {
      targetSpherical.theta = 0.45;
      targetSpherical.phi = 1.25;
      targetSpherical.radius = 13.5;
    };

    const onPointerDown = (e: PointerEvent) => {
      isDragging = true;
      movedDuringDrag = false;
      prevX = e.clientX;
      prevY = e.clientY;
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (isDragging) {
        const dx = e.clientX - prevX;
        const dy = e.clientY - prevY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) movedDuringDrag = true;
        prevX = e.clientX;
        prevY = e.clientY;
        targetSpherical.theta -= dx * 0.006;
        targetSpherical.phi = Math.max(
          0.25,
          Math.min(Math.PI - 0.25, targetSpherical.phi - dy * 0.006)
        );
        return;
      }

      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(hitMeshes, false);
      const hitNode = hits[0]?.object?.userData?.node as
        | OrbitalNodeData
        | undefined;
      const nextId = hitNode?.id ?? null;
      if (nextId !== currentHover) {
        currentHover = nextId;
        setHoveredNode(nextId);
        renderer.domElement.style.cursor = nextId ? 'pointer' : 'grab';
      }
    };

    const onPointerUp = () => {
      if (!movedDuringDrag) {
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(hitMeshes, false);
        const hitNode = hits[0]?.object?.userData?.node as
          | OrbitalNodeData
          | undefined;
        if (hitNode) {
          onSelect({
            id: hitNode.id,
            label: hitNode.label,
            type: hitNode.type,
            score: hitNode.score,
          });
        }
      }
      isDragging = false;
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      targetSpherical.radius = Math.max(
        6.5,
        Math.min(22, targetSpherical.radius + e.deltaY * 0.01)
      );
    };

    const dom = renderer.domElement;
    dom.style.cursor = 'grab';
    dom.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('wheel', onWheel, { passive: false });

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 960;
      const h = container.clientHeight || 540;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const ro = new ResizeObserver(onResize);
    ro.observe(container);
    window.addEventListener('resize', onResize);

    let animId = 0;
    const tempVec = new THREE.Vector3();

    const animate = () => {
      animId = requestAnimationFrame(animate);

      if (!isDragging && !currentHover) {
        targetSpherical.theta += 0.0014;
      }

      // Smooth inertial damping so camera + projected labels move together without jitter
      const damping = 0.16;
      spherical.theta += (targetSpherical.theta - spherical.theta) * damping;
      spherical.phi += (targetSpherical.phi - spherical.phi) * damping;
      spherical.radius += (targetSpherical.radius - spherical.radius) * damping;
      updateCameraPos();

      const activeFocus = currentHover ?? selectedIdRef.current;

      // Update edge colors & opacities based on active node (single emerald accent)
      const connectedNeighbors = new Set<string>();
      edgeObjects.forEach((eo) => {
        const mat = eo.line.material as THREE.LineBasicMaterial | THREE.LineDashedMaterial;
        if (!activeFocus) {
          mat.color.setHex(eo.baseColor);
          mat.opacity = eo.baseOpacity;
        } else if (eo.source === activeFocus || eo.target === activeFocus) {
          mat.color.setHex(0x34d399);
          mat.opacity = 1;
          connectedNeighbors.add(eo.source === activeFocus ? eo.target : eo.source);
        } else {
          mat.color.setHex(eo.baseColor);
          mat.opacity = 0.08;
        }
      });

      // Tint node spheres & halos for selected/connected nodes
      graphData.nodes.forEach((node) => {
        const grp = nodeGroups.get(node.id);
        if (!grp) return;
        const isSelf = activeFocus === node.id;
        const isConnected = connectedNeighbors.has(node.id);

        grp.children.forEach((child) => {
          if (child instanceof THREE.Mesh && child.material instanceof THREE.MeshStandardMaterial) {
            if (!activeFocus) {
              const baseHex = node.style === 'core' ? 0xf8fafc : node.style === 'bright' ? 0xffffff : 0x71717a;
              const baseEmissive = node.style === 'core' ? 0x34d399 : node.style === 'bright' ? 0xe2e8f0 : 0x000000;
              child.material.color.setHex(baseHex);
              child.material.emissive.setHex(baseEmissive);
              child.material.emissiveIntensity = node.style === 'core' ? 0.32 : node.style === 'bright' ? 0.28 : 0;
            } else if (isSelf) {
              child.material.color.setHex(0x34d399);
              child.material.emissive.setHex(0x34d399);
              child.material.emissiveIntensity = 0.85;
            } else if (isConnected) {
              child.material.color.setHex(0xe4e4e7);
              child.material.emissive.setHex(0x34d399);
              child.material.emissiveIntensity = 0.35;
            } else {
              child.material.color.setHex(0x27272a);
              child.material.emissive.setHex(0x000000);
              child.material.emissiveIntensity = 0;
            }
          } else if (child instanceof THREE.Sprite && child.material instanceof THREE.SpriteMaterial) {
            if (!activeFocus) {
              child.material.color.setHex(node.style === 'core' ? 0x34d399 : 0xffffff);
              child.material.opacity = node.style === 'core' ? 0.72 : 0.38;
            } else if (isSelf) {
              child.material.color.setHex(0x34d399);
              child.material.opacity = 0.95;
            } else if (isConnected) {
              child.material.color.setHex(0x34d399);
              child.material.opacity = 0.55;
            } else {
              child.material.color.setHex(0xffffff);
              child.material.opacity = 0.05;
            }
          }
        });
      });

      // Render 3D scene first so camera matrices are 100% synced before projecting 2D labels
      renderer.render(scene, camera);

      // Project 3D node positions to 2D floating labels
      const w = container.clientWidth || 960;
      const h = container.clientHeight || 540;
      graphData.nodes.forEach((node) => {
        const labelEl = labelsRef.current.get(node.id);
        if (!labelEl) return;
        tempVec.copy(node.position).project(camera);
        if (tempVec.z > 1) {
          labelEl.style.opacity = '0';
          return;
        }
        const x = (tempVec.x * 0.5 + 0.5) * w + 10;
        const y = (-tempVec.y * 0.5 + 0.5) * h - 10;
        const dist = camera.position.distanceTo(node.position);
        const depthFade = Math.max(0.38, Math.min(1, 1.38 - dist / 22));
        const isActive = activeFocus === node.id;
        const isNeighbor = connectedNeighbors.has(node.id);
        labelEl.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0)`;
        labelEl.style.opacity = activeFocus
          ? isActive
            ? '1'
            : isNeighbor
              ? '0.92'
              : '0.18'
          : `${depthFade}`;
      });
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      dom.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('wheel', onWheel);
      ro.disconnect();
      window.removeEventListener('resize', onResize);
      glowTexture.dispose();
      renderer.dispose();
      if (dom.parentNode === container) container.removeChild(dom);
    };
  }, [graphData, onSelect]);

  return (
    <div
      ref={graphWrapRef}
      className={`relative w-full overflow-hidden ${
        isFullscreen
          ? 'h-screen w-screen rounded-none'
          : 'h-[calc(100svh-240px)] min-h-[340px] max-h-[500px] rounded-xl'
      }`}
      style={{
        background:
          'radial-gradient(circle at 50% 50%, #071310 0%, #040406 58%, #000000 100%)',
      }}
    >
      <div ref={mountRef} className="h-full w-full" />

      {/* Audience title overlay in Fullscreen */}
      {isFullscreen && (
        <div className="pointer-events-none absolute top-6 left-8 flex items-center gap-3">
          <span className="rounded-md border border-emerald-400/40 bg-emerald-400/10 px-2.5 py-1 font-mono-tech text-xs font-semibold uppercase tracking-[0.14em] text-emerald-300">
            Signal Flow Graph
          </span>
          <span className="text-lg font-semibold tracking-tight text-white">
            {explain.predicted_origin}
          </span>
        </div>
      )}

      {/* Projected 3D-to-2D Floating Node Labels */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        {graphData.nodes.map((node) => {
          const isHighlighted =
            hoveredNode === node.id || selectedId === node.id;
          return (
            <div
              key={node.id}
              ref={(el) => {
                if (el) labelsRef.current.set(node.id, el);
                else labelsRef.current.delete(node.id);
              }}
              style={{ willChange: 'transform, opacity' }}
              className={`absolute left-0 top-0 select-none whitespace-nowrap transition-colors ${
                isHighlighted
                  ? isFullscreen
                    ? 'rounded bg-emerald-400 px-2.5 py-1 font-mono-tech text-sm font-bold text-black shadow-lg'
                    : 'rounded bg-emerald-400 px-2 py-0.5 font-mono-tech text-xs font-bold text-black shadow-lg'
                  : node.style === 'core'
                    ? isFullscreen
                      ? 'font-mono-tech text-lg font-bold tracking-tight text-white drop-shadow-[0_2px_10px_rgba(0,0,0,0.98)]'
                      : 'font-mono-tech text-sm font-bold tracking-tight text-white drop-shadow-[0_1px_8px_rgba(0,0,0,0.95)]'
                    : isFullscreen
                      ? 'font-mono-tech text-sm font-semibold text-zinc-100 drop-shadow-[0_2px_8px_rgba(0,0,0,0.98)]'
                      : 'font-mono-tech text-xs font-medium text-zinc-100 drop-shadow-[0_1px_6px_rgba(0,0,0,0.95)]'
              }`}
            >
              {node.label}
            </div>
          );
        })}
      </div>

      {/* Minimal HUD Controls */}
      <div
        className={`pointer-events-none absolute left-4 right-4 flex flex-wrap items-center justify-between gap-3 font-mono-tech uppercase tracking-[0.12em] text-zinc-300 ${
          isFullscreen ? 'bottom-6 left-8 right-8 text-xs' : 'bottom-3.5 text-[10px]'
        }`}
      >
        <div className="flex flex-wrap items-center gap-5">
          <div className="flex items-center gap-4">
            <span className="flex items-center gap-1.5">
              <span className={`${isFullscreen ? 'h-2.5 w-2.5' : 'h-2 w-2'} rounded-full bg-emerald-400`} />
              Origin
            </span>
            <span className="flex items-center gap-1.5">
              <span className={`${isFullscreen ? 'h-2.5 w-2.5' : 'h-2 w-2'} rounded-full bg-white`} />
              Pathway
            </span>
            <span className="flex items-center gap-1.5">
              <span className={`${isFullscreen ? 'h-2.5 w-2.5' : 'h-2 w-2'} rounded-full border border-zinc-300`} />
              Gene
            </span>
          </div>

          <span className="h-3.5 w-px bg-white/[0.16]" />

          <div className="flex items-center gap-4 text-zinc-400">
            <span className="flex items-baseline gap-1.5">
              Genes <span className="font-bold text-white tabular-nums">{Math.min(explain.top_genes.length, 4)}</span>
            </span>
            <span className="flex items-baseline gap-1.5">
              Pathways <span className="font-bold text-white tabular-nums">{Math.min(explain.top_pathways.length, 4)}</span>
            </span>
            <span className="flex items-baseline gap-1.5">
              Links <span className="font-bold text-emerald-400 tabular-nums">{explain.cytoscape_edges.length}</span>
            </span>
          </div>
        </div>

        <div className="pointer-events-auto flex items-center gap-2">
          <button
            type="button"
            onClick={toggleFullscreen}
            className="inline-flex items-center gap-2 rounded-md bg-emerald-400 px-4 py-2 text-xs font-bold text-black shadow-[0_0_18px_rgba(52,211,153,0.35)] transition-all hover:bg-emerald-300 hover:shadow-[0_0_24px_rgba(52,211,153,0.5)] cursor-pointer"
          >
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              {isFullscreen ? (
                <path d="M8 3v3a2 2 0 0 1-2 2H3m18 0h-3a2 2 0 0 1-2-2V3m0 18v-3a2 2 0 0 1 2-2h3M3 16h3a2 2 0 0 1 2 2v3" />
              ) : (
                <path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3" />
              )}
            </svg>
            {isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
          </button>
        </div>
      </div>
    </div>
  );
}

export function PathwayNetwork({ explain, loading }: Props) {
  const [viewMode, setViewMode] = useState<'workflow' | 'graph'>('workflow');
  const [selectedNode, setSelectedNode] = useState<SelectedNodeInfo | null>(null);
  const [hoveredPathwayIdx, setHoveredPathwayIdx] = useState<number | null>(null);
  const [hoveredGeneIdx, setHoveredGeneIdx] = useState<number | null>(null);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [connectionFilter, setConnectionFilter] = useState<
    'all' | 'gene_pathway' | 'pathway_origin'
  >('all');
  const [hoveredConnIdx, setHoveredConnIdx] = useState<number | null>(null);
  const [hoveredEndpoint, setHoveredEndpoint] = useState<string | null>(null);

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

  const pathwayEdgeTotals = new Map<string, number>();
  const geneEdgeTotals = new Map<string, number>();
  for (const edge of explain.cytoscape_edges) {
    const w = Math.abs(edge.data.weight);
    const src = edge.data.source;
    const tgt = edge.data.target;
    geneEdgeTotals.set(src, (geneEdgeTotals.get(src) ?? 0) + w);
    pathwayEdgeTotals.set(tgt, (pathwayEdgeTotals.get(tgt) ?? 0) + w);
  }

  const pathwayData = explain.top_pathways.slice(0, 6).map((p, idx) => {
    const cleanName = p.pathway.replace(/^P:/, '');
    const linkedFlow =
      pathwayEdgeTotals.get(p.pathway) ??
      pathwayEdgeTotals.get(`P:${cleanName}`) ??
      0;
    return {
      name: cleanName,
      primary: Number(Math.abs(p.score).toFixed(4)),
      secondary: Number(linkedFlow.toFixed(4)),
      isTop: idx === 0,
    };
  });

  const geneData = explain.top_genes.slice(0, 6).map((g, idx) => {
    const cleanName = g.gene.replace(/^G:/, '');
    const linkedFlow =
      geneEdgeTotals.get(g.gene) ??
      geneEdgeTotals.get(`G:${cleanName}`) ??
      0;
    return {
      name: cleanName,
      primary: Number(Math.abs(g.score).toFixed(4)),
      secondary: Number(linkedFlow.toFixed(4)),
      isTop: idx === 0,
    };
  });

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
      <section className="px-4 py-6 sm:px-8 sm:py-8">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-6">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              01
            </span>
            <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              Signal Flow Network
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              How mutated genes trigger cell pathways toward{' '}
              <span className="font-medium text-white">
                {explain.predicted_origin}
              </span>
              .
            </p>
          </div>

          <div className="inline-flex rounded-md border border-white/[0.14] bg-white/[0.03] p-0.5 font-mono-tech text-[10px] uppercase tracking-[0.12em]">
              <button
                type="button"
                onClick={() => setViewMode('workflow')}
                className={`rounded px-3 py-1.5 transition-colors cursor-pointer ${
                  viewMode === 'workflow'
                    ? 'bg-white/[0.14] font-semibold text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Flow Canvas
              </button>
              <button
                type="button"
                onClick={() => setViewMode('graph')}
                className={`rounded px-3 py-1.5 transition-colors cursor-pointer ${
                  viewMode === 'graph'
                    ? 'bg-white/[0.14] font-semibold text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Graph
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
          <OrbitalNetworkGraph
            explain={explain}
            selectedId={selectedNode?.id ?? null}
            onSelect={setSelectedNode}
          />
        )}

        {/* Selected Node Detail Strip */}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] pt-4 text-xs">
          {selectedNode ? (
            <>
              <div className="flex flex-wrap items-center gap-3">
                <span className="rounded border border-white/[0.14] bg-white/[0.04] px-2 py-0.5 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-300">
                  {selectedNode.type}
                </span>
                <span className="text-sm font-semibold text-white">
                  {selectedNode.label}
                </span>
                {selectedNode.score !== undefined && (
                  <span
                    className="font-mono-tech font-semibold tabular-nums"
                    style={{ color: ACCENT_HEX }}
                  >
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
                className="rounded border border-white/[0.12] px-2.5 py-1 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-300 transition-colors hover:border-white/[0.28] hover:text-white cursor-pointer"
              >
                Clear
              </button>
            </>
          ) : (
            <span className="text-zinc-500">
              {viewMode === 'workflow'
                ? 'Hover or click any card to trace its active signal path.'
                : 'Click any node to inspect its score, or drag and scroll to explore.'}
            </span>
          )}
        </div>
      </section>

      {/* 02 · Pathway & Gene Impact Comparison */}
      <section className="min-h-[calc(100svh-56px)] flex flex-col justify-center border-t border-white/[0.08] px-4 py-12 sm:px-8 sm:py-14">
        <div className="mb-10 flex flex-wrap items-end justify-between gap-6">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              02
            </span>
            <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              Top Pathways &amp; Driver Genes
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              Strongest biological pathways and mutated genes driving this prediction.
            </p>
          </div>

          <div className="flex flex-wrap items-center divide-x divide-white/[0.12]">
            {pathwayData[0] && (
              <div className="pr-5">
                <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                  Top Pathway
                </div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="text-sm font-semibold text-white">
                    {pathwayData[0].name}
                  </span>
                  <span
                    className="font-mono-tech text-xs font-bold tabular-nums"
                    style={{ color: ACCENT_HEX }}
                  >
                    {pathwayData[0].primary.toFixed(3)}
                  </span>
                </div>
              </div>
            )}
            {geneData[0] && (
              <div className="px-5">
                <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                  Top Gene
                </div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="font-mono-tech text-sm font-bold text-white">
                    {geneData[0].name}
                  </span>
                  <span
                    className="font-mono-tech text-xs font-bold tabular-nums"
                    style={{ color: ACCENT_HEX }}
                  >
                    {geneData[0].primary.toFixed(3)}
                  </span>
                </div>
              </div>
            )}
            <div className="pl-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Shown
              </div>
              <div className="mt-1 font-mono-tech text-lg font-bold leading-none text-white tabular-nums">
                {pathwayData.length + geneData.length}
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-12 lg:grid-cols-2">
          {/* Left: Top Pathways Horizontal Grouped Pill Bar Chart */}
          <div>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3">
              <div className="flex items-center gap-2">
                <h3 className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.14em] text-white">
                  Cell Pathways
                </h3>
                <span className="font-mono-tech text-[11px] text-zinc-500">
                  · {pathwayData.length}
                </span>
              </div>
              <div className="flex items-center gap-4 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-400">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-[3px] bg-emerald-400" />
                  Impact
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-[3px] bg-zinc-400/60" />
                  Linked Flow
                </span>
              </div>
            </div>

            <div className="h-[320px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={pathwayData}
                  layout="vertical"
                  barGap={4}
                  barCategoryGap="24%"
                  margin={{ top: 4, right: 20, left: 4, bottom: 8 }}
                  onMouseMove={(state) => {
                    const idx =
                      typeof state?.activeTooltipIndex === 'number'
                        ? state.activeTooltipIndex
                        : null;
                    setHoveredPathwayIdx(idx);
                  }}
                  onMouseLeave={() => setHoveredPathwayIdx(null)}
                >
                  <CartesianGrid
                    horizontal={false}
                    vertical={true}
                    strokeDasharray="3 5"
                    stroke="rgba(255,255,255,0.06)"
                  />
                  <XAxis
                    type="number"
                    tick={{ fill: '#71717a', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                    axisLine={{ stroke: 'rgba(255,255,255,0.12)' }}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={148}
                    tick={{ fill: '#e4e4e7', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    content={({ active, payload, label }) => {
                      if (!active || !payload?.length) return null;
                      return (
                        <div className="rounded-lg border border-white/[0.14] bg-[#0B0B0E] px-3 py-2 shadow-2xl">
                          <p className="mb-1.5 text-[11px] font-semibold text-white">
                            {label}
                          </p>
                          <div className="space-y-1">
                            {payload.map((entry) => (
                              <div
                                key={String(entry.dataKey)}
                                className="flex items-center justify-between gap-4 text-xs"
                              >
                                <span className="inline-flex items-center gap-2 text-zinc-300">
                                  <span
                                    className="h-2 w-2 rounded-[2px]"
                                    style={{ backgroundColor: entry.color }}
                                  />
                                  {entry.name}
                                </span>
                                <span className="font-mono-tech font-semibold text-white tabular-nums">
                                  {Number(entry.value).toFixed(3)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      );
                    }}
                  />
                  <Bar
                    dataKey="primary"
                    name="Pathway Impact"
                    fill={ACCENT_HEX}
                    radius={[5, 5, 5, 5]}
                    barSize={12}
                  >
                    {pathwayData.map((entry, idx) => {
                      const dimmed =
                        hoveredPathwayIdx !== null && hoveredPathwayIdx !== idx;
                      return (
                        <Cell
                          key={entry.name}
                          fill={dimmed ? '#27272A' : idx === 0 ? ACCENT_HEX : 'rgba(52,211,153,0.62)'}
                          fillOpacity={dimmed ? 0.35 : 1}
                          style={{ transition: 'fill 160ms ease, fill-opacity 160ms ease' }}
                        />
                      );
                    })}
                  </Bar>
                  <Bar
                    dataKey="secondary"
                    name="Linked Flow"
                    fill="rgba(255,255,255,0.28)"
                    radius={[5, 5, 5, 5]}
                    barSize={12}
                  >
                    {pathwayData.map((entry, idx) => {
                      const dimmed =
                        hoveredPathwayIdx !== null && hoveredPathwayIdx !== idx;
                      return (
                        <Cell
                          key={entry.name}
                          fill={dimmed ? '#27272A' : 'rgba(255,255,255,0.28)'}
                          fillOpacity={dimmed ? 0.25 : 1}
                          style={{ transition: 'fill 160ms ease, fill-opacity 160ms ease' }}
                        />
                      );
                    })}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Right: Top Genes Horizontal Grouped Pill Bar Chart */}
          <div>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] pb-3">
              <div className="flex items-center gap-2">
                <h3 className="font-mono-tech text-[11px] font-semibold uppercase tracking-[0.14em] text-white">
                  Mutated Genes
                </h3>
                <span className="font-mono-tech text-[11px] text-zinc-500">
                  · {geneData.length}
                </span>
              </div>
              <div className="flex items-center gap-4 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-400">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-[3px] bg-emerald-400" />
                  Impact
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-[3px] bg-zinc-400/60" />
                  Pathway Flow
                </span>
              </div>
            </div>

            <div className="h-[320px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={geneData}
                  layout="vertical"
                  barGap={4}
                  barCategoryGap="24%"
                  margin={{ top: 4, right: 20, left: 4, bottom: 8 }}
                  onMouseMove={(state) => {
                    const idx =
                      typeof state?.activeTooltipIndex === 'number'
                        ? state.activeTooltipIndex
                        : null;
                    setHoveredGeneIdx(idx);
                  }}
                  onMouseLeave={() => setHoveredGeneIdx(null)}
                >
                  <CartesianGrid
                    horizontal={false}
                    vertical={true}
                    strokeDasharray="3 5"
                    stroke="rgba(255,255,255,0.06)"
                  />
                  <XAxis
                    type="number"
                    tick={{ fill: '#71717a', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                    axisLine={{ stroke: 'rgba(255,255,255,0.12)' }}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={90}
                    tick={{ fill: '#e4e4e7', fontSize: 11, fontFamily: 'JetBrains Mono, monospace' }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    content={({ active, payload, label }) => {
                      if (!active || !payload?.length) return null;
                      return (
                        <div className="rounded-lg border border-white/[0.14] bg-[#0B0B0E] px-3 py-2 shadow-2xl">
                          <p className="mb-1.5 font-mono-tech text-[11px] font-semibold text-white">
                            {label}
                          </p>
                          <div className="space-y-1">
                            {payload.map((entry) => (
                              <div
                                key={String(entry.dataKey)}
                                className="flex items-center justify-between gap-4 text-xs"
                              >
                                <span className="inline-flex items-center gap-2 text-zinc-300">
                                  <span
                                    className="h-2 w-2 rounded-[2px]"
                                    style={{ backgroundColor: entry.color }}
                                  />
                                  {entry.name}
                                </span>
                                <span className="font-mono-tech font-semibold text-white tabular-nums">
                                  {Number(entry.value).toFixed(3)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      );
                    }}
                  />
                  <Bar
                    dataKey="primary"
                    name="Gene Impact"
                    fill={ACCENT_HEX}
                    radius={[5, 5, 5, 5]}
                    barSize={12}
                  >
                    {geneData.map((entry, idx) => {
                      const dimmed =
                        hoveredGeneIdx !== null && hoveredGeneIdx !== idx;
                      return (
                        <Cell
                          key={entry.name}
                          fill={dimmed ? '#27272A' : idx === 0 ? ACCENT_HEX : 'rgba(52,211,153,0.62)'}
                          fillOpacity={dimmed ? 0.35 : 1}
                          style={{ transition: 'fill 160ms ease, fill-opacity 160ms ease' }}
                        />
                      );
                    })}
                  </Bar>
                  <Bar
                    dataKey="secondary"
                    name="Pathway Flow"
                    fill="rgba(255,255,255,0.28)"
                    radius={[5, 5, 5, 5]}
                    barSize={12}
                  >
                    {geneData.map((entry, idx) => {
                      const dimmed =
                        hoveredGeneIdx !== null && hoveredGeneIdx !== idx;
                      return (
                        <Cell
                          key={entry.name}
                          fill={dimmed ? '#27272A' : 'rgba(255,255,255,0.28)'}
                          fillOpacity={dimmed ? 0.25 : 1}
                          style={{ transition: 'fill 160ms ease, fill-opacity 160ms ease' }}
                        />
                      );
                    })}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </section>

      {/* 03 · Strongest Signal Links */}
      <section className="min-h-[calc(100svh-56px)] flex flex-col justify-center border-t border-white/[0.08] px-4 py-12 sm:px-8 sm:py-14">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-6">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              03
            </span>
            <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              Strongest Signal Connections
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              Weighted signal ribbons from mutated genes through cell pathways to cancer origins.
            </p>
          </div>

          <div className="inline-flex rounded-md border border-white/[0.14] bg-white/[0.03] p-0.5 font-mono-tech text-[10px] uppercase tracking-[0.12em]">
            {(
              [
                ['all', 'All Links'],
                ['gene_pathway', 'Gene → Pathway'],
                ['pathway_origin', 'Pathway → Origin'],
              ] as const
            ).map(([key, label]) => {
              const active = connectionFilter === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setConnectionFilter(key)}
                  className={`rounded px-3 py-1.5 transition-colors cursor-pointer ${
                    active
                      ? 'bg-white/[0.14] font-semibold text-white'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
        </div>

        {(() => {
          const allRanked = [...explain.cytoscape_edges]
            .map((e) => e.data)
            .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

          const filteredEdges = allRanked
            .filter((edge) => {
              if (connectionFilter === 'all') return true;
              const srcType =
                nodeLabelById.get(edge.source)?.type ??
                (edge.source.startsWith('G:')
                  ? 'gene'
                  : edge.source.startsWith('P:')
                  ? 'pathway'
                  : 'origin');
              const tgtType =
                nodeLabelById.get(edge.target)?.type ??
                (edge.target.startsWith('G:')
                  ? 'gene'
                  : edge.target.startsWith('P:')
                  ? 'pathway'
                  : 'origin');
              if (connectionFilter === 'gene_pathway') {
                return srcType === 'gene' || tgtType === 'pathway';
              }
              return srcType === 'pathway' && tgtType === 'origin';
            })
            .slice(0, 12);

          if (filteredEdges.length === 0) {
            return (
              <div className="py-12 text-center text-sm text-zinc-500">
                No connections match this filter for the current sample.
              </div>
            );
          }

          const srcTotals = new Map<string, number>();
          const tgtTotals = new Map<string, number>();
          filteredEdges.forEach((edge) => {
            const w = Math.abs(edge.weight);
            srcTotals.set(edge.source, (srcTotals.get(edge.source) ?? 0) + w);
            tgtTotals.set(edge.target, (tgtTotals.get(edge.target) ?? 0) + w);
          });

          const leftNodes = [...srcTotals.entries()]
            .sort((a, b) => b[1] - a[1])
            .map(([id, total]) => ({
              id,
              total,
              label:
                nodeLabelById.get(id)?.label ?? id.replace(/^[GPC]:/, ''),
              type:
                nodeLabelById.get(id)?.type ??
                (id.startsWith('G:')
                  ? 'gene'
                  : id.startsWith('P:')
                  ? 'pathway'
                  : 'origin'),
            }));

          const rightNodes = [...tgtTotals.entries()]
            .sort((a, b) => b[1] - a[1])
            .map(([id, total]) => ({
              id,
              total,
              label:
                nodeLabelById.get(id)?.label ?? id.replace(/^[GPC]:/, ''),
              type:
                nodeLabelById.get(id)?.type ??
                (id.startsWith('G:')
                  ? 'gene'
                  : id.startsWith('P:')
                  ? 'pathway'
                  : 'origin'),
            }));

          const rowCount = Math.max(leftNodes.length, rightNodes.length, 4);
          const svgHeight = Math.max(300, rowCount * 46 + 24);
          const svgWidth = 960;
          const leftX = 215;
          const rightX = 745;

          const layoutColumn = (
            nodes: typeof leftNodes,
            height: number
          ): Map<string, { y: number; h: number }> => {
            const map = new Map<string, { y: number; h: number }>();
            const topPad = 18;
            const usableH = height - topPad * 2;
            const step = usableH / Math.max(1, nodes.length);
            const maxTotal = Math.max(...nodes.map((n) => n.total), 0.001);
            nodes.forEach((n, idx) => {
              const barH = Math.max(
                16,
                Math.min(step - 10, (n.total / maxTotal) * (step - 8))
              );
              const centerY = topPad + step * idx + step / 2;
              map.set(n.id, { y: centerY, h: barH });
            });
            return map;
          };

          const leftPos = layoutColumn(leftNodes, svgHeight);
          const rightPos = layoutColumn(rightNodes, svgHeight);
          const maxEdgeW = Math.max(
            ...filteredEdges.map((e) => Math.abs(e.weight)),
            0.001
          );

          const hasFocus = hoveredConnIdx !== null || hoveredEndpoint !== null;
          const activeEdge =
            hoveredConnIdx !== null ? filteredEdges[hoveredConnIdx] : null;

          return (
            <div>
              <div className="w-full overflow-x-auto">
                <svg
                  viewBox={`0 0 ${svgWidth} ${svgHeight}`}
                  className="h-auto w-full select-none"
                >
                  <defs>
                    <linearGradient
                      id="conn-gene-pathway"
                      x1="0%"
                      y1="0%"
                      x2="100%"
                      y2="0%"
                    >
                      <stop offset="0%" stopColor="#34D399" stopOpacity="0.92" />
                      <stop offset="100%" stopColor="#A1A1AA" stopOpacity="0.65" />
                    </linearGradient>
                    <linearGradient
                      id="conn-pathway-origin"
                      x1="0%"
                      y1="0%"
                      x2="100%"
                      y2="0%"
                    >
                      <stop offset="0%" stopColor="#A1A1AA" stopOpacity="0.55" />
                      <stop offset="100%" stopColor="#F4F4F5" stopOpacity="0.88" />
                    </linearGradient>
                  </defs>

                  {/* Ribbons */}
                  {filteredEdges.map((edge, idx) => {
                    const s = leftPos.get(edge.source);
                    const t = rightPos.get(edge.target);
                    if (!s || !t) return null;

                    const wNorm = Math.abs(edge.weight) / maxEdgeW;
                    const strokeW = 2 + wNorm * 12;
                    const cpOffset = (rightX - leftX) * 0.44;
                    const d = `M ${leftX + 10} ${s.y} C ${leftX + 10 + cpOffset} ${s.y}, ${
                      rightX - 10 - cpOffset
                    } ${t.y}, ${rightX - 10} ${t.y}`;

                    const isPathwayOrigin =
                      (nodeLabelById.get(edge.target)?.type ??
                        (edge.target.startsWith('P:')
                          ? 'pathway'
                          : 'origin')) === 'origin';

                    const isHighlighted =
                      hoveredConnIdx === idx ||
                      (hoveredEndpoint !== null &&
                        (edge.source === hoveredEndpoint ||
                          edge.target === hoveredEndpoint));

                    const opacity = hasFocus
                      ? isHighlighted
                        ? 0.95
                        : 0.1
                      : 0.35 + wNorm * 0.5;

                    return (
                      <path
                        key={`${edge.source}-${edge.target}-${idx}`}
                        d={d}
                        fill="none"
                        stroke={
                          isPathwayOrigin
                            ? 'url(#conn-pathway-origin)'
                            : 'url(#conn-gene-pathway)'
                        }
                        strokeWidth={isHighlighted ? strokeW + 2 : strokeW}
                        strokeLinecap="round"
                        opacity={opacity}
                        style={{
                          cursor: 'pointer',
                          transition:
                            'opacity 160ms ease, stroke-width 160ms ease',
                        }}
                        onMouseEnter={() => setHoveredConnIdx(idx)}
                        onMouseLeave={() => setHoveredConnIdx(null)}
                      />
                    );
                  })}

                  {/* Left source nodes */}
                  {leftNodes.map((node) => {
                    const pos = leftPos.get(node.id);
                    if (!pos) return null;
                    const isNodeActive =
                      hoveredEndpoint === node.id ||
                      (activeEdge && activeEdge.source === node.id);
                    const dimmed = hasFocus && !isNodeActive;
                    const accent =
                      node.type === 'gene' ? ACCENT_HEX : '#A1A1AA';

                    return (
                      <g
                        key={`left-${node.id}`}
                        style={{
                          cursor: 'pointer',
                          opacity: dimmed ? 0.28 : 1,
                          transition: 'opacity 160ms ease',
                        }}
                        onMouseEnter={() => setHoveredEndpoint(node.id)}
                        onMouseLeave={() => setHoveredEndpoint(null)}
                      >
                        <rect
                          x={leftX}
                          y={pos.y - pos.h / 2}
                          width={7}
                          height={pos.h}
                          rx={3.5}
                          fill={accent}
                        />
                        <text
                          x={leftX - 14}
                          y={pos.y - 2}
                          textAnchor="end"
                          fill="#F4F4F5"
                          fontSize="12"
                          fontWeight="600"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {node.label.length > 22
                            ? `${node.label.slice(0, 20)}…`
                            : node.label}
                        </text>
                        <text
                          x={leftX - 14}
                          y={pos.y + 12}
                          textAnchor="end"
                          fill="#71717A"
                          fontSize="10"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {node.type.toUpperCase()} · {node.total.toFixed(2)}
                        </text>
                      </g>
                    );
                  })}

                  {/* Right target nodes */}
                  {rightNodes.map((node) => {
                    const pos = rightPos.get(node.id);
                    if (!pos) return null;
                    const isNodeActive =
                      hoveredEndpoint === node.id ||
                      (activeEdge && activeEdge.target === node.id);
                    const dimmed = hasFocus && !isNodeActive;
                    const accent =
                      node.type === 'origin' ? '#F4F4F5' : '#A1A1AA';

                    return (
                      <g
                        key={`right-${node.id}`}
                        style={{
                          cursor: 'pointer',
                          opacity: dimmed ? 0.28 : 1,
                          transition: 'opacity 160ms ease',
                        }}
                        onMouseEnter={() => setHoveredEndpoint(node.id)}
                        onMouseLeave={() => setHoveredEndpoint(null)}
                      >
                        <rect
                          x={rightX - 7}
                          y={pos.y - pos.h / 2}
                          width={7}
                          height={pos.h}
                          rx={3.5}
                          fill={accent}
                        />
                        <text
                          x={rightX + 14}
                          y={pos.y - 2}
                          textAnchor="start"
                          fill="#F4F4F5"
                          fontSize="12"
                          fontWeight="600"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {node.label.length > 22
                            ? `${node.label.slice(0, 20)}…`
                            : node.label}
                        </text>
                        <text
                          x={rightX + 14}
                          y={pos.y + 12}
                          textAnchor="start"
                          fill="#71717A"
                          fontSize="10"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          {node.type.toUpperCase()} · {node.total.toFixed(2)}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              {/* Bottom legend + active ribbon telemetry */}
              <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] pt-3">
                <div className="flex flex-wrap items-center gap-5 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-400">
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
                    Gene → Pathway
                  </span>
                  <span className="inline-flex items-center gap-2">
                    <span className="h-2.5 w-2.5 rounded-full bg-zinc-200" />
                    Pathway → Origin
                  </span>
                  <span className="text-zinc-500">
                    · {filteredEdges.length} strongest links
                  </span>
                </div>

                <div className="font-mono-tech text-xs text-zinc-300">
                  {activeEdge ? (
                    <span>
                      {(
                        nodeLabelById.get(activeEdge.source)?.label ??
                        activeEdge.source
                      )}{' '}
                      <span className="text-zinc-500">→</span>{' '}
                      {(
                        nodeLabelById.get(activeEdge.target)?.label ??
                        activeEdge.target
                      )}{' '}
                      <span className="ml-2 font-bold text-emerald-400 tabular-nums">
                        {activeEdge.weight.toFixed(3)}
                      </span>
                    </span>
                  ) : hoveredEndpoint ? (
                    <span>
                      Focused:{' '}
                      <span className="font-semibold text-white">
                        {nodeLabelById.get(hoveredEndpoint)?.label ??
                          hoveredEndpoint}
                      </span>
                    </span>
                  ) : null}
                </div>
              </div>
            </div>
          );
        })()}
      </section>
    </div>
  );
}
