import { useMemo, useState } from 'react';
import * as d3 from 'd3';
import { EvolveResponse } from '../../api/client';

interface Props {
  evolve: EvolveResponse | null;
  loading: boolean;
}

interface HierarchyDatum {
  id: string;
  n_mutations: number;
  distance?: number;
  children: HierarchyDatum[];
}

interface TreeBranch {
  id: string;
  parentId: string | null;
  x: number;
  y: number;
  parentX: number;
  parentY: number;
  depth: number;
  distance?: number;
  nMutations: number;
  color: string;
  isRoot: boolean;
  isLeaf: boolean;
  privateGenes: string[];
}

interface MutationLeaf {
  id: string;
  gene: string;
  siteId: string;
  x: number;
  y: number;
  parentX: number;
  parentY: number;
  angle: number;
  color: string;
  kind: 'truncal' | 'shared' | 'private';
}

const ACCENT_HEX = '#34D399';
const CLADE_PALETTE = [
  ACCENT_HEX, // primary emerald
  '#E4E4E7', // crisp zinc
  '#A1A1AA', // mid zinc
  '#71717A', // muted zinc
  '#D4D4D8', // light zinc
  '#52525B', // slate zinc
];

export function ClonalTree({ evolve, loading }: Props) {
  const [hoveredBranchId, setHoveredBranchId] = useState<string | null>(null);
  const [selectedBranchId, setSelectedBranchId] = useState<string | null>(null);
  const [hoveredCell, setHoveredCell] = useState<{ r: number; c: number } | null>(
    null
  );
  const [mutationFilter, setMutationFilter] = useState<
    'all' | 'truncal' | 'shared' | 'private'
  >('all');
  const [hoveredGene, setHoveredGene] = useState<string | null>(null);

  const treeGeometry = useMemo(() => {
    if (!evolve || evolve.nodes.length === 0) return null;

    const nodeMap = new Map(evolve.nodes.map((n) => [n.id, n]));
    const childrenMap = new Map<string, { id: string; distance: number }[]>();
    const targets = new Set<string>();

    for (const edge of evolve.edges) {
      targets.add(edge.target);
      const arr = childrenMap.get(edge.source) ?? [];
      arr.push({ id: edge.target, distance: edge.distance });
      childrenMap.set(edge.source, arr);
    }

    const rootId =
      evolve.nodes.find((n) => n.id.toLowerCase() === 'germline')?.id ||
      evolve.nodes.find((n) => !targets.has(n.id))?.id ||
      evolve.nodes[0].id;

    const visited = new Set<string>();
    const buildTree = (id: string, dist?: number): HierarchyDatum => {
      visited.add(id);
      const kids = (childrenMap.get(id) ?? [])
        .filter((k) => !visited.has(k.id))
        .map((k) => buildTree(k.id, k.distance));
      return {
        id,
        n_mutations: nodeMap.get(id)?.n_mutations ?? 0,
        distance: dist,
        children: kids,
      };
    };

    const root = d3.hierarchy(buildTree(rootId));
    const width = 1040;
    const height = 560;

    // Bottom-up organic layout: trunk at bottom center, canopy fanning upward
    const layout = d3
      .tree<HierarchyDatum>()
      .size([width - 280, height - 210])
      .separation((a, b) => (a.parent === b.parent ? 1.25 : 1.65));

    layout(root);

    const maxDepth = Math.max(
      1,
      ...root.descendants().map((d) => d.depth)
    );

    const branchColorMap = new Map<string, string>();
    let colorIdx = 0;

    // Assign each top-level clade a consistent luminous hue
    const assignColors = (node: d3.HierarchyPointNode<HierarchyDatum>, inherited?: string) => {
      if (node.depth === 0) {
        branchColorMap.set(node.data.id, '#E2E8F0');
      } else if (node.depth === 1) {
        const c = CLADE_PALETTE[colorIdx % CLADE_PALETTE.length];
        colorIdx++;
        branchColorMap.set(node.data.id, c);
      } else {
        branchColorMap.set(
          node.data.id,
          inherited ?? CLADE_PALETTE[colorIdx % CLADE_PALETTE.length]
        );
      }
      const myColor = branchColorMap.get(node.data.id);
      node.children?.forEach((child) => assignColors(child, myColor));
    };
    assignColors(root as d3.HierarchyPointNode<HierarchyDatum>);

    const branches: TreeBranch[] = [];
    const leaves: MutationLeaf[] = [];

    const toCanvasCoords = (d: d3.HierarchyPointNode<HierarchyDatum>) => {
      const cx = (d.x ?? 0) + 140;
      // Invert Y so depth 0 sits near bottom (y=505) and leaves rise to canopy (y=135)
      const normDepth = d.depth / maxDepth;
      const cy = 505 - normDepth * (height - 235);
      return { cx, cy };
    };

    (root.descendants() as d3.HierarchyPointNode<HierarchyDatum>[]).forEach((node) => {
      const { cx, cy } = toCanvasCoords(node);
      const parentCoords = node.parent
        ? toCanvasCoords(node.parent)
        : { cx, cy: cy + 44 };
      const color = branchColorMap.get(node.data.id) ?? '#60A5FA';
      const isRoot = node.depth === 0;
      const isLeaf = !node.children || node.children.length === 0;
      const privateGenes = evolve.private_mutations[node.data.id] ?? [];

      branches.push({
        id: node.data.id,
        parentId: node.parent?.data.id ?? null,
        x: cx,
        y: cy,
        parentX: parentCoords.cx,
        parentY: parentCoords.cy,
        depth: node.depth,
        distance: node.data.distance,
        nMutations: node.data.n_mutations,
        color,
        isRoot,
        isLeaf,
        privateGenes,
      });

      // Fan out private mutations as glowing radial canopy filaments
      if (!isRoot && privateGenes.length > 0) {
        const count = privateGenes.length;
        const spread = Math.min(Math.PI * 0.85, 0.35 + count * 0.22);
        const baseAngle = -Math.PI / 2 + ((cx - width / 2) / width) * 0.55;
        privateGenes.forEach((gene, i) => {
          const t = count === 1 ? 0.5 : i / (count - 1);
          const angle = baseAngle - spread / 2 + t * spread;
          const radius = 64 + (i % 2) * 18;
          leaves.push({
            id: `${node.data.id}-${gene}`,
            gene,
            siteId: node.data.id,
            x: cx + Math.cos(angle) * radius,
            y: cy + Math.sin(angle) * radius,
            parentX: cx,
            parentY: cy,
            angle,
            color,
            kind: 'private',
          });
        });
      }
    });

    // Build ancestor lookup for path isolation on hover/select
    const parentLookup = new Map<string, string | null>();
    branches.forEach((b) => parentLookup.set(b.id, b.parentId));

    return {
      width,
      height,
      branches,
      leaves,
      parentLookup,
    };
  }, [evolve]);

  if (loading) {
    return (
      <div className="py-24 text-center text-sm text-zinc-400">
        Reconstructing clonal evolution lineage...
      </div>
    );
  }

  if (!evolve || !treeGeometry) {
    return (
      <div className="py-24 text-center text-sm text-zinc-500">
        Load a multi-site tumor sample to inspect clonal evolution.
      </div>
    );
  }

  const activeFocusId = hoveredBranchId ?? selectedBranchId;

  // Determine all ancestor IDs of activeFocusId so the lineage path lights up from trunk to branch
  const focusedAncestors = new Set<string>();
  if (activeFocusId) {
    let curr: string | null | undefined = activeFocusId;
    while (curr) {
      focusedAncestors.add(curr);
      curr = treeGeometry.parentLookup.get(curr);
    }
  }

  const activeBranch = activeFocusId
    ? treeGeometry.branches.find((b) => b.id === activeFocusId) ?? null
    : null;

  const siteNames = evolve.nodes
    .filter((n) => n.id.toLowerCase() !== 'germline')
    .map((n) => n.id);

  const privateTotal = Object.values(evolve.private_mutations).reduce(
    (sum, arr) => sum + arr.length,
    0
  );
  const truncalCount = evolve.truncal_mutations.length;
  const sharedCount = evolve.shared_branch_mutations.length;
  const totalClassified = Math.max(1, truncalCount + sharedCount + privateTotal);

  const maxDist = Math.max(
    0.001,
    ...evolve.distance_matrix.flat().map((v) => Math.abs(v))
  );

  return (
    <div className="space-y-2">
      {/* 01 · Clonal Evolution Tree */}
      <section className="px-4 py-6 sm:px-8 sm:py-8">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-6">
          <div>
            <span className="inline-block rounded-md border border-white/[0.14] bg-white/[0.06] px-2 py-0.5 font-mono-tech text-xs font-semibold tracking-[0.14em] text-white">
              01
            </span>
            <h2 className="mt-1.5 text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              Clonal Evolution Tree
            </h2>
            <p className="mt-1 text-sm text-zinc-400">
              How the tumor branched from normal DNA into separate sampled sites.
            </p>
          </div>

          <div className="flex flex-wrap items-center divide-x divide-white/[0.12]">
            <div className="pr-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Sites
              </div>
              <div className="mt-1 font-mono-tech text-lg font-bold leading-none text-white tabular-nums">
                {siteNames.length}
              </div>
            </div>
            <div className="px-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Truncal
              </div>
              <div className="mt-1 font-mono-tech text-lg font-bold leading-none text-emerald-400 tabular-nums">
                {truncalCount}
              </div>
            </div>
            <div className="pl-5">
              <div className="font-mono-tech text-[10px] uppercase tracking-[0.14em] text-zinc-400">
                Unique
              </div>
              <div className="mt-1 font-mono-tech text-lg font-bold leading-none text-white tabular-nums">
                {privateTotal}
              </div>
            </div>
          </div>
        </div>

        {/* Clean dark dot-grid phylogeny canvas */}
        <div
          className="relative overflow-hidden rounded-xl border border-white/[0.08] bg-[#040406]"
          style={{
            backgroundImage:
              'radial-gradient(circle, rgba(255,255,255,0.06) 1px, transparent 1px)',
            backgroundSize: '24px 24px',
          }}
        >
          <div className="w-full overflow-x-auto">
            <svg
              viewBox={`0 0 ${treeGeometry.width} ${treeGeometry.height}`}
              preserveAspectRatio="xMidYMid meet"
              className="mx-auto block w-full h-[calc(100svh-255px)] min-h-[340px] max-h-[540px] select-none"
            >
              {/* Subtle radial depth arcs behind canopy */}
              <circle
                cx={treeGeometry.width / 2}
                cy={290}
                r={170}
                fill="none"
                stroke="rgba(255,255,255,0.04)"
                strokeDasharray="3 6"
              />
              <circle
                cx={treeGeometry.width / 2}
                cy={290}
                r={270}
                fill="none"
                stroke="rgba(255,255,255,0.03)"
                strokeDasharray="3 8"
              />

              {/* Root trunk entry line */}
              {treeGeometry.branches
                .filter((b) => b.isRoot)
                .map((rootB) => {
                  const stemEndY = Math.min(treeGeometry.height - 14, rootB.y + 42);
                  return (
                    <line
                      key="root-stem"
                      x1={rootB.x}
                      y1={stemEndY}
                      x2={rootB.x}
                      y2={rootB.y}
                      stroke="rgba(255,255,255,0.45)"
                      strokeWidth={2.5}
                      strokeLinecap="round"
                    />
                  );
                })}

              {/* Clean curved clonal branches */}
              {treeGeometry.branches
                .filter((b) => !b.isRoot)
                .map((branch) => {
                  const isHighlighted =
                    !activeFocusId || focusedAncestors.has(branch.id);
                  const isActivePath =
                    activeFocusId !== null && focusedAncestors.has(branch.id);
                  const midY = (branch.parentY + branch.y) / 2;
                  const pathD = `M ${branch.parentX} ${branch.parentY} C ${branch.parentX} ${midY}, ${branch.x} ${midY}, ${branch.x} ${branch.y}`;
                  const strokeColor = isActivePath
                    ? ACCENT_HEX
                    : branch.color;

                  return (
                    <g
                      key={`edge-${branch.id}`}
                      style={{
                        opacity: isHighlighted ? 1 : 0.14,
                        transition: 'opacity 160ms ease',
                      }}
                    >
                      <path
                        d={pathD}
                        fill="none"
                        stroke={strokeColor}
                        strokeWidth={isActivePath ? 3 : 2.2}
                        strokeLinecap="round"
                      />
                    </g>
                  );
                })}

              {/* Radial private mutation leaves */}
              {treeGeometry.leaves.map((leaf) => {
                const isHighlighted =
                  !activeFocusId || activeFocusId === leaf.siteId;
                const isActiveLeaf =
                  activeFocusId !== null && activeFocusId === leaf.siteId;
                const ctrlR = 32;
                const cx1 = leaf.parentX + Math.cos(leaf.angle - 0.1) * ctrlR;
                const cy1 = leaf.parentY + Math.sin(leaf.angle - 0.1) * ctrlR;
                const d = `M ${leaf.parentX} ${leaf.parentY} Q ${cx1} ${cy1} ${leaf.x} ${leaf.y}`;
                const anchorRight = Math.cos(leaf.angle) >= -0.1;
                const labelX = leaf.x + Math.cos(leaf.angle) * 10;
                const labelY = leaf.y + Math.sin(leaf.angle) * 10;
                const leafColor = isActiveLeaf ? ACCENT_HEX : leaf.color;

                return (
                  <g
                    key={leaf.id}
                    style={{
                      opacity: isHighlighted ? 1 : 0.12,
                      transition: 'opacity 160ms ease',
                    }}
                  >
                    <path
                      d={d}
                      fill="none"
                      stroke={leafColor}
                      strokeWidth={isActiveLeaf ? 1.5 : 1.1}
                      strokeDasharray={isActiveLeaf ? undefined : '2 3'}
                      opacity={isActiveLeaf ? 0.9 : 0.55}
                    />
                    <circle
                      cx={leaf.x}
                      cy={leaf.y}
                      r={3.5}
                      fill={leafColor}
                    />
                    <text
                      x={labelX}
                      y={labelY + 3.5}
                      textAnchor={anchorRight ? 'start' : 'end'}
                      fill={isActiveLeaf ? '#FFFFFF' : '#E4E4E7'}
                      fontSize="11"
                      fontWeight={isActiveLeaf ? '700' : '500'}
                      fontFamily="JetBrains Mono, monospace"
                      style={{
                        paintOrder: 'stroke',
                        stroke: '#040406',
                        strokeWidth: 5,
                        strokeLinejoin: 'round',
                      }}
                    >
                      {leaf.gene}
                    </text>
                  </g>
                );
              })}

              {/* Branch distance pills layered above all lines */}
              {treeGeometry.branches
                .filter((b) => !b.isRoot && b.distance !== undefined)
                .map((branch) => {
                  const isHighlighted =
                    !activeFocusId || focusedAncestors.has(branch.id);
                  const isActivePath =
                    activeFocusId !== null && focusedAncestors.has(branch.id);
                  const midX = (branch.parentX + branch.x) / 2;
                  const midY = (branch.parentY + branch.y) / 2;
                  return (
                    <g
                      key={`dist-${branch.id}`}
                      transform={`translate(${midX}, ${midY})`}
                      style={{
                        pointerEvents: 'none',
                        opacity: isHighlighted ? 1 : 0.14,
                        transition: 'opacity 160ms ease',
                      }}
                    >
                      <rect
                        x={-27}
                        y={-10}
                        width={54}
                        height={20}
                        rx={5}
                        fill="#040406"
                        stroke={
                          isActivePath
                            ? 'rgba(52,211,153,0.55)'
                            : 'rgba(255,255,255,0.16)'
                        }
                        strokeWidth={1}
                      />
                      <text
                        x={0}
                        y={3.5}
                        textAnchor="middle"
                        fill={isActivePath ? ACCENT_HEX : '#E4E4E7'}
                        fontSize="10"
                        fontWeight="600"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        d={branch.distance!.toFixed(2)}
                      </text>
                    </g>
                  );
                })}

              {/* Branch nodes (Root + Sample Sites) */}
              {treeGeometry.branches.map((branch) => {
                const isHighlighted =
                  !activeFocusId || focusedAncestors.has(branch.id);
                const isSelected = selectedBranchId === branch.id;
                const isActive =
                  hoveredBranchId === branch.id || isSelected;
                const nodeColor = isActive
                  ? ACCENT_HEX
                  : branch.isRoot
                    ? '#FFFFFF'
                    : branch.color;
                const pillW = Math.max(76, branch.id.length * 8 + 20);

                return (
                  <g
                    key={`node-${branch.id}`}
                    transform={`translate(${branch.x}, ${branch.y})`}
                    style={{
                      cursor: 'pointer',
                      opacity: isHighlighted ? 1 : 0.2,
                      transition: 'opacity 160ms ease',
                    }}
                    onMouseEnter={() => setHoveredBranchId(branch.id)}
                    onMouseLeave={() => setHoveredBranchId(null)}
                    onClick={() =>
                      setSelectedBranchId((prev) =>
                        prev === branch.id ? null : branch.id
                      )
                    }
                  >
                    <circle
                      r={branch.isRoot ? 15 : 14}
                      fill={nodeColor}
                      opacity={isActive ? 0.26 : 0.14}
                    />
                    <circle
                      r={branch.isRoot ? 8 : 7}
                      fill="#040406"
                      stroke={nodeColor}
                      strokeWidth={isActive ? 3 : 2.2}
                    />
                    <circle
                      r={branch.isRoot ? 3.2 : 2.8}
                      fill={nodeColor}
                    />
                    <rect
                      x={-pillW / 2}
                      y={branch.isRoot ? 14 : 12}
                      width={pillW}
                      height={34}
                      rx={6}
                      fill="#040406"
                      opacity={0.96}
                    />
                    <text
                      x={0}
                      y={branch.isRoot ? 28 : 26}
                      textAnchor="middle"
                      fill="#FFFFFF"
                      fontSize="13"
                      fontWeight="600"
                      fontFamily="Inter, sans-serif"
                    >
                      {branch.id}
                    </text>
                    <text
                      x={0}
                      y={branch.isRoot ? 42 : 40}
                      textAnchor="middle"
                      fill={isActive ? ACCENT_HEX : '#A1A1AA'}
                      fontSize="10"
                      fontWeight="500"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {branch.nMutations} muts
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Minimal bottom telemetry strip */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] pt-3.5 text-xs">
          <div className="flex flex-wrap items-center gap-5 font-mono-tech text-[10px] uppercase tracking-[0.12em] text-zinc-400">
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-white" />
              Normal DNA Root
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
              Primary / Active Branch
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2 w-2 rounded-full border border-zinc-400" />
              Private Gene Leaf
            </span>
          </div>

          <div className="flex items-center gap-3 font-mono-tech text-zinc-300">
            {activeBranch ? (
              <>
                <span>
                  <span className="font-semibold text-white">{activeBranch.id}</span> ·{' '}
                  {activeBranch.nMutations} mutations
                  {activeBranch.distance !== undefined
                    ? ` · d=${activeBranch.distance.toFixed(2)}`
                    : ''}
                  {activeBranch.privateGenes.length > 0
                    ? ` · ${activeBranch.privateGenes.length} unique`
                    : ''}
                </span>
                {selectedBranchId && (
                  <button
                    type="button"
                    onClick={() => setSelectedBranchId(null)}
                    className="rounded border border-white/[0.12] px-2 py-0.5 text-[10px] uppercase tracking-[0.12em] text-zinc-300 transition-colors hover:border-white/[0.28] hover:text-white cursor-pointer"
                  >
                    Clear
                  </button>
                )}
              </>
            ) : (
              <span className="font-sans text-zinc-500">
                Hover or click any site node to isolate its lineage path.
              </span>
            )}
          </div>
        </div>
      </section>

      {/* 02 · Where Mutations Appeared */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div className="flex items-start gap-4">
            <span className="mt-1.5 font-mono-tech text-xs text-zinc-500">
              02
            </span>
            <div>
              <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                Where Mutations Appeared
              </h2>
              <p className="mt-1 text-sm text-zinc-400">
                Early trunk mutations shared everywhere vs. late changes unique to one site.
              </p>
            </div>
          </div>

          {/* Interactive clonal stage filter */}
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {(
              [
                { key: 'all', label: `All (${totalClassified})`, dot: '#E2E8F0' },
                { key: 'truncal', label: `Truncal (${truncalCount})`, dot: '#34D399' },
                { key: 'shared', label: `Shared (${sharedCount})`, dot: '#60A5FA' },
                { key: 'private', label: `Unique (${privateTotal})`, dot: '#A78BFA' },
              ] as const
            ).map((tab) => {
              const active = mutationFilter === tab.key;
              return (
                <button
                  key={tab.key}
                  type="button"
                  onClick={() => setMutationFilter(tab.key)}
                  className={`inline-flex items-center gap-2 rounded-full px-3 py-1.5 font-mono-tech transition-colors ${
                    active
                      ? 'bg-white/[0.12] text-white'
                      : 'bg-white/[0.03] text-zinc-400 hover:bg-white/[0.07] hover:text-zinc-200'
                  }`}
                >
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: tab.dot }}
                  />
                  {tab.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Proportional distribution strip + 40-cell clonal spectrum */}
        <div className="mb-10 grid grid-cols-1 items-center gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <div className="flex h-3.5 w-full gap-1 overflow-hidden rounded-full bg-white/[0.04] p-0.5">
              {truncalCount > 0 && (
                <div
                  className="h-full rounded-full bg-[#34D399] transition-all duration-300"
                  style={{
                    width: `${(truncalCount / totalClassified) * 100}%`,
                    opacity:
                      mutationFilter === 'all' || mutationFilter === 'truncal'
                        ? 1
                        : 0.2,
                  }}
                />
              )}
              {sharedCount > 0 && (
                <div
                  className="h-full rounded-full bg-[#60A5FA] transition-all duration-300"
                  style={{
                    width: `${(sharedCount / totalClassified) * 100}%`,
                    opacity:
                      mutationFilter === 'all' || mutationFilter === 'shared'
                        ? 1
                        : 0.2,
                  }}
                />
              )}
              {privateTotal > 0 && (
                <div
                  className="h-full rounded-full bg-[#A78BFA] transition-all duration-300"
                  style={{
                    width: `${(privateTotal / totalClassified) * 100}%`,
                    opacity:
                      mutationFilter === 'all' || mutationFilter === 'private'
                        ? 1
                        : 0.2,
                  }}
                />
              )}
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-6 text-xs text-zinc-400">
              <span className="font-mono-tech">
                <span className="text-[#34D399]">
                  {Math.round((truncalCount / totalClassified) * 100)}%
                </span>{' '}
                Truncal
              </span>
              <span className="font-mono-tech">
                <span className="text-[#60A5FA]">
                  {Math.round((sharedCount / totalClassified) * 100)}%
                </span>{' '}
                Shared Branch
              </span>
              <span className="font-mono-tech">
                <span className="text-[#A78BFA]">
                  {Math.round((privateTotal / totalClassified) * 100)}%
                </span>{' '}
                Site-Private
              </span>
            </div>
          </div>

          {/* 40-tile proportional spectrum */}
          <div className="flex flex-wrap items-center gap-1.5 lg:col-span-5 lg:justify-end">
            {Array.from({ length: 40 }, (_, idx) => {
              const tCut = Math.round((truncalCount / totalClassified) * 40);
              const sCut =
                tCut + Math.round((sharedCount / totalClassified) * 40);
              const kind =
                idx < tCut ? 'truncal' : idx < sCut ? 'shared' : 'private';
              const color =
                kind === 'truncal'
                  ? '#34D399'
                  : kind === 'shared'
                    ? '#60A5FA'
                    : '#A78BFA';
              const dimmed =
                mutationFilter !== 'all' && mutationFilter !== kind;
              return (
                <span
                  key={idx}
                  className="h-2.5 w-2.5 rounded-[3px] transition-opacity duration-200"
                  style={{
                    backgroundColor: color,
                    opacity: dimmed ? 0.14 : 0.9,
                  }}
                />
              );
            })}
          </div>
        </div>

        {/* Gene × Tumor Site OncoPrint Matrix */}
        {(() => {
          const rows: {
            id: string;
            gene: string;
            kind: 'truncal' | 'shared' | 'private';
            label: string;
            color: string;
            privateSite?: string;
          }[] = [
            ...evolve.truncal_mutations.map((gene) => ({
              id: `truncal-${gene}`,
              gene,
              kind: 'truncal' as const,
              label: 'Truncal',
              color: '#34D399',
            })),
            ...evolve.shared_branch_mutations.map((gene) => ({
              id: `shared-${gene}`,
              gene,
              kind: 'shared' as const,
              label: 'Shared',
              color: '#60A5FA',
            })),
            ...Object.entries(evolve.private_mutations).flatMap(
              ([site, genes]) =>
                genes.map((gene) => ({
                  id: `private-${site}-${gene}`,
                  gene,
                  kind: 'private' as const,
                  label: 'Unique',
                  color: '#A78BFA',
                  privateSite: site,
                }))
            ),
          ].filter(
            (r) => mutationFilter === 'all' || r.kind === mutationFilter
          );

          if (rows.length === 0) {
            return (
              <div className="border-t border-white/[0.08] py-8 text-sm text-zinc-500">
                No mutations in this category.
              </div>
            );
          }

          return (
            <div className="overflow-x-auto">
              <div className="w-full">
                {/* Matrix Header */}
                <div
                  className="grid items-center gap-3 border-b border-white/[0.08] pb-3 text-[11px] font-medium uppercase tracking-wider text-zinc-500"
                  style={{
                    gridTemplateColumns: `140px 100px repeat(${siteNames.length}, minmax(100px, 1fr))`,
                  }}
                >
                  <div>Gene</div>
                  <div>Origin Stage</div>
                  {siteNames.map((site) => (
                    <div key={site} className="text-center font-mono-tech text-zinc-300">
                      {site}
                    </div>
                  ))}
                </div>

                {/* Matrix Rows */}
                <div className="divide-y divide-white/[0.05]">
                  {rows.map((row) => {
                    const dimmed =
                      hoveredGene !== null && hoveredGene !== row.id;
                    return (
                      <div
                        key={row.id}
                        onMouseEnter={() => setHoveredGene(row.id)}
                        onMouseLeave={() => setHoveredGene(null)}
                        className="grid items-center gap-3 py-3 transition-opacity duration-150"
                        style={{
                          gridTemplateColumns: `140px 100px repeat(${siteNames.length}, minmax(100px, 1fr))`,
                          opacity: dimmed ? 0.25 : 1,
                        }}
                      >
                        <div className="flex items-center gap-2 font-mono-tech text-xs font-medium text-white">
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: row.color }}
                          />
                          {row.gene}
                        </div>

                        <div>
                          <span
                            className="inline-block rounded-full px-2.5 py-0.5 font-mono-tech text-[11px]"
                            style={{
                              backgroundColor: `${row.color}18`,
                              color: row.color,
                            }}
                          >
                            {row.label}
                          </span>
                        </div>

                        {row.kind === 'shared' ? (
                          <div
                            className="flex items-center justify-center rounded-lg py-2 font-mono-tech text-[11px]"
                            style={{
                              gridColumn: `span ${siteNames.length}`,
                              backgroundColor: 'rgba(96, 165, 250, 0.14)',
                              color: '#93C5FD',
                            }}
                          >
                            Shared across multiple branches
                          </div>
                        ) : (
                          siteNames.map((site) => {
                            const present =
                              row.kind === 'truncal' ||
                              row.privateSite === site;
                            return (
                              <div key={site} className="px-1">
                                <div
                                  className="flex h-7 items-center justify-center rounded-md font-mono-tech text-[11px] transition-all"
                                  style={{
                                    backgroundColor: present
                                      ? `${row.color}26`
                                      : 'rgba(255,255,255,0.03)',
                                    color: present ? row.color : 'rgba(255,255,255,0.18)',
                                  }}
                                >
                                  {present ? 'Mutated' : '—'}
                                </div>
                              </div>
                            );
                          })
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          );
        })()}
      </section>

      {/* 03 · Tumor Site Similarity Matrix */}
      {evolve.distance_matrix.length > 0 &&
        siteNames.length === evolve.distance_matrix.length && (
          <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
            <div className="mb-8 flex items-start gap-4">
              <span className="mt-1.5 font-mono-tech text-xs text-zinc-500">
                03
              </span>
              <div>
                <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                  Tumor Site Similarity
                </h2>
                <p className="mt-1 text-sm text-zinc-400">
                  Genetic distance between sampled sites (0.000 means identical driver profiles).
                </p>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full max-w-4xl border-separate border-spacing-1.5 text-xs font-mono-tech">
                <thead>
                  <tr>
                    <th className="pb-2 pr-4 text-left font-sans text-xs font-medium text-zinc-500">
                      Sampled Site
                    </th>
                    {siteNames.map((site, colIdx) => (
                      <th
                        key={site}
                        className={`pb-2 text-center font-medium transition-colors ${
                          hoveredCell?.c === colIdx
                            ? 'text-white'
                            : 'text-zinc-400'
                        }`}
                      >
                        {site}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {evolve.distance_matrix.map((row, rowIdx) => (
                    <tr key={siteNames[rowIdx]}>
                      <td
                        className={`pr-4 font-sans text-xs font-medium transition-colors ${
                          hoveredCell?.r === rowIdx
                            ? 'text-white'
                            : 'text-zinc-300'
                        }`}
                      >
                        {siteNames[rowIdx]}
                      </td>
                      {row.map((val, colIdx) => {
                        const norm = Math.min(1, Math.abs(val) / maxDist);
                        const isDiag = rowIdx === colIdx;
                        const isCrosshair =
                          hoveredCell !== null &&
                          (hoveredCell.r === rowIdx || hoveredCell.c === colIdx);
                        const dimmed =
                          hoveredCell !== null && !isCrosshair;

                        const bg = isDiag
                          ? 'rgba(255, 255, 255, 0.04)'
                          : `rgba(91, 92, 235, ${0.14 + norm * 0.56})`;

                        return (
                          <td
                            key={colIdx}
                            onMouseEnter={() =>
                              setHoveredCell({ r: rowIdx, c: colIdx })
                            }
                            onMouseLeave={() => setHoveredCell(null)}
                            className="rounded-lg px-3 py-2.5 text-center transition-opacity duration-150"
                            style={{
                              backgroundColor: bg,
                              color: isDiag ? '#71717A' : '#F4F4F5',
                              opacity: dimmed ? 0.35 : 1,
                            }}
                          >
                            {val.toFixed(3)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
    </div>
  );
}
