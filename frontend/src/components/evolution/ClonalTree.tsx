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

const CLADE_PALETTE = [
  '#60A5FA', // luminous blue
  '#A78BFA', // violet
  '#34D399', // emerald
  '#FBBF24', // warm gold
  '#F472B6', // rose
  '#38BDF8', // cyan
];

export function ClonalTree({ evolve, loading }: Props) {
  const [hoveredBranchId, setHoveredBranchId] = useState<string | null>(null);
  const [selectedBranchId, setSelectedBranchId] = useState<string | null>(null);
  const [hoveredCell, setHoveredCell] = useState<{ r: number; c: number } | null>(
    null
  );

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
    <div className="space-y-6">
      {/* 01 · Luminous Clonal Evolution Tree */}
      <section className="px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div className="flex items-start gap-4">
            <span className="mt-1.5 font-mono-tech text-xs text-zinc-500">
              01
            </span>
            <div>
              <h2 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">
                Clonal Evolution Tree
              </h2>
              <p className="mt-1 text-sm text-zinc-400">
                How the tumor branched from normal DNA into separate sampled sites.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="rounded-full border border-white/[0.12] px-3 py-1 font-mono-tech text-zinc-300">
              {evolve.patient_id}
            </span>
            <span className="rounded-full border border-white/[0.12] px-3 py-1 font-mono-tech text-zinc-400">
              {evolve.n_shared_sequenced_genes} shared genes
            </span>
            {evolve.is_synthetic_demo && (
              <span className="rounded-full bg-amber-500/15 px-3 py-1 font-mono-tech text-amber-300">
                Demo Lineage
              </span>
            )}
          </div>
        </div>

        {/* Deep atmospheric botanical phylogeny canvas */}
        <div
          className="relative overflow-hidden rounded-2xl border border-white/[0.10]"
          style={{
            background:
              'radial-gradient(ellipse at 50% 62%, #0E1729 0%, #050810 48%, #000000 100%)',
          }}
        >
          <div className="w-full overflow-x-auto">
            <svg
              viewBox={`0 0 ${treeGeometry.width} ${treeGeometry.height}`}
              className="h-auto min-w-[760px] w-full select-none"
            >
              <defs>
                <filter
                  id="clonal-glow"
                  x="-40%"
                  y="-40%"
                  width="180%"
                  height="180%"
                >
                  <feGaussianBlur stdDeviation="3.2" result="blur" />
                  <feMerge>
                    <feMergeNode in="blur" />
                    <feMergeNode in="SourceGraphic" />
                  </feMerge>
                </filter>

                <linearGradient
                  id="trunk-aura"
                  x1="0%"
                  y1="100%"
                  x2="0%"
                  y2="0%"
                >
                  <stop offset="0%" stopColor="#60A5FA" stopOpacity="0.1" />
                  <stop offset="50%" stopColor="#93C5FD" stopOpacity="0.65" />
                  <stop offset="100%" stopColor="#FFFFFF" stopOpacity="0.95" />
                </linearGradient>
              </defs>

              {/* Subtle radial atmospheric rings behind canopy */}
              <circle
                cx={treeGeometry.width / 2}
                cy={260}
                r={175}
                fill="none"
                stroke="rgba(255,255,255,0.03)"
                strokeDasharray="3 6"
              />
              <circle
                cx={treeGeometry.width / 2}
                cy={260}
                r={275}
                fill="none"
                stroke="rgba(255,255,255,0.025)"
                strokeDasharray="3 8"
              />

              {/* Root trunk entry filament */}
              {treeGeometry.branches
                .filter((b) => b.isRoot)
                .map((rootB) => (
                  <g key="root-stem">
                    <path
                      d={`M ${rootB.x} ${treeGeometry.height} C ${rootB.x - 10} ${
                        rootB.y + 38
                      }, ${rootB.x + 8} ${rootB.y + 18}, ${rootB.x} ${rootB.y}`}
                      fill="none"
                      stroke="url(#trunk-aura)"
                      strokeWidth={6}
                      strokeLinecap="round"
                      filter="url(#clonal-glow)"
                    />
                    <path
                      d={`M ${rootB.x - 5} ${treeGeometry.height} C ${rootB.x - 14} ${
                        rootB.y + 34
                      }, ${rootB.x + 2} ${rootB.y + 16}, ${rootB.x} ${rootB.y}`}
                      fill="none"
                      stroke="#93C5FD"
                      strokeWidth={1.2}
                      opacity={0.55}
                    />
                  </g>
                ))}

              {/* Flowing organic multi-strand clonal branches */}
              {treeGeometry.branches
                .filter((b) => !b.isRoot)
                .map((branch) => {
                  const isHighlighted =
                    !activeFocusId || focusedAncestors.has(branch.id);
                  const midY = (branch.parentY + branch.y) / 2;
                  const pathD = `M ${branch.parentX} ${branch.parentY} C ${branch.parentX} ${midY}, ${branch.x} ${midY}, ${branch.x} ${branch.y}`;
                  const strandA = `M ${branch.parentX - 2} ${branch.parentY} C ${
                    branch.parentX - 10
                  } ${midY + 6}, ${branch.x - 8} ${midY - 6}, ${branch.x} ${
                    branch.y
                  }`;
                  const strandB = `M ${branch.parentX + 2} ${branch.parentY} C ${
                    branch.parentX + 10
                  } ${midY - 6}, ${branch.x + 8} ${midY + 6}, ${branch.x} ${
                    branch.y
                  }`;

                  return (
                    <g
                      key={`edge-${branch.id}`}
                      style={{
                        opacity: isHighlighted ? 1 : 0.14,
                        transition: 'opacity 180ms ease',
                      }}
                    >
                      {/* Outer soft filament strands */}
                      <path
                        d={strandA}
                        fill="none"
                        stroke={branch.color}
                        strokeWidth={1}
                        opacity={0.38}
                      />
                      <path
                        d={strandB}
                        fill="none"
                        stroke={branch.color}
                        strokeWidth={1}
                        opacity={0.38}
                      />
                      {/* Primary glowing branch */}
                      <path
                        d={pathD}
                        fill="none"
                        stroke={branch.color}
                        strokeWidth={2.4}
                        strokeLinecap="round"
                        filter="url(#clonal-glow)"
                      />

                      {branch.distance !== undefined && (
                        <text
                          x={(branch.parentX + branch.x) / 2}
                          y={midY - 6}
                          textAnchor="middle"
                          fill="#94A3B8"
                          fontSize="10"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          d={branch.distance.toFixed(2)}
                        </text>
                      )}
                    </g>
                  );
                })}

              {/* Radial canopy mutation filaments & glowing leaf dots */}
              {treeGeometry.leaves.map((leaf) => {
                const isHighlighted =
                  !activeFocusId || activeFocusId === leaf.siteId;
                const ctrlR = 32;
                const cx1 = leaf.parentX + Math.cos(leaf.angle - 0.12) * ctrlR;
                const cy1 = leaf.parentY + Math.sin(leaf.angle - 0.12) * ctrlR;
                const d = `M ${leaf.parentX} ${leaf.parentY} Q ${cx1} ${cy1} ${leaf.x} ${leaf.y}`;
                const anchorRight = Math.cos(leaf.angle) >= -0.1;
                const labelX = leaf.x + Math.cos(leaf.angle) * 10;
                const labelY = leaf.y + Math.sin(leaf.angle) * 10;

                return (
                  <g
                    key={leaf.id}
                    style={{
                      opacity: isHighlighted ? 1 : 0.12,
                      transition: 'opacity 180ms ease',
                    }}
                  >
                    <path
                      d={d}
                      fill="none"
                      stroke={leaf.color}
                      strokeWidth={1.15}
                      opacity={0.62}
                    />
                    <circle
                      cx={leaf.x}
                      cy={leaf.y}
                      r={3.2}
                      fill={leaf.color}
                      filter="url(#clonal-glow)"
                    />
                    <circle cx={leaf.x} cy={leaf.y} r={1.4} fill="#FFFFFF" />
                    <text
                      x={labelX}
                      y={labelY + 3}
                      textAnchor={anchorRight ? 'start' : 'end'}
                      fill="#E4E4E7"
                      fontSize="10"
                      fontWeight="500"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {leaf.gene}
                    </text>
                  </g>
                );
              })}

              {/* Branch nodes (Root + Sample Sites) */}
              {treeGeometry.branches.map((branch) => {
                const isHighlighted =
                  !activeFocusId || focusedAncestors.has(branch.id);
                const isSelected = selectedBranchId === branch.id;

                return (
                  <g
                    key={`node-${branch.id}`}
                    transform={`translate(${branch.x}, ${branch.y})`}
                    style={{
                      cursor: 'pointer',
                      opacity: isHighlighted ? 1 : 0.2,
                      transition: 'opacity 180ms ease',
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
                      r={branch.isRoot ? 15 : 13}
                      fill={branch.color}
                      opacity={isSelected ? 0.28 : 0.15}
                    />
                    <circle
                      r={branch.isRoot ? 7.5 : 6.5}
                      fill={branch.color}
                      stroke="#FFFFFF"
                      strokeWidth={isSelected ? 2 : 1.2}
                      filter="url(#clonal-glow)"
                    />
                    <text
                      x={0}
                      y={branch.isRoot ? 26 : 23}
                      textAnchor="middle"
                      fill="#FFFFFF"
                      fontSize="12"
                      fontWeight="600"
                      fontFamily="Inter, sans-serif"
                    >
                      {branch.id}
                    </text>
                    <text
                      x={0}
                      y={branch.isRoot ? 39 : 36}
                      textAnchor="middle"
                      fill="#94A3B8"
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {branch.nMutations} muts
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Bottom telemetry bar */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.08] bg-black/50 px-5 py-3 text-xs">
            <div className="flex flex-wrap items-center gap-5 text-zinc-400">
              <span className="inline-flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-slate-200" />
                Normal DNA Root
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-[#60A5FA]" />
                Site Branches
              </span>
              <span className="inline-flex items-center gap-2">
                <span className="h-2 w-2 rounded-full bg-white" />
                Private Gene Leaf
              </span>
            </div>

            <div className="font-mono-tech text-zinc-300">
              {activeBranch ? (
                <span>
                  <span className="text-white">{activeBranch.id}</span> ·{' '}
                  {activeBranch.nMutations} mutations
                  {activeBranch.distance !== undefined
                    ? ` · d=${activeBranch.distance.toFixed(2)}`
                    : ''}
                  {activeBranch.privateGenes.length > 0
                    ? ` · ${activeBranch.privateGenes.length} unique`
                    : ''}
                </span>
              ) : null}
            </div>
          </div>
        </div>
      </section>

      {/* 02 · Where Mutations Appeared */}
      <section className="border-t border-white/[0.08] px-3 py-10 sm:px-6 sm:py-12">
        <div className="mb-8 flex items-start gap-4">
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

        {/* Proportional timeline bar */}
        <div className="mb-8">
          <div className="flex h-3 w-full overflow-hidden rounded-full bg-white/[0.05]">
            <div
              className="h-full bg-[#34D399] transition-all duration-300"
              style={{ width: `${(truncalCount / totalClassified) * 100}%` }}
            />
            <div
              className="h-full bg-[#60A5FA] transition-all duration-300"
              style={{ width: `${(sharedCount / totalClassified) * 100}%` }}
            />
            <div
              className="h-full bg-[#A78BFA] transition-all duration-300"
              style={{ width: `${(privateTotal / totalClassified) * 100}%` }}
            />
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-6 text-xs text-zinc-300">
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-[#34D399]" />
              Truncal ({truncalCount})
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-[#60A5FA]" />
              Shared Branch ({sharedCount})
            </span>
            <span className="inline-flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-[#A78BFA]" />
              Site-Private ({privateTotal})
            </span>
          </div>
        </div>

        {/* Open 3-column decomposition */}
        <div className="grid grid-cols-1 gap-8 md:grid-cols-3">
          {/* Truncal */}
          <div className="border-t border-white/[0.08] pt-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-400">
                Truncal (All Sites)
              </h3>
              <span className="font-mono-tech text-xs text-[#34D399]">
                {truncalCount}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {evolve.truncal_mutations.length > 0 ? (
                evolve.truncal_mutations.map((gene) => (
                  <span
                    key={gene}
                    className="inline-flex items-center gap-1.5 rounded-md bg-white/[0.05] px-2.5 py-1 font-mono-tech text-xs text-zinc-100"
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-[#34D399]" />
                    {gene}
                  </span>
                ))
              ) : (
                <span className="text-xs text-zinc-500">None detected</span>
              )}
            </div>
          </div>

          {/* Shared Branch */}
          <div className="border-t border-white/[0.08] pt-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-400">
                Shared Branch
              </h3>
              <span className="font-mono-tech text-xs text-[#60A5FA]">
                {sharedCount}
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {evolve.shared_branch_mutations.length > 0 ? (
                evolve.shared_branch_mutations.map((gene) => (
                  <span
                    key={gene}
                    className="inline-flex items-center gap-1.5 rounded-md bg-white/[0.05] px-2.5 py-1 font-mono-tech text-xs text-zinc-100"
                  >
                    <span className="h-1.5 w-1.5 rounded-full bg-[#60A5FA]" />
                    {gene}
                  </span>
                ))
              ) : (
                <span className="text-xs text-zinc-500">None detected</span>
              )}
            </div>
          </div>

          {/* Site-Private */}
          <div className="border-t border-white/[0.08] pt-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-xs font-medium uppercase tracking-wider text-zinc-400">
                Unique Per Site
              </h3>
              <span className="font-mono-tech text-xs text-[#A78BFA]">
                {privateTotal}
              </span>
            </div>
            <div className="space-y-3">
              {Object.entries(evolve.private_mutations).map(([site, genes]) => (
                <div key={site}>
                  <div className="mb-1.5 text-xs font-medium text-zinc-300">
                    {site}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {genes.length > 0 ? (
                      genes.map((gene) => (
                        <span
                          key={`${site}-${gene}`}
                          className="inline-flex items-center gap-1.5 rounded-md bg-white/[0.05] px-2 py-0.5 font-mono-tech text-xs text-zinc-200"
                        >
                          <span className="h-1.5 w-1.5 rounded-full bg-[#A78BFA]" />
                          {gene}
                        </span>
                      ))
                    ) : (
                      <span className="text-xs text-zinc-500">None</span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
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
