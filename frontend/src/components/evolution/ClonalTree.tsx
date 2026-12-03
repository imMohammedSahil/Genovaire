import { useMemo } from 'react';
import * as d3 from 'd3';
import { EvolveResponse } from '../../api/client';
import { GitBranch, AlertCircle } from 'lucide-react';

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

export function ClonalTree({ evolve, loading }: Props) {
  const layout = useMemo(() => {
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
    const width = 560;
    const height = 280;
    const treeLayout = d3.tree<HierarchyDatum>().size([height - 60, width - 160]);
    treeLayout(root);

    return { root, width, height };
  }, [evolve]);

  if (loading) {
    return (
      <div className="h-[460px] flex items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 text-slate-400">
        Reconstructing clonal evolution tree...
      </div>
    );
  }

  if (!evolve || !layout) {
    return (
      <div className="h-[460px] flex items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 text-slate-400">
        Load the multi-site evolution demo to inspect clonal lineage.
      </div>
    );
  }

  const siteNames = evolve.nodes.filter((n) => n.id.toLowerCase() !== 'germline').map((n) => n.id);

  return (
    <div className="space-y-4">
      {evolve.is_synthetic_demo && (
        <div className="flex items-center gap-2 px-3.5 py-2 rounded-lg border border-amber-500/40 bg-amber-500/10 text-amber-200 text-xs">
          <AlertCircle className="w-4 h-4 shrink-0 text-amber-400" />
          <span>
            <strong>Synthetic Multi-Site Benchmark Mode:</strong> This clonal tree demonstrates shared-intersection
            phylogenetic reconstruction on a simulated multi-biopsy lineage.
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-emerald-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                Clonal Evolution Tree ({evolve.patient_id})
              </h3>
            </div>
            <span className="text-xs text-slate-400 font-mono">
              Shared Panel: {evolve.n_shared_sequenced_genes} genes
            </span>
          </div>

          <div className="overflow-x-auto rounded-lg bg-slate-950 border border-slate-800/80 p-2">
            <svg viewBox={`0 0 ${layout.width} ${layout.height}`} className="w-full h-[280px]">
              <g transform="translate(70, 30)">
                {layout.root.links().map((link, idx) => {
                  const sx = link.source.y ?? 0;
                  const sy = link.source.x ?? 0;
                  const tx = link.target.y ?? 0;
                  const ty = link.target.x ?? 0;
                  const pathD = `M${sx},${sy} C${(sx + tx) / 2},${sy} ${(sx + tx) / 2},${ty} ${tx},${ty}`;
                  const dist = link.target.data.distance;
                  return (
                    <g key={idx}>
                      <path d={pathD} fill="none" stroke="#475569" strokeWidth={2.2} />
                      {dist !== undefined && (
                        <text
                          x={(sx + tx) / 2}
                          y={(sy + ty) / 2 - 6}
                          textAnchor="middle"
                          className="fill-slate-400 text-[10px] font-mono"
                        >
                          d={dist.toFixed(2)}
                        </text>
                      )}
                    </g>
                  );
                })}

                {layout.root.descendants().map((node) => {
                  const cx = node.y ?? 0;
                  const cy = node.x ?? 0;
                  const isRoot = node.data.id.toLowerCase() === 'germline';
                  return (
                    <g key={node.data.id} transform={`translate(${cx},${cy})`}>
                      <circle
                        r={isRoot ? 9 : 11}
                        fill={isRoot ? '#64748b' : '#10b981'}
                        stroke="#ecfdf5"
                        strokeWidth={2}
                      />
                      <text
                        x={0}
                        y={-16}
                        textAnchor="middle"
                        className="fill-slate-100 text-[11px] font-semibold"
                      >
                        {node.data.id}
                      </text>
                      <text
                        x={0}
                        y={22}
                        textAnchor="middle"
                        className="fill-slate-400 text-[10px] font-mono"
                      >
                        {node.data.n_mutations} muts
                      </text>
                    </g>
                  );
                })}
              </g>
            </svg>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Mutation Decomposition
          </h4>

          <div>
            <div className="text-xs text-emerald-300 font-medium mb-1">
              Truncal (Shared All Sites: {evolve.truncal_mutations.length})
            </div>
            <div className="flex flex-wrap gap-1.5">
              {evolve.truncal_mutations.length > 0 ? (
                evolve.truncal_mutations.map((g) => (
                  <span key={g} className="px-2 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-emerald-200 font-mono text-xs">
                    {g}
                  </span>
                ))
              ) : (
                <span className="text-xs text-slate-500">None</span>
              )}
            </div>
          </div>

          <div>
            <div className="text-xs text-sky-300 font-medium mb-1">
              Shared Branch ({evolve.shared_branch_mutations.length})
            </div>
            <div className="flex flex-wrap gap-1.5">
              {evolve.shared_branch_mutations.length > 0 ? (
                evolve.shared_branch_mutations.map((g) => (
                  <span key={g} className="px-2 py-0.5 rounded bg-sky-500/15 border border-sky-500/30 text-sky-200 font-mono text-xs">
                    {g}
                  </span>
                ))
              ) : (
                <span className="text-xs text-slate-500">None</span>
              )}
            </div>
          </div>

          <div className="pt-2 border-t border-slate-800 space-y-2">
            <div className="text-xs text-purple-300 font-medium">Site-Private Mutations</div>
            {Object.entries(evolve.private_mutations).map(([site, genes]) => (
              <div key={site} className="text-xs">
                <span className="text-slate-300 font-medium">{site}: </span>
                <span className="font-mono text-slate-400">
                  {genes.length > 0 ? genes.join(', ') : 'None'}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {evolve.distance_matrix.length > 0 && siteNames.length === evolve.distance_matrix.length && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">
            Pairwise Driver-Weighted Divergence Matrix
          </h4>
          <div className="overflow-x-auto">
            <table className="text-xs font-mono border-collapse">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-400">Site</th>
                  {siteNames.map((s) => (
                    <th key={s} className="p-2 text-center text-slate-300">
                      {s}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {evolve.distance_matrix.map((row, i) => (
                  <tr key={siteNames[i]} className="border-t border-slate-800">
                    <td className="p-2 text-slate-300 font-sans font-medium">{siteNames[i]}</td>
                    {row.map((val, j) => (
                      <td
                        key={j}
                        className="p-2 text-center rounded"
                        style={{
                          backgroundColor: `rgba(56, 189, 248, ${Math.min(0.45, val * 0.45)})`,
                        }}
                      >
                        {val.toFixed(3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
