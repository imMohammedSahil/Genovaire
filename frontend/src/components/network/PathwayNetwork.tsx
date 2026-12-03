import { useEffect, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import { ExplainResponse } from '../../api/client';
import { Network, Sparkles } from 'lucide-react';

interface Props {
  explain: ExplainResponse | null;
  loading: boolean;
}

export function PathwayNetwork({ explain, loading }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [selectedNode, setSelectedNode] = useState<{
    id: string;
    label: string;
    type: string;
    score?: number;
  } | null>(null);

  useEffect(() => {
    if (!containerRef.current || !explain) return;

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
            color: '#f8fafc',
            'font-size': '11px',
            'font-weight': 600,
            'text-valign': 'bottom',
            'text-margin-y': 6,
            'text-outline-color': '#020617',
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
            'background-color': '#a855f7',
            'border-color': '#e9d5ff',
            'border-width': 2,
            shape: 'round-rectangle',
            width: 38,
            height: 32,
          },
        },
        {
          selector: 'node[type="origin"]',
          style: {
            'background-color': '#10b981',
            'border-color': '#a7f3d0',
            'border-width': 3,
            shape: 'diamond',
            width: 48,
            height: 48,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 'mapData(weight, 0, 1, 1.5, 5)',
            'line-color': '#64748b',
            'target-arrow-color': '#94a3b8',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
            opacity: 0.78,
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-color': '#fbbf24',
            'border-width': 4,
          },
        },
      ],
      layout: {
        name: 'breadthfirst',
        directed: true,
        padding: 28,
        spacingFactor: 1.25,
      },
    });

    cy.on('tap', 'node', (evt) => {
      const d = evt.target.data();
      setSelectedNode({
        id: d.id,
        label: d.label,
        type: d.type,
        score: typeof d.score === 'number' ? d.score : undefined,
      });
    });

    setSelectedNode(null);

    return () => {
      cy.destroy();
    };
  }, [explain]);

  if (loading) {
    return (
      <div className="h-[460px] flex items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 text-slate-400">
        Computing pathway-grounded attributions...
      </div>
    );
  }

  if (!explain) {
    return (
      <div className="h-[460px] flex items-center justify-center rounded-xl border border-slate-800 bg-slate-900/60 text-slate-400">
        Run a prediction to view the Gene → Pathway → Origin network.
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
      <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <Network className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-semibold text-slate-100">
              Cytoscape Evidence Graph: Gene → Pathway → {explain.predicted_origin}
            </h3>
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-400">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-sky-400 inline-block" /> Gene
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-sm bg-purple-500 inline-block" /> Pathway
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rotate-45 bg-emerald-500 inline-block" /> Origin
            </span>
          </div>
        </div>

        <div
          ref={containerRef}
          className="w-full h-[380px] rounded-lg bg-slate-950/90 border border-slate-800/80"
        />

        {selectedNode ? (
          <div className="mt-3 px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-xs flex items-center justify-between">
            <div>
              <span className="uppercase tracking-wider text-slate-400 mr-2">{selectedNode.type}:</span>
              <span className="font-semibold text-slate-100">{selectedNode.label}</span>
            </div>
            {selectedNode.score !== undefined && (
              <span className="font-mono text-sky-400">Attribution: {selectedNode.score.toFixed(4)}</span>
            )}
          </div>
        ) : (
          <p className="mt-3 text-xs text-slate-500">
            Click any node in the graph to inspect its attribution score, or drag/scroll to zoom.
          </p>
        )}
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-4">
        <div>
          <div className="flex items-center gap-1.5 mb-2">
            <Sparkles className="w-4 h-4 text-purple-400" />
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Top Pathways
            </h4>
          </div>
          <div className="space-y-2">
            {explain.top_pathways.slice(0, 6).map((p) => {
              const maxScore = Math.max(...explain.top_pathways.map((x) => Math.abs(x.score)), 1e-6);
              const pct = Math.min(100, (Math.abs(p.score) / maxScore) * 100);
              return (
                <div key={p.pathway} className="text-xs">
                  <div className="flex justify-between text-slate-300 mb-0.5">
                    <span className="truncate pr-2">{p.pathway}</span>
                    <span className="font-mono text-purple-300">{p.score.toFixed(3)}</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div className="h-full bg-purple-500 rounded-full" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="pt-3 border-t border-slate-800">
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-2">
            Top Mutated Genes
          </h4>
          <div className="space-y-2">
            {explain.top_genes.slice(0, 6).map((g) => {
              const maxScore = Math.max(...explain.top_genes.map((x) => Math.abs(x.score)), 1e-6);
              const pct = Math.min(100, (Math.abs(g.score) / maxScore) * 100);
              return (
                <div key={g.gene} className="text-xs">
                  <div className="flex justify-between text-slate-300 mb-0.5">
                    <span className="font-mono">{g.gene}</span>
                    <span className="font-mono text-sky-300">{g.score.toFixed(3)}</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                    <div className="h-full bg-sky-400 rounded-full" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
