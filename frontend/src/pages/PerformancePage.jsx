import React, { useCallback, useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BarChart3, Loader2, Play, RefreshCw } from 'lucide-react';
import { api } from '../services/api';

export default function PerformancePage() {
  const [metricsData, setMetricsData] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');

  const loadMetrics = useCallback(async () => {
    try {
      const res = await api.getMetrics();
      setMetricsData(res);
      setRunning(Boolean(res.evaluation_running));
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadMetrics();
    const timer = setInterval(loadMetrics, 4000);
    return () => clearInterval(timer);
  }, [loadMetrics]);

  const handleRunEval = async () => {
    try {
      await api.triggerEvaluation({ max_samples: 150, run_depth: true });
      setRunning(true);
      await loadMetrics();
    } catch (err) {
      setError(err.message);
    }
  };

  const measured = metricsData?.measured_results;
  const strategies = measured?.spatial_strategies || {};
  const detection = measured?.object_detection || {};
  const refBench = metricsData?.abstract_reference_benchmarks || {};
  const charts = metricsData?.charts || [];

  const comparisonChartData = [
    {
      name: 'Fixed 2D',
      Precision: strategies.fixed_2d?.precision ?? 0,
      Recall: strategies.fixed_2d?.recall ?? 0,
      F1: strategies.fixed_2d?.f1_score ?? 0,
      Accuracy: strategies.fixed_2d?.accuracy ?? 0,
      FPS: strategies.fixed_2d?.avg_fps ?? 0,
    },
    {
      name: 'Adaptive Perspective',
      Precision: strategies.adaptive_perspective?.precision ?? 0,
      Recall: strategies.adaptive_perspective?.recall ?? 0,
      F1: strategies.adaptive_perspective?.f1_score ?? 0,
      Accuracy: strategies.adaptive_perspective?.accuracy ?? 0,
      FPS: strategies.adaptive_perspective?.avg_fps ?? 0,
    },
    {
      name: '3D Depth Verification',
      Precision: strategies.depth_verification?.precision ?? 0,
      Recall: strategies.depth_verification?.recall ?? 0,
      F1: strategies.depth_verification?.f1_score ?? 0,
      Accuracy: strategies.depth_verification?.accuracy ?? 0,
      FPS: strategies.depth_verification?.avg_fps ?? 0,
    },
  ];

  const refChartData = [
    {
      name: 'Adaptive (Abstract Ref)',
      Precision: refBench.adaptive_perspective?.precision ?? 0.88,
      Recall: refBench.adaptive_perspective?.recall ?? 0.91,
      F1: refBench.adaptive_perspective?.f1_score ?? 0.89,
    },
    {
      name: '3D Depth (Abstract Ref)',
      Precision: refBench.depth_verification?.precision ?? 0.95,
      Recall: null,
      F1: refBench.depth_verification?.f1_score ?? 0.92,
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Experimental Performance &amp; Benchmarks</h2>
          <p className="text-sm text-slate-400">
            Independently measured metrics on held-out test data, separated from object detection mAP and abstract reference benchmarks.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={running}
            onClick={handleRunEval}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition disabled:opacity-50"
          >
            {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            {running ? 'Evaluating...' : 'Run Evaluation'}
          </button>
          <button
            type="button"
            onClick={loadMetrics}
            className="p-2 rounded-lg bg-[#091225] border border-slate-800 text-slate-300 hover:text-white"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {!measured ? (
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-10 text-center">
          <BarChart3 className="w-10 h-10 text-slate-600 mx-auto mb-3" />
          <p className="text-sm text-slate-300 font-medium">No measured evaluation results found yet.</p>
          <p className="text-xs text-slate-500 mt-1">
            Click &ldquo;Run Evaluation&rdquo; to evaluate Fixed 2D, Adaptive Perspective, and 3D Depth Verification on the held-out test set.
          </p>
        </div>
      ) : (
        <>
          {/* Metadata Banner */}
          <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 grid grid-cols-2 md:grid-cols-4 gap-4 text-xs">
            <div>
              <p className="text-slate-400">Evaluated Samples</p>
              <p className="text-white font-semibold mt-0.5">{measured.metadata?.evaluated_samples ?? 0}</p>
            </div>
            <div>
              <p className="text-slate-400">Device / Hardware</p>
              <p className="text-white font-semibold mt-0.5">{measured.metadata?.device_name ?? 'CPU'}</p>
            </div>
            <div>
              <p className="text-slate-400">YOLO Model</p>
              <p className="text-cyan-300 font-semibold mt-0.5">{measured.metadata?.yolo_model ?? 'yolo11n.pt'}</p>
            </div>
            <div>
              <p className="text-slate-400">Object Detection mAP@50</p>
              <p className="text-emerald-400 font-semibold mt-0.5">
                {detection.map50 !== undefined && detection.map50 !== null ? Number(detection.map50).toFixed(4) : 'N/A'}
              </p>
            </div>
          </div>

          {measured.limitations && measured.limitations.length > 0 && (
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
              <strong>Evaluation Notes / Limitations:</strong> {measured.limitations.join(' | ')}
            </div>
          )}

          {/* Measured Spatial Strategy Table */}
          <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 overflow-x-auto">
            <h3 className="text-sm font-semibold text-white mb-3">Measured Spatial Strategy Comparison</h3>
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-4">Strategy</th>
                  <th className="py-2 pr-4">TP / FP / TN / FN</th>
                  <th className="py-2 pr-4">Precision</th>
                  <th className="py-2 pr-4">Recall</th>
                  <th className="py-2 pr-4">F1-Score</th>
                  <th className="py-2 pr-4">Accuracy</th>
                  <th className="py-2 pr-4">Avg FPS</th>
                  <th className="py-2 pr-4">Latency (ms)</th>
                  <th className="py-2">FA Reduction vs Fixed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {['fixed_2d', 'adaptive_perspective', 'depth_verification'].map((k) => {
                  const m = strategies[k] || {};
                  return (
                    <tr key={k}>
                      <td className="py-2.5 pr-4 font-semibold text-cyan-300">{m.label || k}</td>
                      <td className="py-2.5 pr-4 font-mono text-slate-300">
                        {m.tp ?? 0} / {m.fp ?? 0} / {m.tn ?? 0} / {m.fn ?? 0}
                      </td>
                      <td className="py-2.5 pr-4 text-white font-semibold">{Number(m.precision ?? 0).toFixed(3)}</td>
                      <td className="py-2.5 pr-4 text-white">{Number(m.recall ?? 0).toFixed(3)}</td>
                      <td className="py-2.5 pr-4 text-emerald-400 font-semibold">{Number(m.f1_score ?? 0).toFixed(3)}</td>
                      <td className="py-2.5 pr-4 text-slate-200">{Number(m.accuracy ?? 0).toFixed(3)}</td>
                      <td className="py-2.5 pr-4 text-cyan-400 font-semibold">{Number(m.avg_fps ?? 0).toFixed(1)}</td>
                      <td className="py-2.5 pr-4 text-slate-300">{Number(m.avg_latency_ms ?? 0).toFixed(2)}</td>
                      <td className="py-2.5 text-amber-300 font-semibold">
                        {m.false_alarm_reduction_pct !== undefined
                          ? `${Number(m.false_alarm_reduction_pct).toFixed(1)}%`
                          : 'Baseline'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* Interactive Recharts Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
              <h3 className="text-sm font-semibold text-white mb-3">Measured Quality Metrics (Precision / Recall / F1 / Acc)</h3>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={comparisonChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                    <YAxis domain={[0, 1]} stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: '#081124', borderColor: '#1e293b' }} />
                    <Legend />
                    <Bar dataKey="Precision" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Recall" fill="#10b981" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="F1" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Accuracy" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
              <h3 className="text-sm font-semibold text-white mb-3">Measured Pipeline Throughput (FPS) &amp; Abstract Reference</h3>
              <div className="grid grid-cols-1 gap-4">
                <div className="h-44">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={comparisonChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
                      <Tooltip contentStyle={{ backgroundColor: '#081124', borderColor: '#1e293b' }} />
                      <Bar dataKey="FPS" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#050a14] p-3 text-xs text-slate-400">
                  <p className="font-semibold text-slate-200 mb-1">Reference Benchmarks from Project Abstract (Separate Literature Target):</p>
                  <p>
                    Adaptive Perspective: Precision {refBench.adaptive_perspective?.precision}, Recall{' '}
                    {refBench.adaptive_perspective?.recall}, F1 {refBench.adaptive_perspective?.f1_score}, FPS{' '}
                    {refBench.adaptive_perspective?.fps} (~{refBench.adaptive_perspective?.false_alarm_reduction_vs_fixed_pct}% false alarm reduction).
                    3D Depth Verification: Precision {refBench.depth_verification?.precision}, F1 {refBench.depth_verification?.f1_score}.
                  </p>
                </div>
              </div>
            </div>
          </div>

          {/* Generated Confusion Matrices & Matplotlib Charts */}
          {charts.length > 0 && (
            <div className="rounded-xl border border-slate-800 bg-[#091225] p-5">
              <h3 className="text-sm font-semibold text-white mb-3">Generated Evaluation Charts &amp; Confusion Matrices</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {charts.map((c) => (
                  <div key={c.name} className="rounded-lg border border-slate-800 bg-[#050a14] p-2">
                    <p className="text-[11px] text-slate-400 mb-1.5 px-1 truncate">{c.name}</p>
                    <img src={c.url} alt={c.name} className="w-full rounded" />
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
