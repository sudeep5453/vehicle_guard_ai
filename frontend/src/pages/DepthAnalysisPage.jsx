import React, { useEffect, useState } from 'react';
import { Layers, Loader2, Play, Upload } from 'lucide-react';
import { api } from '../services/api';

export default function DepthAnalysisPage() {
  const [demoVideos, setDemoVideos] = useState([]);
  const [selectedVideo, setSelectedVideo] = useState('');
  const [frameIndex, setFrameIndex] = useState(30);
  const [depthThreshold, setDepthThreshold] = useState(0.18);
  const [customFile, setCustomFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    api.getVideos().then((res) => {
      const demos = res.demo_videos || [];
      setDemoVideos(demos);
      if (demos.length > 0) setSelectedVideo(demos[0].path);
    }).catch(() => {});
  }, []);

  const runAnalysis = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.analyzeDepth({
        file: customFile,
        videoPath: customFile ? null : selectedVideo,
        frameIndex,
        depthDiffThreshold: depthThreshold,
      });
      setResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const depthPairs = result?.comparisons?.depth_verification || [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">3D Monocular Depth Analysis (Intel/dpt-large)</h2>
        <p className="text-sm text-slate-400">
          Inspect relative depth heatmaps, object median depth samples, and depth-plane false alarm rejection.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Controls */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 grid grid-cols-1 md:grid-cols-4 gap-4 items-end">
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Source Demo Video</label>
          <select
            value={selectedVideo}
            onChange={(e) => {
              setSelectedVideo(e.target.value);
              setCustomFile(null);
            }}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          >
            {demoVideos.length === 0 && <option value="">Default Demo</option>}
            {demoVideos.map((v) => (
              <option key={v.path} value={v.path}>
                {v.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Or Upload Frame / Clip</label>
          <label className="flex items-center gap-2 cursor-pointer rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-300 hover:border-cyan-500/50">
            <Upload className="w-4 h-4 text-cyan-400 shrink-0" />
            <span className="truncate">{customFile ? customFile.name : 'Choose image/video...'}</span>
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.mp4,.avi"
              className="hidden"
              onChange={(e) => setCustomFile(e.target.files?.[0] || null)}
            />
          </label>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">
            Frame Index ({frameIndex}) &amp; Rel. Depth Diff (&le; {depthThreshold.toFixed(2)})
          </label>
          <div className="flex gap-2 items-center">
            <input
              type="number"
              min={0}
              max={5000}
              value={frameIndex}
              onChange={(e) => setFrameIndex(Number(e.target.value))}
              className="w-20 rounded-lg bg-[#050a14] border border-slate-700 px-2.5 py-2 text-sm text-slate-100"
            />
            <input
              type="range"
              min={0.05}
              max={0.5}
              step={0.01}
              value={depthThreshold}
              onChange={(e) => setDepthThreshold(Number(e.target.value))}
              className="flex-1 accent-cyan-400"
            />
          </div>
        </div>

        <button
          type="button"
          disabled={loading}
          onClick={runAnalysis}
          className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition disabled:opacity-50"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
          {loading ? 'Running DPT-Large...' : 'Analyze Frame Depth'}
        </button>
      </div>

      {/* Visual Comparison */}
      {result && (
        <>
          <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/5 px-4 py-2.5 text-xs text-cyan-200 flex items-center justify-between flex-wrap gap-2">
            <span>{result.depth_note}</span>
            <span>DPT-Large Latency: <strong>{result.depth_latency_ms} ms</strong></span>
          </div>

          {!result.depth_available && result.depth_fallback_reason && (
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-300">
              Fallback Notice: {result.depth_fallback_reason}
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
              <h3 className="text-sm font-semibold text-white mb-2">Annotated Detection Frame</h3>
              <img
                src={`data:image/jpeg;base64,${result.original_b64}`}
                alt="Annotated source frame"
                className="w-full rounded-lg border border-slate-800"
              />
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
              <h3 className="text-sm font-semibold text-white mb-2 flex items-center gap-2">
                <Layers className="w-4 h-4 text-cyan-400" />
                Monocular Relative Depth Heatmap (Inferno)
              </h3>
              {result.depth_heatmap_b64 ? (
                <img
                  src={`data:image/jpeg;base64,${result.depth_heatmap_b64}`}
                  alt="Relative depth heatmap"
                  className="w-full rounded-lg border border-slate-800"
                />
              ) : (
                <div className="aspect-video rounded-lg border border-slate-800 bg-black flex items-center justify-center text-xs text-slate-400 p-4 text-center">
                  Depth heatmap unavailable; Adaptive Perspective fallback used.
                </div>
              )}
            </div>
          </div>

          {/* Relative Depth Measurements & Pair Verification */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
              <h3 className="text-sm font-semibold text-white mb-3">Detected Object Relative Depths</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="py-2">Tag</th>
                      <th className="py-2">Class</th>
                      <th className="py-2">Confidence</th>
                      <th className="py-2">Median Rel. Depth [0-1]</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {result.objects.map((o) => (
                      <tr key={o.id}>
                        <td className="py-2 font-semibold text-cyan-300">{o.label}</td>
                        <td className="py-2 text-slate-200">{o.class_name}</td>
                        <td className="py-2 text-slate-400">{o.confidence}</td>
                        <td className="py-2 font-mono text-white">{o.relative_depth ?? 'N/A'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
              <h3 className="text-sm font-semibold text-white mb-3">3D Proximity Verification Results</h3>
              <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                {depthPairs.length === 0 ? (
                  <p className="text-xs text-slate-500">No person-vehicle pairs found in this frame.</p>
                ) : (
                  depthPairs.map((p, i) => (
                    <div key={i} className="rounded-lg border border-slate-800 bg-[#060d1c] p-3 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-white">
                          Person P{p.person_id} &harr; Vehicle V{p.vehicle_id}
                        </span>
                        <span
                          className={`px-2 py-0.5 rounded font-semibold ${
                            p.is_proximate
                              ? 'bg-amber-500/20 text-amber-300'
                              : p.rejected_by_depth
                              ? 'bg-emerald-500/20 text-emerald-300'
                              : 'bg-slate-700/40 text-slate-300'
                          }`}
                        >
                          {p.is_proximate
                            ? 'VERIFIED PROXIMITY'
                            : p.rejected_by_depth
                            ? 'FALSE ALARM REJECTED (3D DEPTH)'
                            : 'DISTANT'}
                        </span>
                      </div>
                      <p className="text-slate-400 mt-1">{p.reason}</p>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
