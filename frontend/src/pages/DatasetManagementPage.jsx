import React, { useCallback, useEffect, useState } from 'react';
import { Check, Database, Download, Loader2, RefreshCw, X } from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { api } from '../services/api';

const EVENT_LABELS = [
  'Normal activity',
  'Walking past a vehicle',
  'Person near parked vehicle',
  'Prolonged loitering',
  'Vehicle interaction',
  'Suspected theft attempt',
  'Suspected vandalism',
  'Unknown activity',
];

export default function DatasetManagementPage() {
  const [summary, setSummary] = useState(null);
  const [annotations, setAnnotations] = useState([]);
  const [originFilter, setOriginFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [datasetChoice, setDatasetChoice] = useState('meva');
  const [maxVideos, setMaxVideos] = useState(2);
  const [targetFrames, setTargetFrames] = useState(1500);
  const [error, setError] = useState('');

  const loadAll = useCallback(async () => {
    try {
      const [ds, anns] = await Promise.all([
        api.getDatasets(),
        api.getDatasetAnnotations({
          annotation_origin: originFilter,
          review_status: statusFilter,
          limit: 30,
        }),
      ]);
      setSummary(ds);
      setAnnotations(anns.items || []);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [originFilter, statusFilter]);

  useEffect(() => {
    loadAll();
    const timer = setInterval(loadAll, 5000);
    return () => clearInterval(timer);
  }, [loadAll]);

  const handleDownload = async () => {
    try {
      await api.downloadDatasets({
        dataset: datasetChoice,
        max_videos: Number(maxVideos),
        target_frames: Number(targetFrames),
      });
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleReviewItem = async (id, eventLabel, reviewStatus) => {
    try {
      await api.updateDatasetAnnotation(id, {
        event_label: eventLabel,
        review_status: reviewStatus,
        reviewer_notes: `Reviewed via Dataset Management UI`,
      });
      await loadAll();
    } catch (err) {
      setError(err.message);
    }
  };

  const splits = summary?.splits || {};
  const manifest = summary?.manifest || {};
  const dlState = summary?.download_state || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Dataset Management &amp; Annotation Review</h2>
          <p className="text-sm text-slate-400">
            Manage VIRAT Release 2.0 &amp; MEVA datasets, inspect train/val/test splits, and review event labels.
          </p>
        </div>

        <button
          type="button"
          onClick={loadAll}
          className="p-2 rounded-lg bg-[#091225] border border-slate-800 text-slate-300 hover:text-white"
        >
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Dataset Acquisition Card */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 grid grid-cols-1 md:grid-cols-5 gap-4 items-end">
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Dataset Source</label>
          <select
            value={datasetChoice}
            onChange={(e) => setDatasetChoice(e.target.value)}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          >
            <option value="demo">Demo Synthetic Subset</option>
            <option value="meva">MEVA (AWS S3 + Kitware)</option>
            <option value="virat">VIRAT Release 2.0 (Kitware)</option>
            <option value="all">All Available Sources</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Max Videos / Clips</label>
          <input
            type="number"
            min={1}
            max={50}
            value={maxVideos}
            onChange={(e) => setMaxVideos(e.target.value)}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Target Frames</label>
          <input
            type="number"
            min={100}
            max={30000}
            step={100}
            value={targetFrames}
            onChange={(e) => setTargetFrames(e.target.value)}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          />
        </div>
        <button
          type="button"
          disabled={dlState.running}
          onClick={handleDownload}
          className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition disabled:opacity-50"
        >
          {dlState.running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4" />}
          {dlState.running ? 'Downloading...' : 'Acquire & Prepare'}
        </button>
        <div className="text-xs text-slate-400">
          Status: <strong className="text-slate-200">{dlState.last_message || 'Idle'}</strong>
        </div>
      </div>

      {/* Split & Source Stats */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
          <p className="text-xs text-slate-400">Total Annotated Frames</p>
          <p className="text-2xl font-bold text-white mt-1">{summary?.total_processed_images ?? 0}</p>
          <p className="text-xs text-slate-500 mt-1">Labels: {summary?.total_processed_labels ?? 0}</p>
        </div>
        {['train', 'val', 'test'].map((sp) => (
          <div key={sp} className="rounded-xl border border-slate-800 bg-[#091225] p-4">
            <p className="text-xs uppercase text-slate-400">{sp} Split</p>
            <p className="text-2xl font-bold text-cyan-400 mt-1">{splits[sp]?.images ?? 0}</p>
            <p className="text-xs text-slate-500 mt-1">Label files: {splits[sp]?.labels ?? 0}</p>
          </div>
        ))}
      </div>

      {/* Provenance Summary */}
      {manifest?.sources && (
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 text-xs text-slate-300 flex flex-wrap gap-6">
          <div>
            <span className="text-slate-400">Sources: </span>
            <strong>{Object.keys(manifest.sources).join(', ')}</strong>
          </div>
          <div>
            <span className="text-slate-400">Review Approved: </span>
            <strong className="text-emerald-400">{summary?.review_stats?.approved ?? 0}</strong> /{' '}
            {summary?.review_stats?.total_indexed ?? 0}
          </div>
          {manifest.origin_counts && (
            <div>
              <span className="text-slate-400">Annotation Provenance: </span>
              {Object.entries(manifest.origin_counts).map(([k, v]) => (
                <span key={k} className="mr-3">
                  {k}: <strong className="text-cyan-300">{v}</strong>
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Annotation & Event Review Interface */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Database className="w-4 h-4 text-cyan-400" />
            Annotation &amp; Event Review Queue
          </h3>
          <div className="flex gap-2">
            <select
              value={originFilter}
              onChange={(e) => setOriginFilter(e.target.value)}
              className="rounded-lg bg-[#050a14] border border-slate-700 px-3 py-1.5 text-xs text-slate-100"
            >
              <option value="">All Origins</option>
              <option value="human_reviewed">Human Reviewed</option>
              <option value="dataset_original">Original Dataset Annotation</option>
              <option value="pseudo_label">Pseudo-Label</option>
              <option value="synthetic_demo">Synthetic Demo</option>
            </select>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded-lg bg-[#050a14] border border-slate-700 px-3 py-1.5 text-xs text-slate-100"
            >
              <option value="">All Review Statuses</option>
              <option value="PENDING">Pending Review</option>
              <option value="APPROVED">Approved</option>
              <option value="REJECTED">Rejected</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {annotations.length === 0 ? (
            <div className="col-span-full py-10 text-center text-xs text-slate-500">
              No dataset frames indexed yet. Run dataset acquisition/preparation first.
            </div>
          ) : (
            annotations.map((item) => (
              <div key={item.id} className="rounded-lg border border-slate-800 bg-[#060d1c] p-3 space-y-2.5">
                <div className="aspect-video bg-black rounded overflow-hidden border border-slate-800">
                  <img src={item.image_url} alt={item.sample_uid} className="w-full h-full object-cover" />
                </div>
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-mono text-slate-300 truncate">{item.sample_uid}</span>
                  <StatusBadge value={item.review_status} />
                </div>
                <div className="text-[11px] text-slate-400 flex justify-between">
                  <span>Source: <strong className="text-slate-200">{item.dataset_source}</strong></span>
                  <span>Origin: <strong className="text-cyan-300">{item.annotation_origin}</strong></span>
                  <span>Boxes: {item.object_count}</span>
                </div>
                <div className="flex items-center gap-2">
                  <select
                    value={item.event_label}
                    onChange={(e) => handleReviewItem(item.id, e.target.value, item.review_status)}
                    className="flex-1 rounded bg-[#050a14] border border-slate-700 px-2 py-1 text-xs text-slate-100"
                  >
                    {EVENT_LABELS.map((lbl) => (
                      <option key={lbl} value={lbl}>
                        {lbl}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() => handleReviewItem(item.id, item.event_label, 'APPROVED')}
                    className="p-1.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300 border border-emerald-500/40"
                    title="Approve label"
                  >
                    <Check className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleReviewItem(item.id, item.event_label, 'REJECTED')}
                    className="p-1.5 rounded bg-red-500/20 hover:bg-red-500/30 text-red-300 border border-red-500/40"
                    title="Reject label"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
