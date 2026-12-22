import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Ban,
  Download,
  FileSpreadsheet,
  FileVideo,
  Loader2,
  UploadCloud,
} from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import StatusBadge from '../components/StatusBadge';
import { api } from '../services/api';

export default function VideoAnalysisPage() {
  const [spatialMode, setSpatialMode] = useState('adaptive_perspective');
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [jobs, setJobs] = useState([]);
  const [selectedJob, setSelectedJob] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState('');
  const fileInputRef = useRef(null);

  const loadJobs = useCallback(async () => {
    try {
      const res = await api.getVideos();
      const list = res.jobs || [];
      setJobs(list);
      setSelectedJob((prev) => {
        if (prev) {
          return list.find((j) => j.job_uid === prev.job_uid) || prev;
        }
        return list.length > 0 ? list[0] : null;
      });
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadJobs();
  }, [loadJobs]);

  // Poll only while any uploaded video job is actively QUEUED or PROCESSING
  const hasActiveJob = jobs.some((j) => j.status === 'QUEUED' || j.status === 'PROCESSING');
  useEffect(() => {
    if (!hasActiveJob) return undefined;
    const timer = setInterval(loadJobs, 2000);
    return () => clearInterval(timer);
  }, [hasActiveJob, loadJobs]);

  const handleFile = async (file) => {
    if (!file) return;
    setUploading(true);
    setUploadPct(0);
    setError('');
    try {
      const res = await api.uploadVideoWithProgress(file, spatialMode, true, (pct) => {
        setUploadPct(pct);
      });
      await loadJobs();
      if (res.job) {
        const detail = await api.getVideoJob(res.job.job_uid);
        setSelectedJob(detail);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleCancelJob = async (jobUid) => {
    try {
      await api.cancelVideoJob(jobUid);
      await loadJobs();
    } catch (err) {
      setError(err.message);
    }
  };

  const summary = selectedJob?.summary || {};
  const timeline = summary.timeline || [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">Offline Video Analysis</h2>
        <p className="text-sm text-slate-400">
          Upload MP4, AVI, MOV, or MKV surveillance recordings for YOLO11 tracking, timeline analysis, CSV export, and browser-ready annotated MP4 download.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Upload Box */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <label className="text-xs font-medium text-slate-400">Spatial Analysis Method:</label>
            <select
              value={spatialMode}
              onChange={(e) => setSpatialMode(e.target.value)}
              className="rounded-lg bg-[#050a14] border border-slate-700 px-3 py-1.5 text-sm text-slate-100"
            >
              <option value="fixed_2d">Method A: Fixed 2D Euclidean</option>
              <option value="adaptive_perspective">Method B: Adaptive Perspective</option>
              <option value="depth_verification">Method C: 3D Depth Verification</option>
              <option value="comparison">Side-by-Side Comparison Grid</option>
            </select>
          </div>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const f = e.dataTransfer.files?.[0];
            if (f) handleFile(f);
          }}
          onClick={() => !uploading && fileInputRef.current?.click()}
          className={`cursor-pointer rounded-xl border-2 border-dashed p-10 text-center transition ${
            dragOver
              ? 'border-cyan-400 bg-cyan-500/10'
              : 'border-slate-700 hover:border-cyan-500/60 bg-[#060d1c]'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp4,.avi,.mov,.mkv"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
          {uploading ? (
            <Loader2 className="w-10 h-10 text-cyan-400 mx-auto mb-3 animate-spin" />
          ) : (
            <UploadCloud className="w-10 h-10 text-cyan-400 mx-auto mb-3" />
          )}
          <p className="text-sm font-semibold text-white">
            {uploading
              ? `Uploading video... ${uploadPct}%`
              : 'Drag and drop surveillance video here, or click to browse'}
          </p>
          <p className="text-xs text-slate-500 mt-1">Supports .mp4, .avi, .mov, .mkv up to 500 MB</p>
          {uploading && (
            <div className="max-w-sm mx-auto mt-3 h-1.5 rounded-full bg-slate-800 overflow-hidden">
              <div className="h-full bg-cyan-400 transition-all" style={{ width: `${uploadPct}%` }} />
            </div>
          )}
        </div>
      </div>

      {/* Selected Job Viewer */}
      {selectedJob && (
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-white flex items-center gap-2">
                <FileVideo className="w-4 h-4 text-cyan-400" />
                {selectedJob.filename}
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Job ID: {selectedJob.job_uid} &bull; Mode: {selectedJob.spatial_mode} &bull; Avg FPS:{' '}
                {selectedJob.avg_fps} &bull; Alerts: {selectedJob.alerts_count}
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <StatusBadge value={selectedJob.status} />
              {(selectedJob.status === 'QUEUED' || selectedJob.status === 'PROCESSING') && (
                <button
                  type="button"
                  onClick={() => handleCancelJob(selectedJob.job_uid)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-500/20 hover:bg-red-500/30 border border-red-500/40 text-red-300 text-xs font-semibold"
                >
                  <Ban className="w-3.5 h-3.5" />
                  Cancel
                </button>
              )}
              {selectedJob.status === 'COMPLETED' && (
                <>
                  <a
                    href={api.getVideoDownloadUrl(selectedJob.job_uid, 'mp4')}
                    download={`${selectedJob.job_uid}_processed.mp4`}
                    className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download MP4
                  </a>
                  <a
                    href={api.getVideoDownloadUrl(selectedJob.job_uid, 'csv')}
                    download={`${selectedJob.job_uid}_results.csv`}
                    className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#050a14] hover:bg-slate-800 border border-slate-700 text-slate-200 font-semibold text-xs transition"
                  >
                    <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" />
                    Export CSV
                  </a>
                </>
              )}
            </div>
          </div>

          {/* Progress Bar */}
          <div>
            <div className="flex justify-between text-xs text-slate-400 mb-1">
              <span>
                Frames: {selectedJob.processed_frames} / {selectedJob.total_frames || '?'}
              </span>
              <span>{selectedJob.progress_pct}%</span>
            </div>
            <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-cyan-500 transition-all duration-300"
                style={{ width: `${selectedJob.progress_pct || 0}%` }}
              />
            </div>
          </div>

          {/* Vehicle & Alert Summary Strip */}
          {selectedJob.status === 'COMPLETED' && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="rounded-lg border border-slate-800 bg-[#060d1c] p-3">
                <p className="text-slate-400">Unique Vehicles Tracked</p>
                <p className="text-lg font-bold text-cyan-300">{summary.unique_vehicles ?? '-'}</p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#060d1c] p-3">
                <p className="text-slate-400">Unique Persons Tracked</p>
                <p className="text-lg font-bold text-emerald-300">{summary.unique_persons ?? '-'}</p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#060d1c] p-3">
                <p className="text-slate-400">Alerts Triggered</p>
                <p className="text-lg font-bold text-red-400">{selectedJob.alerts_count}</p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#060d1c] p-3">
                <p className="text-slate-400">False Alarms Rejected</p>
                <p className="text-lg font-bold text-white">{summary.rejected_false_alarms ?? 0}</p>
              </div>
            </div>
          )}

          {/* Side-by-Side Players */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="rounded-lg border border-slate-800 bg-black p-2">
              <p className="text-xs font-medium text-slate-400 mb-2 px-1">Original Uploaded Video</p>
              {selectedJob.source_url ? (
                <video src={selectedJob.source_url} controls className="w-full rounded aspect-video bg-black" />
              ) : (
                <div className="aspect-video flex items-center justify-center text-xs text-slate-500">Unavailable</div>
              )}
            </div>

            <div className="rounded-lg border border-slate-800 bg-black p-2">
              <p className="text-xs font-medium text-cyan-400 mb-2 px-1">Processed Annotated Output</p>
              {selectedJob.processed_url && selectedJob.status === 'COMPLETED' ? (
                <video src={selectedJob.processed_url} controls className="w-full rounded aspect-video bg-black" />
              ) : (
                <div className="aspect-video flex items-center justify-center text-xs text-slate-500 p-4 text-center">
                  {selectedJob.status === 'FAILED' || selectedJob.status === 'CANCELLED'
                    ? selectedJob.error_message || `Job ${selectedJob.status}`
                    : 'Processing frames... Video will appear upon completion.'}
                </div>
              )}
            </div>
          </div>

          {/* Detection Timeline Chart */}
          {timeline.length > 0 && (
            <div className="rounded-lg border border-slate-800 bg-[#060d1c] p-4">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">
                Detection Timeline Over Video Duration (s)
              </h4>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={timeline}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="timestamp_sec" tick={{ fill: '#94a3b8', fontSize: 10 }} unit="s" />
                  <YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="vehicles" name="Vehicles" stroke="#22d3ee" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="parked_vehicles" name="Parked" stroke="#22c55e" dot={false} strokeWidth={1.5} />
                  <Line type="monotone" dataKey="persons" name="Persons" stroke="#f59e0b" dot={false} strokeWidth={1.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      )}

      {/* Job History Table */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5">
        <h3 className="text-sm font-semibold text-white mb-3">Processed Video Jobs</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">File</th>
                <th className="py-2 pr-4">Method</th>
                <th className="py-2 pr-4">Progress</th>
                <th className="py-2 pr-4">Avg FPS</th>
                <th className="py-2 pr-4">Alerts</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {jobs.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    No uploaded video jobs yet.
                  </td>
                </tr>
              ) : (
                jobs.map((j) => (
                  <tr key={j.job_uid} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-4 font-medium text-slate-200">{j.filename}</td>
                    <td className="py-2.5 pr-4 text-slate-400">{j.spatial_mode}</td>
                    <td className="py-2.5 pr-4 text-slate-300">{j.progress_pct}%</td>
                    <td className="py-2.5 pr-4 text-cyan-400">{j.avg_fps}</td>
                    <td className="py-2.5 pr-4 text-slate-200">{j.alerts_count}</td>
                    <td className="py-2.5 pr-4"><StatusBadge value={j.status} /></td>
                    <td className="py-2.5">
                      <button
                        type="button"
                        onClick={() => setSelectedJob(j)}
                        className="text-cyan-400 hover:text-cyan-300 font-medium"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
