import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Download,
  Search,
  Volume2,
  VolumeX,
  XCircle,
} from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { api } from '../services/api';
import { useWebSocket } from '../hooks/useWebSocket';
import { playAlertChime } from '../utils/audioAlert';

const FEEDBACK_CATEGORIES = [
  { id: '', label: 'Reason (Optional)' },
  { id: 'FRIENDS_EXCHANGING', label: 'Friends Exchanging Vehicles' },
  { id: 'SHARED_FAMILY_VEHICLE', label: 'Shared Family Vehicle' },
  { id: 'MECHANIC_OR_ATTENDANT', label: 'Mechanic / Parking Attendant' },
  { id: 'WALKING_PAST', label: 'Person Walking Past' },
  { id: 'OCCLUSION_ID_SWAP', label: 'Occlusion / Tracker ID Swap' },
  { id: 'COLLECTING_BELONGINGS', label: 'Collecting Belongings' },
  { id: 'SUSPICIOUS_CONFIRMED', label: 'Confirmed Review-Worthy Interaction' },
];

export default function AlertHistoryPage() {
  const [alerts, setAlerts] = useState([]);
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [severityFilter, setSeverityFilter] = useState('');
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [selected, setSelected] = useState(null);
  const [feedbackCategory, setFeedbackCategory] = useState('');
  const [reviewNotes, setReviewNotes] = useState('');
  const [error, setError] = useState('');

  const loadAlerts = useCallback(async () => {
    try {
      const res = await api.getAlerts({
        search,
        review_status: statusFilter,
        severity: severityFilter,
      });
      setAlerts(res.alerts || []);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [search, statusFilter, severityFilter]);

  useEffect(() => {
    loadAlerts();
  }, [loadAlerts]);

  useWebSocket(
    '/ws/alerts',
    useCallback(
      (msg) => {
        if (msg.type === 'new_alert') {
          if (audioEnabled) {
            playAlertChime(msg.alert?.severity || 'MEDIUM');
          }
          loadAlerts();
        }
      },
      [audioEnabled, loadAlerts]
    ),
    true
  );

  const handleReview = async (id, reviewStatus, categoryOverride = null, notesOverride = null) => {
    try {
      const cat = categoryOverride !== null ? categoryOverride : feedbackCategory;
      const notes = notesOverride !== null ? notesOverride : reviewNotes;
      const updated = await api.reviewAlert(id, {
        review_status: reviewStatus,
        feedback_category: cat || null,
        reviewer_notes: notes || `Reviewed via Alert History UI (${reviewStatus})`,
      });
      setAlerts((prev) => prev.map((a) => (a.id === id ? updated : a)));
      if (selected?.id === id) setSelected(updated);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Alert History &amp; Human Review</h2>
          <p className="text-sm text-slate-400">
            Red alerts represent review-worthy behavioral proximity or loitering events, not proof of criminal activity.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => {
              const next = !audioEnabled;
              setAudioEnabled(next);
              if (next) playAlertChime('MEDIUM');
            }}
            className={`inline-flex items-center gap-2 px-3 py-2 rounded-lg text-xs font-medium border ${
              audioEnabled
                ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                : 'bg-[#091225] border-slate-700 text-slate-400'
            }`}
          >
            {audioEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
            Audio Alerts: {audioEnabled ? 'ON' : 'OFF'}
          </button>

          <a
            href={api.getAlertExportUrl({
              review_status: statusFilter,
              severity: severityFilter,
            })}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs transition"
          >
            <Download className="w-4 h-4" />
            Export CSV
          </a>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Search & Filters */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 grid grid-cols-1 md:grid-cols-3 gap-3">
        <div className="relative">
          <Search className="w-4 h-4 text-slate-500 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search camera, alert UID, activity..."
            className="w-full pl-9 pr-3 py-2 rounded-lg bg-[#050a14] border border-slate-700 text-sm text-slate-100"
          />
        </div>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
        >
          <option value="">All Review Statuses</option>
          <option value="PENDING_REVIEW">Pending Review</option>
          <option value="CONFIRMED_SUSPICIOUS">Confirmed Review-Worthy</option>
          <option value="DISMISSED_FALSE_ALARM">Dismissed False Alarm</option>
        </select>
        <select
          value={severityFilter}
          onChange={(e) => setSeverityFilter(e.target.value)}
          className="rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
        >
          <option value="">All Severities</option>
          <option value="GREEN">Green (Normal)</option>
          <option value="YELLOW">Yellow (Monitoring)</option>
          <option value="ORANGE">Orange (Suspicious)</option>
          <option value="RED">Red (High Priority)</option>
          <option value="LOW">Low</option>
          <option value="MEDIUM">Medium</option>
          <option value="HIGH">High</option>
        </select>
      </div>

      {/* Alerts Grid + Evidence Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 space-y-3">
          {alerts.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-[#091225] p-12 text-center text-sm text-slate-500">
              No matching alerts found in SQLite database.
            </div>
          ) : (
            alerts.map((a) => (
              <div
                key={a.id}
                onClick={() => setSelected(a)}
                className={`cursor-pointer rounded-xl border p-4 flex flex-col sm:flex-row gap-4 transition ${
                  selected?.id === a.id
                    ? 'border-cyan-500/60 bg-[#0d1933]'
                    : 'border-slate-800 bg-[#091225] hover:border-slate-700'
                }`}
              >
                <div className="w-full sm:w-40 h-24 rounded-lg bg-black border border-slate-800 overflow-hidden shrink-0 flex items-center justify-center">
                  {a.snapshot_url ? (
                    <img src={a.snapshot_url} alt={a.alert_uid} className="w-full h-full object-cover" />
                  ) : (
                    <span className="text-[11px] text-slate-600">No Snapshot</span>
                  )}
                </div>

                <div className="flex-1 min-w-0">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-sm font-semibold text-white truncate">{a.activity_type}</h4>
                    <div className="flex items-center gap-1.5">
                      <StatusBadge value={a.severity} />
                      <StatusBadge value={a.review_status} />
                    </div>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    Camera: <strong className="text-slate-200">{a.camera_id}</strong> &bull; Person P{String(a.person_track_id).padStart(3, '0')}
                    {a.previous_vehicle_id ? ` (Prev: V${String(a.previous_vehicle_id).padStart(3, '0')})` : ''}
                    {' -> '}Target: V{String(a.target_vehicle_id || a.vehicle_track_id).padStart(3, '0')} &bull; Duration: <strong>{a.duration_sec}s</strong>
                  </p>
                  <p className="text-[11px] text-slate-500 mt-1">
                    {a.created_at ? new Date(a.created_at).toLocaleString() : ''} &bull; Method: {a.spatial_method} &bull; Conf: {a.confidence}
                    {a.risk_score != null ? ` • Heuristic Risk: ${Number(a.risk_score).toFixed(0)}/100` : ''}
                  </p>

                  <div className="mt-3 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleReview(a.id, 'CONFIRMED_SUSPICIOUS');
                      }}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-red-500/15 hover:bg-red-500/25 border border-red-500/40 text-red-300 text-xs font-medium"
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Confirm Event
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleReview(a.id, 'DISMISSED_FALSE_ALARM');
                      }}
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-700/30 hover:bg-slate-700/50 border border-slate-600 text-slate-300 text-xs font-medium"
                    >
                      <XCircle className="w-3.5 h-3.5" />
                      Dismiss False Alarm
                    </button>
                  </div>
                </div>
              </div>
            ))
          )}
        </div>

        {/* Evidence Clip Player */}
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 h-fit">
          <h3 className="text-sm font-semibold text-white mb-3">Evidence Clip &amp; Details</h3>
          {selected ? (
            <div className="space-y-3">
              {selected.clip_url ? (
                <video src={selected.clip_url} controls className="w-full rounded-lg bg-black border border-slate-800 aspect-video" />
              ) : selected.snapshot_url ? (
                <img src={selected.snapshot_url} alt={selected.alert_uid} className="w-full rounded-lg border border-slate-800" />
              ) : null}

              <div className="rounded-lg bg-[#050a14] border border-slate-800 p-3 text-xs space-y-1.5">
                <p><span className="text-slate-400">Alert UID:</span> <span className="font-mono text-cyan-300">{selected.alert_uid}</span></p>
                <p><span className="text-slate-400">Activity:</span> {selected.activity_type}</p>
                <p>
                  <span className="text-slate-400">Person ID:</span>{' '}
                  <strong className="text-white">P{String(selected.person_track_id).padStart(3, '0')}</strong>
                </p>
                <p>
                  <span className="text-slate-400">Previous Vehicle:</span>{' '}
                  {selected.previous_vehicle_id
                    ? `V${String(selected.previous_vehicle_id).padStart(3, '0')} (${selected.previous_vehicle_class || 'vehicle'})`
                    : 'None (pedestrian entry)'}
                </p>
                <p>
                  <span className="text-slate-400">Target Vehicle:</span>{' '}
                  V{String(selected.target_vehicle_id || selected.vehicle_track_id).padStart(3, '0')} ({selected.target_vehicle_class || selected.vehicle_class || 'vehicle'})
                </p>
                <p><span className="text-slate-400">Spatial Method:</span> {selected.spatial_method}</p>
                <p><span className="text-slate-400">Duration:</span> {selected.duration_sec}s (Approaches: {selected.approach_count})</p>
                {selected.risk_score != null && (
                  <p>
                    <span className="text-slate-400">Heuristic Risk Score:</span>{' '}
                    <strong className="text-amber-300">{Number(selected.risk_score).toFixed(1)} / 100</strong>{' '}
                    <span className="text-slate-500">(rule heuristic, not theft probability)</span>
                  </p>
                )}
                {selected.evidence_reliability && (
                  <p><span className="text-slate-400">Evidence Reliability:</span> {selected.evidence_reliability}</p>
                )}
                {selected.risk_explanation && (
                  <p><span className="text-slate-400">Explanation:</span> {selected.risk_explanation}</p>
                )}
                {selected.feedback_category && (
                  <p><span className="text-slate-400">Feedback Tag:</span> {selected.feedback_category}</p>
                )}
                <p><span className="text-slate-400">Notes:</span> {selected.reviewer_notes || 'None'}</p>
              </div>

              {Array.isArray(selected.behavioral_sequence) && selected.behavioral_sequence.length > 0 && (
                <div className="rounded-lg bg-[#050a14] border border-slate-800 p-3 space-y-1.5">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
                    Observed Behavioral Timeline
                  </p>
                  <div className="space-y-1 max-h-40 overflow-y-auto pr-1">
                    {selected.behavioral_sequence.map((step, i) => {
                      const rawTs = step.step_time || step.time_iso;
                      const labelTs = rawTs
                        ? (rawTs.includes('T') ? new Date(rawTs).toLocaleTimeString() : rawTs)
                        : `${Number(step.video_timestamp_sec || 0).toFixed(1)}s`;
                      return (
                        <div key={i} className="text-[11px] text-slate-300 flex gap-2">
                          <span className="font-mono text-slate-500 shrink-0">{labelTs}</span>
                          <span>{step.description}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="rounded-lg bg-[#050a14] border border-slate-800 p-3 space-y-2">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                  Human Review &amp; False-Alarm Feedback
                </p>
                <select
                  value={feedbackCategory}
                  onChange={(e) => setFeedbackCategory(e.target.value)}
                  className="w-full rounded-md bg-[#091225] border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100"
                >
                  {FEEDBACK_CATEGORIES.map((c) => (
                    <option key={c.id} value={c.id}>{c.label}</option>
                  ))}
                </select>
                <input
                  type="text"
                  value={reviewNotes}
                  onChange={(e) => setReviewNotes(e.target.value)}
                  placeholder="Optional reviewer observation note..."
                  className="w-full rounded-md bg-[#091225] border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100"
                />
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => handleReview(selected.id, 'CONFIRMED_SUSPICIOUS')}
                    className="flex-1 px-2.5 py-1.5 rounded-md bg-red-500/20 hover:bg-red-500/30 border border-red-500/40 text-red-200 text-xs font-medium"
                  >
                    Save Confirm
                  </button>
                  <button
                    type="button"
                    onClick={() => handleReview(selected.id, 'DISMISSED_FALSE_ALARM')}
                    className="flex-1 px-2.5 py-1.5 rounded-md bg-slate-700/40 hover:bg-slate-700/60 border border-slate-600 text-slate-200 text-xs font-medium"
                  >
                    Save False Alarm
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500 py-8 text-center">Select an alert from the list to inspect its snapshot and evidence video clip.</p>
          )}
        </div>
      </div>
    </div>
  );
}
