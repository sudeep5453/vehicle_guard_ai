import React, { useEffect, useState } from 'react';
import { Check, Loader2, Save, Trash2, Zap } from 'lucide-react';
import { api } from '../services/api';

const PROFILES = [
  { id: 'low_end', label: 'Low End (CPU Fast)', desc: 'YOLO11n | 416px | Adaptive | Skip=2' },
  { id: 'balanced', label: 'Balanced (Recommended)', desc: 'YOLO11n | 640px | Adaptive | Skip=1' },
  { id: 'high_accuracy', label: 'High Accuracy', desc: 'YOLO11s/Custom | 640px | Depth Verif.' },
];

export default function SettingsPage() {
  const [settings, setSettings] = useState(null);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState(false);
  const [cleanupNotice, setCleanupNotice] = useState('');
  const [error, setError] = useState('');

  useEffect(() => {
    api.getSettings().then((res) => setSettings(res.settings)).catch((e) => setError(e.message));
  }, []);

  const updateField = (key, value) => {
    setSettings((prev) => ({ ...prev, [key]: value }));
    setSavedNotice(false);
  };

  const applyProfile = async (profileId) => {
    setSaving(true);
    setError('');
    try {
      const res = await api.updateSettings({ performance_profile: profileId });
      setSettings(res.settings);
      setSavedNotice(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  const handleSave = async (e) => {
    e.preventDefault();
    if (!settings) return;
    setSaving(true);
    setError('');
    try {
      const res = await api.updateSettings({
        device: settings.device,
        active_model: settings.active_model,
        use_custom_if_available: Boolean(settings.use_custom_if_available),
        confidence_threshold: Number(settings.confidence_threshold),
        iou_threshold: Number(settings.iou_threshold),
        imgsz: Number(settings.imgsz),
        tracking_enabled: Boolean(settings.tracking_enabled),
        performance_profile: settings.performance_profile,
        frame_skip: Number(settings.frame_skip),
        show_boxes: Boolean(settings.show_boxes),
        show_track_ids: Boolean(settings.show_track_ids),
        show_association_lines: Boolean(settings.show_association_lines ?? true),
        show_behavior_overlays: Boolean(settings.show_behavior_overlays ?? true),
        pose_enabled: Boolean(settings.pose_enabled ?? true),
        pose_min_confidence: Number(settings.pose_min_confidence ?? 0.35),
        parking_confirmation_sec: Number(settings.parking_confirmation_sec ?? 5.0),
        person_separation_sec: Number(settings.person_separation_sec ?? 2.0),
        other_vehicle_proximity_sec: Number(settings.other_vehicle_proximity_sec ?? 3.0),
        continuous_interaction_sec: Number(settings.continuous_interaction_sec ?? 5.0),
        repeated_interaction_window_sec: Number(settings.repeated_interaction_window_sec ?? 15.0),
        spatial_mode: settings.spatial_mode,
        fixed_distance_px: Number(settings.fixed_distance_px),
        adaptive_distance_ratio: Number(settings.adaptive_distance_ratio),
        depth_diff_threshold: Number(settings.depth_diff_threshold),
        depth_interval_frames: Number(settings.depth_interval_frames),
        proximity_warning_sec: Number(settings.proximity_warning_sec),
        loitering_warning_sec: Number(settings.loitering_warning_sec),
        extended_interaction_sec: Number(settings.extended_interaction_sec),
        alert_cooldown_sec: Number(settings.alert_cooldown_sec),
        parked_window_sec: Number(settings.parked_window_sec),
        pre_event_sec: Number(settings.pre_event_sec),
        post_event_sec: Number(settings.post_event_sec),
        reconnect_max_attempts: Number(settings.reconnect_max_attempts),
        reconnect_backoff_sec: Number(settings.reconnect_backoff_sec),
        audio_alerts_enabled: Boolean(settings.audio_alerts_enabled),
        save_snapshots: Boolean(settings.save_snapshots),
        save_clips: Boolean(settings.save_clips),
        evidence_retention_days: Number(settings.evidence_retention_days),
        camera_id: settings.camera_id,
        rtsp_url: settings.rtsp_url,
      });
      setSettings(res.settings);
      setSavedNotice(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  const handleCleanup = async () => {
    setCleanupNotice('');
    try {
      const res = await api.runRetentionCleanup();
      setCleanupNotice(
        `Cleaned ${res.removed_metrics || 0} expired metrics & ${res.removed_files || 0} old evidence files.`
      );
    } catch (err) {
      setError(err.message);
    }
  };

  if (!settings) {
    return <div className="text-sm text-slate-400">Loading settings...</div>;
  }

  return (
    <form onSubmit={handleSave} className="space-y-6 max-w-5xl">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">System Settings</h2>
          <p className="text-sm text-slate-400">
            Configure performance profiles, YOLO11 thresholds, spatial proximity strategies, activity timers, and retention policy.
          </p>
        </div>

        <button
          type="submit"
          disabled={saving}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition disabled:opacity-50"
        >
          {saving ? <Loader2 className="w-4 h-4 animate-spin" /> : savedNotice ? <Check className="w-4 h-4" /> : <Save className="w-4 h-4" />}
          {savedNotice ? 'Saved' : 'Save Configuration'}
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Performance Profiles Strip */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-3">
        <div className="flex items-center gap-2">
          <Zap className="w-4 h-4 text-cyan-400" />
          <h3 className="text-sm font-semibold text-cyan-300">Hardware Performance Profile</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {PROFILES.map((p) => {
            const active = settings.performance_profile === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => applyProfile(p.id)}
                className={`text-left rounded-lg border p-3 transition ${
                  active
                    ? 'border-cyan-400 bg-cyan-500/15'
                    : 'border-slate-700 bg-[#050a14] hover:border-slate-600'
                }`}
              >
                <p className="text-xs font-bold text-white">{p.label}</p>
                <p className="text-[11px] text-slate-400 mt-0.5">{p.desc}</p>
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Detection & Hardware */}
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-4">
          <h3 className="text-sm font-semibold text-cyan-300">Detection, Tracking &amp; Hardware</h3>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Compute Device</label>
              <select
                value={settings.device}
                onChange={(e) => updateField('device', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              >
                <option value="auto">Auto (CUDA if available)</option>
                <option value="cpu">CPU</option>
                <option value="cuda">NVIDIA CUDA GPU</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Active YOLO11 Model</label>
              <select
                value={settings.active_model}
                onChange={(e) => updateField('active_model', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              >
                <option value="models/yolo11n.pt">yolo11n.pt (Fast)</option>
                <option value="models/yolo11s.pt">yolo11s.pt (Accurate)</option>
                <option value="models/best.pt">best.pt (Custom 6-Class)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Inference Size (imgsz)</label>
              <select
                value={settings.imgsz ?? 640}
                onChange={(e) => updateField('imgsz', Number(e.target.value))}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              >
                <option value={416}>416 x 416 (Faster CPU)</option>
                <option value={640}>640 x 640 (Default)</option>
                <option value={800}>800 x 800 (Small Objects)</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Live Frame Skip</label>
              <input
                type="number"
                min={1}
                max={10}
                value={settings.frame_skip ?? 1}
                onChange={(e) => updateField('frame_skip', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">
              Confidence Threshold ({Number(settings.confidence_threshold).toFixed(2)})
            </label>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={settings.confidence_threshold}
              onChange={(e) => updateField('confidence_threshold', e.target.value)}
              className="w-full accent-cyan-400"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">
              NMS IoU Threshold ({Number(settings.iou_threshold).toFixed(2)})
            </label>
            <input
              type="range"
              min={0.2}
              max={0.85}
              step={0.05}
              value={settings.iou_threshold}
              onChange={(e) => updateField('iou_threshold', e.target.value)}
              className="w-full accent-cyan-400"
            />
          </div>

          <div className="flex flex-wrap gap-4 text-xs text-slate-300">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(settings.tracking_enabled ?? true)}
                onChange={(e) => updateField('tracking_enabled', e.target.checked)}
                className="accent-cyan-400"
              />
              ByteTrack Multi-Object Tracking
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(settings.show_boxes ?? true)}
                onChange={(e) => updateField('show_boxes', e.target.checked)}
                className="accent-cyan-400"
              />
              Draw Boxes
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(settings.show_track_ids ?? true)}
                onChange={(e) => updateField('show_track_ids', e.target.checked)}
                className="accent-cyan-400"
              />
              Draw Track IDs
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(settings.show_association_lines ?? true)}
                onChange={(e) => updateField('show_association_lines', e.target.checked)}
                className="accent-cyan-400"
              />
              Association Lines
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(settings.show_behavior_overlays ?? true)}
                onChange={(e) => updateField('show_behavior_overlays', e.target.checked)}
                className="accent-cyan-400"
              />
              Behavior Labels
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(settings.pose_enabled ?? true)}
                onChange={(e) => updateField('pose_enabled', e.target.checked)}
                className="accent-cyan-400"
              />
              Selective YOLO11-Pose
            </label>
          </div>
        </div>

        {/* Spatial Thresholds */}
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-4">
          <h3 className="text-sm font-semibold text-cyan-300">Spatial Proximity Parameters</h3>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Default Spatial Method</label>
            <select
              value={settings.spatial_mode}
              onChange={(e) => updateField('spatial_mode', e.target.value)}
              className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
            >
              <option value="fixed_2d">Fixed 2D Euclidean</option>
              <option value="adaptive_perspective">Adaptive Perspective</option>
              <option value="depth_verification">3D Depth Verification</option>
              <option value="comparison">Side-by-Side Comparison</option>
            </select>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Fixed Distance (px)</label>
              <input
                type="number"
                value={settings.fixed_distance_px}
                onChange={(e) => updateField('fixed_distance_px', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Adaptive Ratio</label>
              <input
                type="number"
                step={0.05}
                value={settings.adaptive_distance_ratio}
                onChange={(e) => updateField('adaptive_distance_ratio', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Rel. Depth Diff Threshold</label>
              <input
                type="number"
                step={0.02}
                value={settings.depth_diff_threshold}
                onChange={(e) => updateField('depth_diff_threshold', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Depth Interval (frames)</label>
              <input
                type="number"
                min={1}
                max={30}
                value={settings.depth_interval_frames}
                onChange={(e) => updateField('depth_interval_frames', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
          </div>
        </div>

        {/* Temporal Activity Timers */}
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-4">
          <h3 className="text-sm font-semibold text-cyan-300">Temporal Activity Timers (Seconds)</h3>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Proximity Warning (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.proximity_warning_sec}
                onChange={(e) => updateField('proximity_warning_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Loitering Warning (s)</label>
              <input
                type="number"
                step={1}
                value={settings.loitering_warning_sec}
                onChange={(e) => updateField('loitering_warning_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Extended Interaction (s)</label>
              <input
                type="number"
                step={1}
                value={settings.extended_interaction_sec}
                onChange={(e) => updateField('extended_interaction_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Alert Cooldown (s)</label>
              <input
                type="number"
                step={1}
                value={settings.alert_cooldown_sec}
                onChange={(e) => updateField('alert_cooldown_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
          </div>
          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Parked Window (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.parked_window_sec}
                onChange={(e) => updateField('parked_window_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Pre-Event Clip (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.pre_event_sec ?? 4.0}
                onChange={(e) => updateField('pre_event_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Post-Event Clip (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.post_event_sec ?? 10.0}
                onChange={(e) => updateField('post_event_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 pt-2 border-t border-slate-800/70">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Parking Confirm (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.parking_confirmation_sec ?? 5.0}
                onChange={(e) => updateField('parking_confirmation_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Separation Confirm (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.person_separation_sec ?? 2.0}
                onChange={(e) => updateField('person_separation_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Other Vehicle Prox (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.other_vehicle_proximity_sec ?? 3.0}
                onChange={(e) => updateField('other_vehicle_proximity_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Physical Interact (s)</label>
              <input
                type="number"
                step={0.5}
                value={settings.continuous_interaction_sec ?? 5.0}
                onChange={(e) => updateField('continuous_interaction_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Repeat Window (s)</label>
              <input
                type="number"
                step={1}
                value={settings.repeated_interaction_window_sec ?? 15.0}
                onChange={(e) => updateField('repeated_interaction_window_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Pose Min Conf</label>
              <input
                type="number"
                step={0.05}
                min={0.1}
                max={0.9}
                value={settings.pose_min_confidence ?? 0.35}
                onChange={(e) => updateField('pose_min_confidence', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
          </div>
        </div>

        {/* Camera & Evidence Retention */}
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-4">
          <h3 className="text-sm font-semibold text-cyan-300">Camera Reconnect, Alerts &amp; Retention</h3>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-400 mb-1">Default Camera ID</label>
              <input
                type="text"
                value={settings.camera_id}
                onChange={(e) => updateField('camera_id', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Retention (Days)</label>
              <input
                type="number"
                min={1}
                max={365}
                value={settings.evidence_retention_days}
                onChange={(e) => updateField('evidence_retention_days', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Max Reconnect Attempts</label>
              <input
                type="number"
                min={1}
                max={20}
                value={settings.reconnect_max_attempts ?? 5}
                onChange={(e) => updateField('reconnect_max_attempts', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
            <div>
              <label className="block text-xs text-slate-400 mb-1">Reconnect Base Backoff (s)</label>
              <input
                type="number"
                step={0.5}
                min={0.5}
                value={settings.reconnect_backoff_sec ?? 2.0}
                onChange={(e) => updateField('reconnect_backoff_sec', e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs text-slate-400 mb-1">Default Authorized RTSP URL (Masked on Load)</label>
            <input
              type="text"
              value={settings.rtsp_url || ''}
              onChange={(e) => updateField('rtsp_url', e.target.value)}
              placeholder="rtsp://..."
              className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-4 pt-1 text-xs text-slate-300">
            <div className="flex flex-wrap gap-4">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(settings.audio_alerts_enabled)}
                  onChange={(e) => updateField('audio_alerts_enabled', e.target.checked)}
                  className="accent-cyan-400"
                />
                Audio Alerts
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(settings.save_snapshots)}
                  onChange={(e) => updateField('save_snapshots', e.target.checked)}
                  className="accent-cyan-400"
                />
                Save Snapshots
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(settings.save_clips)}
                  onChange={(e) => updateField('save_clips', e.target.checked)}
                  className="accent-cyan-400"
                />
                Save Video Clips
              </label>
            </div>

            <button
              type="button"
              onClick={handleCleanup}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border border-slate-700 bg-[#050a14] text-slate-300 hover:text-white"
            >
              <Trash2 className="w-3.5 h-3.5 text-amber-400" />
              Prune Expired Evidence
            </button>
          </div>
          {cleanupNotice && <p className="text-[11px] text-emerald-400">{cleanupNotice}</p>}
          <p className="text-[11px] text-slate-500">
            SMTP Email Alerts: {settings.smtp_configured ? 'Enabled via environment variables' : 'Disabled (configure SMTP_* in .env)'}
          </p>
        </div>
      </div>
    </form>
  );
}
