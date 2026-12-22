import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  Car,
  Clock,
  Cpu,
  Gauge,
  Layers,
  Navigation,
  ParkingSquare,
  Play,
  RefreshCw,
  ShieldAlert,
  Square,
  Timer,
  Users,
  VideoOff,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import StatCard from '../components/StatCard';
import StatusBadge from '../components/StatusBadge';
import { api } from '../services/api';
import { useWebSocket } from '../hooks/useWebSocket';

const TIME_RANGES = [
  { id: '5m', label: 'Last 5 min' },
  { id: '15m', label: 'Last 15 min' },
  { id: '1h', label: 'Last 1 hour' },
  { id: 'today', label: 'Today' },
  { id: '7d', label: 'Last 7 days' },
];

const MAX_LIVE_POINTS = 60;

function formatDuration(sec) {
  const s = Math.max(0, Math.floor(Number(sec || 0)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m ${String(rem).padStart(2, '0')}s`;
  return `${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

export default function DashboardPage({ onNavigate }) {
  const [data, setData] = useState(null);
  const [health, setHealth] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [behaviorData, setBehaviorData] = useState(null);
  const [behaviorEventsRes, setBehaviorEventsRes] = useState(null);
  const [selectedEventUid, setSelectedEventUid] = useState(null);
  const [timeRange, setTimeRange] = useState('15m');
  const [liveDetections, setLiveDetections] = useState(null);
  const [liveStats, setLiveStats] = useState(null);
  const [frameUrl, setFrameUrl] = useState(null);
  const [liveSeries, setLiveSeries] = useState([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);

  const prevBlobUrlRef = useRef(null);
  const lastPointTsRef = useRef(0);

  const loadDashboard = useCallback(async () => {
    try {
      const [dash, h, an, behSum, behEv] = await Promise.all([
        api.getDashboard(),
        api.getHealth(),
        api.getAnalytics(timeRange),
        api.getBehaviorSummary().catch(() => null),
        api.getBehaviorEvents({ limit: 12 }).catch(() => null),
      ]);
      setData(dash);
      setHealth(h);
      setAnalytics(an);
      if (behSum) setBehaviorData(behSum);
      if (behEv) setBehaviorEventsRes(behEv);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, [timeRange]);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  // Revoke object URL on unmount
  useEffect(() => {
    return () => {
      if (prevBlobUrlRef.current) {
        URL.revokeObjectURL(prevBlobUrlRef.current);
        prevBlobUrlRef.current = null;
      }
    };
  }, []);

  useWebSocket(
    '/ws/video?encoding=binary',
    useCallback((msg) => {
      if (msg.type === 'binary_frame' && msg.objectUrl) {
        if (prevBlobUrlRef.current) {
          URL.revokeObjectURL(prevBlobUrlRef.current);
        }
        prevBlobUrlRef.current = msg.objectUrl;
        setFrameUrl(msg.objectUrl);
      }
    }, []),
    true,
    { binary: true }
  );

  useWebSocket(
    '/ws/detections',
    useCallback((msg) => {
      if (msg.type === 'detection_update') {
        setLiveDetections(msg);
        const now = Date.now();
        if (now - lastPointTsRef.current >= 950) {
          lastPointTsRef.current = now;
          const label = new Date(msg.timestamp || now).toLocaleTimeString();
          setLiveSeries((prev) => {
            const next = [
              ...prev,
              {
                label,
                vehicles: msg.vehicle_count ?? 0,
                pedestrians: msg.person_count ?? 0,
                parked: msg.parked_vehicle_count ?? 0,
                moving: msg.moving_vehicle_count ?? 0,
                fps: msg.fps ?? 0,
                capture_fps: msg.capture_fps ?? 0,
                inference_ms: msg.inference_ms ?? 0,
                end_to_end_ms: msg.end_to_end_ms ?? 0,
              },
            ];
            return next.length > MAX_LIVE_POINTS ? next.slice(-MAX_LIVE_POINTS) : next;
          });
        }
      }
    }, []),
    true
  );

  useWebSocket(
    '/ws/stats',
    useCallback((msg) => {
      if (msg.type === 'stats_update') {
        setLiveStats(msg);
        if (!msg.running || !msg.is_live_data) {
          setLiveDetections(null);
          if (msg.status === 'OFFLINE' || msg.status === 'STOPPED' || msg.status === 'COMPLETED') {
            if (prevBlobUrlRef.current) {
              URL.revokeObjectURL(prevBlobUrlRef.current);
              prevBlobUrlRef.current = null;
            }
            setFrameUrl(null);
          }
        }
      }
    }, []),
    true
  );

  useWebSocket(
    '/ws/alerts',
    useCallback(
      (msg) => {
        if (msg.type === 'new_alert') {
          loadDashboard();
        }
      },
      [loadDashboard]
    ),
    true
  );

  const handleStartWebcam = async () => {
    setBusy(true);
    setError('');
    try {
      await api.startDetection({
        source_type: 'webcam',
        source_path: '0',
        camera_id: 'cam-01',
        spatial_mode: 'adaptive_perspective',
      });
      await loadDashboard();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setError('');
    try {
      await api.stopDetection();
      setLiveDetections(null);
      await loadDashboard();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const live = liveStats || data?.live || {};
  const summary = data?.summary || {};
  const recent = data?.recent_events || [];

  const isRunning = Boolean(live.running);
  const isLiveData = Boolean(liveDetections?.is_live_data ?? live.is_live_data);
  const connStatus = live.status || summary.status || 'OFFLINE';

  // Strict real values vs explicit unavailability when offline
  const vehicleCount = isLiveData
    ? (liveDetections?.vehicle_count ?? live.vehicle_count ?? 0)
    : null;
  const personCount = isLiveData
    ? (liveDetections?.person_count ?? live.person_count ?? 0)
    : null;
  const parkedCount = isLiveData
    ? (liveDetections?.parked_vehicle_count ?? live.parked_vehicle_count ?? 0)
    : null;
  const movingCount = isLiveData
    ? (liveDetections?.moving_vehicle_count ?? live.moving_vehicle_count ?? 0)
    : null;
  const fpsValue = isLiveData
    ? (liveDetections?.fps ?? live.fps ?? 0)
    : null;
  const inferMsValue = isLiveData
    ? (liveDetections?.inference_ms ?? live.inference_ms ?? 0)
    : null;
  const uniqueVehicles = liveDetections?.unique_vehicle_count ?? live.unique_vehicle_count ?? 0;
  const activeEventsCount = isLiveData
    ? (liveDetections?.active_proximity_count ?? live.active_proximity_count ?? 0)
    : 0;
  const activeMethod = liveDetections?.spatial_mode || live.spatial_mode || 'adaptive_perspective';
  const activeModel = liveDetections?.active_model || live.active_model || health?.models?.active_model || 'yolo11n.pt';
  const computeDev = liveDetections?.device || live.device || (health?.hardware?.cuda_available ? health.hardware.device_name : 'CPU');
  const sessionDuration = liveDetections?.session_duration_sec ?? live.session_duration_sec ?? 0;

  // Merge DB-backed analytics timeline with rolling real-time points
  const chartTimeline = useMemo(() => {
    const dbPts = analytics?.timeline || [];
    if (timeRange === '5m' && liveSeries.length > 0) {
      return [...dbPts.slice(-30), ...liveSeries].slice(-MAX_LIVE_POINTS);
    }
    return dbPts.length > 0 ? dbPts : liveSeries;
  }, [analytics, liveSeries, timeRange]);

  const classDistribution = useMemo(() => {
    if (isLiveData && liveDetections?.class_counts) {
      return Object.entries(liveDetections.class_counts).map(([class_name, count]) => ({
        class_name,
        count,
      }));
    }
    return analytics?.class_distribution || [
      { class_name: 'car', count: 0 },
      { class_name: 'motorcycle', count: 0 },
      { class_name: 'truck', count: 0 },
      { class_name: 'bus', count: 0 },
      { class_name: 'bicycle', count: 0 },
    ];
  }, [isLiveData, liveDetections, analytics]);

  const alertFrequency = analytics?.alert_frequency || [];
  const hourlyActivity = analytics?.hourly_activity || [];

  // Intelligent Vehicle Security Monitoring real data merge
  const dashBeh = data?.behavioral || {};
  const liveBeh = liveDetections?.behavioral_summary || live.behavioral_summary || behaviorData?.live || {};
  const actionClassifierStatus =
    liveDetections?.action_classifier_status ||
    dashBeh.action_classifier_status ||
    behaviorData?.action_classifier_status || { status: 'UNAVAILABLE', mode: 'observable_behavior_rules' };
  const poseStatus = liveDetections?.pose_status || dashBeh.pose_status || behaviorData?.pose_status || {};

  const activeAssociations = isLiveData
    ? (liveDetections?.associations || behaviorData?.associations || [])
    : (behaviorData?.associations || []);

  const observedBehaviorEvents = useMemo(() => {
    const liveEvs = isLiveData ? (liveDetections?.behavioral_events || []) : [];
    if (liveEvs.length > 0) return liveEvs;
    const persEvs = behaviorEventsRes?.events || [];
    if (persEvs.length > 0) return persEvs;
    return behaviorEventsRes?.live_events || [];
  }, [isLiveData, liveDetections, behaviorEventsRes]);

  const associationRows = useMemo(() => {
    const evByPerson = new Map();
    observedBehaviorEvents.forEach((ev) => {
      if (!evByPerson.has(ev.person_id)) evByPerson.set(ev.person_id, ev);
    });
    const rows = [];
    const seenPeople = new Set();
    activeAssociations.forEach((a) => {
      seenPeople.add(a.person_id);
      const ev = evByPerson.get(a.person_id);
      const vehId = a.associated_vehicle_id ?? a.vehicle_id;
      rows.push({
        key: `${a.person_id}-${vehId ?? 'none'}`,
        eventUid: ev?.event_uid || null,
        personLabel: `P${String(a.person_id).padStart(3, '0')}`,
        associatedVehicle: vehId
          ? `V${String(vehId).padStart(3, '0')} (${a.vehicle_class || 'vehicle'})`
          : a.association_status === 'PEDESTRIAN_NO_VEHICLE'
            ? 'None (On Foot)'
            : String(a.association_status || 'Uncertain'),
        targetVehicle: ev?.target_vehicle_id
          ? `V${String(ev.target_vehicle_id).padStart(3, '0')} (${ev.target_vehicle_class || 'vehicle'})`
          : vehId
            ? `V${String(vehId).padStart(3, '0')} (Origin)`
            : '-',
        activity: ev?.start_attempt_label || ev?.state || a.association_status || 'Observing',
        durationSec: ev?.interaction_duration_sec ?? 0,
        severity: ev?.severity || 'GREEN',
        reviewStatus: ev?.severity === 'RED' || ev?.severity === 'ORANGE' ? 'PENDING_REVIEW' : 'MONITORING',
      });
    });
    observedBehaviorEvents.forEach((ev) => {
      if (!seenPeople.has(ev.person_id)) {
        seenPeople.add(ev.person_id);
        rows.push({
          key: ev.event_uid || `${ev.person_id}-${ev.target_vehicle_id}`,
          eventUid: ev.event_uid || null,
          personLabel: `P${String(ev.person_id).padStart(3, '0')}`,
          associatedVehicle: ev.previous_vehicle_id
            ? `V${String(ev.previous_vehicle_id).padStart(3, '0')}`
            : 'None (On Foot)',
          targetVehicle: `V${String(ev.target_vehicle_id).padStart(3, '0')} (${ev.target_vehicle_class || 'vehicle'})`,
          activity: ev.start_attempt_label || ev.state || 'Observed Interaction',
          durationSec: ev.interaction_duration_sec ?? 0,
          severity: ev.severity || 'YELLOW',
          reviewStatus: ev.severity === 'RED' ? 'PENDING_REVIEW' : 'MONITORING',
        });
      }
    });
    return rows;
  }, [activeAssociations, observedBehaviorEvents]);

  const selectedBehaviorEvent = useMemo(() => {
    if (observedBehaviorEvents.length === 0) return null;
    if (selectedEventUid) {
      const match = observedBehaviorEvents.find((e) => e.event_uid === selectedEventUid);
      if (match) return match;
    }
    return observedBehaviorEvents[0];
  }, [observedBehaviorEvents, selectedEventUid]);

  return (
    <div className="space-y-6">
      {/* Top Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Security Operations Dashboard</h2>
          <p className="text-sm text-slate-400">
            Live multi-object surveillance telemetry backed strictly by active YOLO11 + ByteTrack inference and SQLite records.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="px-3 py-1.5 rounded-lg bg-[#091225] border border-slate-800 text-xs text-slate-300 flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <span>{health?.hardware?.cuda_available ? `GPU: ${health.hardware.device_name}` : 'Compute: CPU Mode'}</span>
          </div>

          <StatusBadge value={connStatus} />

          {!isRunning ? (
            <>
              <button
                type="button"
                disabled={busy}
                onClick={handleStartWebcam}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition disabled:opacity-50"
              >
                <Camera className="w-4 h-4" />
                Start Webcam
              </button>
              <button
                type="button"
                onClick={() => onNavigate('live')}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#091225] hover:bg-slate-800 border border-slate-700 text-slate-200 font-medium text-sm transition"
              >
                <Play className="w-4 h-4 text-cyan-400" />
                Configure Sources
              </button>
            </>
          ) : (
            <button
              type="button"
              disabled={busy}
              onClick={handleStop}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-red-500/20 hover:bg-red-500/30 border border-red-500/40 text-red-300 font-semibold text-sm transition"
            >
              <Square className="w-4 h-4" />
              Stop Monitoring
            </button>
          )}

          <button
            type="button"
            onClick={loadDashboard}
            className="p-2 rounded-lg bg-[#091225] border border-slate-800 text-slate-300 hover:text-white hover:border-slate-700"
            title="Refresh Database & Analytics"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {!isLiveData && (
        <div className="rounded-xl border border-slate-800 bg-[#091225]/90 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <VideoOff className="w-5 h-5 text-slate-400 shrink-0" />
            <div>
              <p className="text-sm font-semibold text-slate-200">
                Camera Offline &mdash; No Active Stream
              </p>
              <p className="text-xs text-slate-400">
                No Live Data. Current vehicle count unavailable, current pedestrian count unavailable, and FPS unavailable until a camera or video stream is started.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('live')}
            className="text-xs font-semibold text-cyan-400 hover:text-cyan-300"
          >
            Go to Live Detection &rarr;
          </button>
        </div>
      )}

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Real-Time Cards Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7 gap-3.5">
        <StatCard
          title="Live Vehicles"
          value={vehicleCount !== null ? vehicleCount : 'Unavailable'}
          subtitle={vehicleCount !== null ? `Unique session: ${uniqueVehicles}` : 'No Active Stream'}
          icon={Car}
          accent={vehicleCount !== null ? 'cyan' : 'slate'}
        />
        <StatCard
          title="Live Pedestrians"
          value={personCount !== null ? personCount : 'Unavailable'}
          subtitle={personCount !== null ? 'Visible tracked persons' : 'No Live Data'}
          icon={Users}
          accent={personCount !== null ? 'emerald' : 'slate'}
        />
        <StatCard
          title="Parked Vehicles"
          value={parkedCount !== null ? parkedCount : 'Unavailable'}
          subtitle={movingCount !== null ? `Moving: ${movingCount}` : 'Stationary state idle'}
          icon={ParkingSquare}
          accent={parkedCount !== null ? 'emerald' : 'slate'}
        />
        <StatCard
          title="Active Events"
          value={isLiveData ? activeEventsCount : 0}
          subtitle={`Today's alerts: ${summary.todays_alerts ?? 0} (Pending: ${summary.pending_review_alerts ?? 0})`}
          icon={AlertTriangle}
          accent={activeEventsCount > 0 ? 'red' : 'amber'}
        />
        <StatCard
          title="Processing FPS"
          value={fpsValue !== null ? fpsValue.toFixed(1) : 'Unavailable'}
          subtitle={inferMsValue !== null ? `Latency: ${inferMsValue.toFixed(1)} ms` : 'Camera Offline'}
          icon={Gauge}
          accent={fpsValue !== null ? 'cyan' : 'slate'}
        />
        <StatCard
          title="Model & Device"
          value={String(activeModel).split('/').pop()}
          subtitle={`${String(computeDev).toUpperCase()} | ${activeMethod}`}
          icon={Layers}
          accent="cyan"
        />
        <StatCard
          title="Session Status"
          value={connStatus}
          subtitle={isRunning ? `Duration: ${formatDuration(sessionDuration)}` : 'Stream Stopped'}
          icon={Timer}
          accent={connStatus === 'LIVE' ? 'emerald' : 'slate'}
        />
      </div>

      {/* Live Preview + Recent Event History */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 rounded-xl border border-slate-800 bg-[#091225] p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <span className={`h-2.5 w-2.5 rounded-full ${connStatus === 'LIVE' ? 'bg-emerald-400 animate-pulse' : 'bg-slate-600'}`} />
              <h3 className="text-sm font-semibold text-white">Live Surveillance Preview</h3>
              {isLiveData && (
                <span className="text-[11px] text-slate-400">
                  | Moving: {movingCount} | Parked: {parkedCount}
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={() => onNavigate('live')}
              className="text-xs font-medium text-cyan-400 hover:text-cyan-300"
            >
              Open Live Controls &rarr;
            </button>
          </div>

          <div className="relative rounded-lg overflow-hidden bg-black border border-slate-800/80 aspect-video flex items-center justify-center">
            {frameUrl ? (
              <img
                src={frameUrl}
                alt="Live detection feed"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="text-center px-6 py-12">
                <ShieldAlert className="w-10 h-10 text-slate-600 mx-auto mb-3" />
                <p className="text-sm font-medium text-slate-300">
                  {isRunning ? live.status_message || 'Connecting camera stream...' : 'Camera Offline — No Active Stream'}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  Start your local webcam, connect browser camera / RTSP CCTV stream, or analyze uploaded surveillance footage.
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-white">Recent Event History</h3>
            <button
              type="button"
              onClick={() => onNavigate('alerts')}
              className="text-xs font-medium text-cyan-400 hover:text-cyan-300"
            >
              View All ({summary.total_alerts ?? 0}) &rarr;
            </button>
          </div>

          <div className="space-y-2.5 overflow-y-auto max-h-[420px] pr-1">
            {recent.length === 0 ? (
              <div className="text-center py-12 text-xs text-slate-500">
                No review-worthy events recorded in SQLite yet.
              </div>
            ) : (
              recent.map((evt) => (
                <div
                  key={evt.id}
                  className="rounded-lg border border-slate-800 bg-[#060d1c] p-3 flex items-start justify-between gap-3"
                >
                  <div className="min-w-0">
                    <p className="text-xs font-semibold text-slate-200 truncate">{evt.activity_type}</p>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      {evt.camera_id} &bull; P{evt.person_track_id} &harr; V{evt.vehicle_track_id} &bull; {evt.duration_sec}s
                    </p>
                    <p className="text-[10px] text-slate-500 mt-0.5">
                      {evt.created_at ? new Date(evt.created_at).toLocaleString() : ''}
                    </p>
                  </div>
                  <div className="flex flex-col items-end gap-1 shrink-0">
                    <StatusBadge value={evt.severity} />
                    <StatusBadge value={evt.review_status} />
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Intelligent Vehicle Security Monitoring Section */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-white flex items-center gap-2">
              <ShieldAlert className="w-5 h-5 text-cyan-400" />
              Intelligent Vehicle Security Monitoring
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Cross-vehicle association tracking, parking lifecycle, selective YOLO11-Pose cues &amp; dynamic behavioral timelines.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="px-2.5 py-1 rounded-md border border-slate-700 bg-[#050a14] text-slate-300">
              Pose: <strong className={poseStatus.available ? 'text-emerald-400' : 'text-amber-300'}>
                {poseStatus.enabled === false ? 'DISABLED' : poseStatus.available ? 'YOLO11n-Pose Ready' : 'Not Loaded Yet'}
              </strong>
            </span>
            <span className="px-2.5 py-1 rounded-md border border-slate-700 bg-[#050a14] text-slate-300">
              Action Classifier:{' '}
              <strong className={actionClassifierStatus.model_available ? 'text-emerald-400' : 'text-amber-300'}>
                {actionClassifierStatus.status || 'UNAVAILABLE'} (Rule Engine Active)
              </strong>
            </span>
          </div>
        </div>

        {/* 8 Behavioral Monitoring Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <StatCard
            title="Parked Vehicles"
            value={isLiveData ? (liveBeh.total_parked_vehicles ?? parkedCount ?? 0) : (dashBeh.historical_parking_sessions ?? 0)}
            subtitle={isLiveData ? 'Live parked' : 'Hist. sessions'}
            icon={ParkingSquare}
            accent="emerald"
          />
          <StatCard
            title="Visible Persons"
            value={isLiveData ? (liveBeh.visible_persons ?? personCount ?? 0) : 'Unavailable'}
            subtitle={isLiveData ? 'Live active' : 'No camera'}
            icon={Users}
            accent={isLiveData ? 'cyan' : 'slate'}
          />
          <StatCard
            title="Associations"
            value={isLiveData ? (liveBeh.observed_associations ?? activeAssociations.length) : (dashBeh.historical_associations ?? 0)}
            subtitle={isLiveData ? 'Person-vehicle' : 'Hist. stored'}
            icon={Navigation}
            accent="cyan"
          />
          <StatCard
            title="Cross-Vehicle"
            value={isLiveData ? (liveBeh.active_cross_vehicle_interactions ?? 0) : (dashBeh.historical_interaction_events ?? 0)}
            subtitle="Target switches"
            icon={Activity}
            accent="orange"
          />
          <StatCard
            title="Start Attempts"
            value={isLiveData ? (liveBeh.possible_start_attempts ?? 0) : 0}
            subtitle="Visual evidence"
            icon={Car}
            accent="amber"
          />
          <StatCard
            title="Suspicious Int."
            value={isLiveData ? (liveBeh.suspicious_interactions ?? 0) : (dashBeh.historical_interaction_events ?? 0)}
            subtitle="Orange/Red"
            icon={AlertTriangle}
            accent="orange"
          />
          <StatCard
            title="High-Priority"
            value={isLiveData ? (liveBeh.high_priority_alerts ?? dashBeh.high_priority_alerts ?? 0) : (dashBeh.high_priority_alerts ?? 0)}
            subtitle="Requires review"
            icon={ShieldAlert}
            accent="red"
          />
          <StatCard
            title="Pending Review"
            value={dashBeh.events_pending_review ?? summary.pending_review_alerts ?? 0}
            subtitle={`${dashBeh.human_reviews ?? 0} reviewed`}
            icon={Clock}
            accent="amber"
          />
        </div>

        {/* Live Association Table + Dynamic Behavioral Timeline */}
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
          <div className="xl:col-span-2 rounded-lg border border-slate-800 bg-[#050a14] p-4">
            <div className="flex items-center justify-between mb-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Person-Vehicle Associations &amp; Cross-Vehicle Activity
              </h4>
              <span className="text-[11px] text-slate-500">
                {associationRows.length} tracked {isLiveData ? '(live)' : '(recent DB history)'}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2 pr-3">Person ID</th>
                    <th className="py-2 pr-3">Associated Vehicle</th>
                    <th className="py-2 pr-3">Current Target Vehicle</th>
                    <th className="py-2 pr-3">Current Activity</th>
                    <th className="py-2 pr-3">Duration</th>
                    <th className="py-2 pr-3">Severity</th>
                    <th className="py-2">Review Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {associationRows.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="py-8 text-center text-slate-500">
                        {isLiveData
                          ? 'No person-vehicle associations observed in current stream yet.'
                          : 'No live stream active — start live detection or analyze footage to populate observed behavioral associations.'}
                      </td>
                    </tr>
                  ) : (
                    associationRows.map((row) => (
                      <tr
                        key={row.key}
                        onClick={() => row.eventUid && setSelectedEventUid(row.eventUid)}
                        className={`hover:bg-slate-800/35 ${row.eventUid ? 'cursor-pointer' : ''} ${
                          selectedBehaviorEvent?.event_uid && row.eventUid === selectedBehaviorEvent.event_uid
                            ? 'bg-cyan-500/10'
                            : ''
                        }`}
                      >
                        <td className="py-2 pr-3 font-mono font-bold text-cyan-300">{row.personLabel}</td>
                        <td className="py-2 pr-3 text-slate-300">{row.associatedVehicle}</td>
                        <td className="py-2 pr-3 text-slate-200">{row.targetVehicle}</td>
                        <td className="py-2 pr-3 text-slate-300">{row.activity}</td>
                        <td className="py-2 pr-3 font-mono text-slate-300">{Number(row.durationSec || 0).toFixed(1)}s</td>
                        <td className="py-2 pr-3"><StatusBadge value={row.severity} /></td>
                        <td className="py-2"><StatusBadge value={row.reviewStatus} /></td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#050a14] p-4 flex flex-col">
            <div className="flex items-center justify-between mb-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Behavioral Event Timeline
              </h4>
              {selectedBehaviorEvent && (
                <StatusBadge value={selectedBehaviorEvent.severity || selectedBehaviorEvent.state} />
              )}
            </div>

            {selectedBehaviorEvent ? (
              <div className="space-y-2.5 flex-1">
                <div className="text-xs text-slate-300 border-b border-slate-800 pb-2">
                  <p className="font-semibold text-white">
                    P{String(selectedBehaviorEvent.person_id).padStart(3, '0')} &rarr; V{String(selectedBehaviorEvent.target_vehicle_id).padStart(3, '0')}
                    {selectedBehaviorEvent.previous_vehicle_id
                      ? ` (from V${String(selectedBehaviorEvent.previous_vehicle_id).padStart(3, '0')})`
                      : ''}
                  </p>
                  <p className="text-[11px] text-cyan-300 mt-0.5">
                    {selectedBehaviorEvent.start_attempt_label || selectedBehaviorEvent.state}
                    {selectedBehaviorEvent.heuristic_risk_score != null
                      ? ` • Heuristic Risk: ${Number(selectedBehaviorEvent.heuristic_risk_score).toFixed(0)}/100`
                      : ''}
                  </p>
                </div>

                <div className="space-y-2 max-h-[240px] overflow-y-auto pr-1">
                  {Array.isArray(selectedBehaviorEvent.timeline) && selectedBehaviorEvent.timeline.length > 0 ? (
                    selectedBehaviorEvent.timeline.map((step, i) => {
                      const rawTs = step.step_time || step.time_iso;
                      const labelTs = rawTs
                        ? (rawTs.includes('T') ? new Date(rawTs).toLocaleTimeString() : rawTs)
                        : `${Number(step.video_timestamp_sec || 0).toFixed(1)}s`;
                      return (
                        <div key={i} className="flex items-start gap-2.5 text-xs">
                          <span className="font-mono text-[11px] text-slate-400 shrink-0">{labelTs}</span>
                          <span className="text-slate-200">{step.description}</span>
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-xs text-slate-500">Event observed at current state: {selectedBehaviorEvent.state}.</p>
                  )}
                </div>
              </div>
            ) : (
              <div className="py-10 text-center text-xs text-slate-500 flex-1 flex items-center justify-center">
                No behavioral timeline recorded yet — events appear dynamically from actual tracking sequences.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Database & Live Analytics Charts */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-cyan-400" />
            <h3 className="text-base font-semibold text-white">Real-Time &amp; Historical Telemetry Charts</h3>
          </div>
          <div className="flex items-center gap-1.5 bg-[#091225] border border-slate-800 rounded-lg p-1">
            {TIME_RANGES.map((r) => (
              <button
                key={r.id}
                type="button"
                onClick={() => setTimeRange(r.id)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                  timeRange === r.id
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {r.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* 1. Vehicle Count Over Time */}
          <ChartPanel title="Vehicle Count Over Time" empty={chartTimeline.length === 0}>
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart data={chartTimeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Area type="monotone" dataKey="vehicles" name="Total Vehicles" stroke="#22d3ee" fill="#22d3ee33" />
              </AreaChart>
            </ResponsiveContainer>
          </ChartPanel>

          {/* 2. Vehicle Class Distribution */}
          <ChartPanel title="Vehicle Class Distribution" empty={classDistribution.every((d) => d.count === 0)}>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={classDistribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="class_name" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Bar dataKey="count" name="Tracked Vehicles" fill="#38bdf8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartPanel>

          {/* 3. Pedestrian Count Over Time */}
          <ChartPanel title="Pedestrian Count Over Time" empty={chartTimeline.length === 0}>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={chartTimeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Line type="monotone" dataKey="pedestrians" name="Pedestrians" stroke="#34d399" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </ChartPanel>

          {/* 4. Parked vs Moving Vehicles */}
          <ChartPanel title="Parked vs Moving Vehicles" empty={chartTimeline.length === 0}>
            <ResponsiveContainer width="100%" height={220}>
              <AreaChart data={chartTimeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area type="monotone" dataKey="parked" name="Parked" stackId="1" stroke="#22c55e" fill="#22c55e33" />
                <Area type="monotone" dataKey="moving" name="Moving" stackId="1" stroke="#f59e0b" fill="#f59e0b33" />
              </AreaChart>
            </ResponsiveContainer>
          </ChartPanel>

          {/* 5. FPS Performance */}
          <ChartPanel title="Measured FPS Performance (Capture vs Processing)" empty={chartTimeline.length === 0}>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={chartTimeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="fps" name="Processing FPS" stroke="#22d3ee" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="capture_fps" name="Capture FPS" stroke="#a78bfa" dot={false} strokeWidth={1.5} />
              </LineChart>
            </ResponsiveContainer>
          </ChartPanel>

          {/* 6. Inference Latency */}
          <ChartPanel title="Inference &amp; End-to-End Latency (ms)" empty={chartTimeline.length === 0}>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={chartTimeline}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="inference_ms" name="YOLO Inference (ms)" stroke="#f97316" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="end_to_end_ms" name="End-to-End (ms)" stroke="#ef4444" dot={false} strokeWidth={1.5} />
              </LineChart>
            </ResponsiveContainer>
          </ChartPanel>

          {/* 7. Alert Frequency */}
          <ChartPanel title="Alert Frequency" empty={alertFrequency.length === 0}>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={alertFrequency}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="bucket" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis allowDecimals={false} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Bar dataKey="count" name="Alerts Triggered" fill="#ef4444" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartPanel>

          {/* 8. Hourly Vehicle & Pedestrian Activity */}
          <ChartPanel title="Hourly Vehicle &amp; Pedestrian Activity" empty={hourlyActivity.length === 0}>
            <ResponsiveContainer width="100%" height={220}>
              <BarChart data={hourlyActivity}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="hour" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091225', borderColor: '#334155', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="avg_vehicles" name="Avg Vehicles" fill="#22d3ee" radius={[3, 3, 0, 0]} />
                <Bar dataKey="avg_pedestrians" name="Avg Pedestrians" fill="#34d399" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </ChartPanel>
        </div>
      </div>
    </div>
  );
}

function ChartPanel({ title, empty, children }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#091225] p-4">
      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300 mb-3">{title}</h4>
      {empty ? (
        <div className="h-[220px] flex items-center justify-center text-xs text-slate-500 border border-dashed border-slate-800 rounded-lg">
          No measured telemetry available for this time range yet.
        </div>
      ) : (
        children
      )}
    </div>
  );
}
