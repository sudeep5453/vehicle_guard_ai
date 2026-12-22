import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Circle,
  Eye,
  EyeOff,
  GitBranch,
  Layers,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Radio,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Square,
  Tag,
  Video,
  VideoOff,
} from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { api } from '../services/api';
import { useWebSocket } from '../hooks/useWebSocket';

const MODES = [
  { id: 'fixed_2d', label: 'Method A: Fixed 2D' },
  { id: 'adaptive_perspective', label: 'Method B: Adaptive Perspective' },
  { id: 'depth_verification', label: 'Method C: 3D Depth Verification' },
  { id: 'comparison', label: 'Side-by-Side Comparison' },
];

function formatTimer(sec) {
  const s = Math.max(0, Math.floor(Number(sec || 0)));
  const hh = String(Math.floor(s / 3600)).padStart(2, '0');
  const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

export default function LiveDetectionPage() {
  const [sourceType, setSourceType] = useState('webcam');
  const [sourcePath, setSourcePath] = useState('0');
  const [cameraId, setCameraId] = useState('cam-01');
  const [spatialMode, setSpatialMode] = useState('adaptive_perspective');
  const [modelName, setModelName] = useState('yolo11n.pt');
  const [confThresh, setConfThresh] = useState(0.40);
  const [showDepth, setShowDepth] = useState(false);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showTrackIds, setShowTrackIds] = useState(true);
  const [showAssociationLines, setShowAssociationLines] = useState(true);
  const [showBehaviorOverlays, setShowBehaviorOverlays] = useState(true);
  const [poseEnabled, setPoseEnabled] = useState(true);
  const [speed, setSpeed] = useState(1.0);
  const [loopDemo, setLoopDemo] = useState(false);

  const [discoveredCams, setDiscoveredCams] = useState([]);
  const [demoList, setDemoList] = useState([]);
  const [status, setStatus] = useState(null);
  const [frameMeta, setFrameMeta] = useState(null);
  const [frameUrl, setFrameUrl] = useState(null);
  const [snapshotInfo, setSnapshotInfo] = useState(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [browserStreamActive, setBrowserStreamActive] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const stageRef = useRef(null);
  const prevBlobRef = useRef(null);
  const browserVideoRef = useRef(null);
  const browserCanvasRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const browserLoopRef = useRef(null);
  const inFlightFrameRef = useRef(false);

  const stopBrowserCapture = useCallback(() => {
    if (browserLoopRef.current) {
      clearInterval(browserLoopRef.current);
      browserLoopRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    if (browserVideoRef.current) {
      browserVideoRef.current.srcObject = null;
    }
    inFlightFrameRef.current = false;
    setBrowserStreamActive(false);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [st, cams, vids, setRes] = await Promise.all([
        api.getDetectionStatus(),
        api.getCameras(),
        api.getVideos(),
        api.getSettings(),
      ]);
      setStatus(st);
      setDiscoveredCams(cams?.discovered || []);
      setDemoList(vids?.demo_videos || []);
      if (st?.spatial_mode) setSpatialMode(st.spatial_mode);
      if (typeof st?.show_depth_overlay === 'boolean') setShowDepth(st.show_depth_overlay);
      if (typeof st?.show_boxes === 'boolean') setShowBoxes(st.show_boxes);
      if (typeof st?.show_track_ids === 'boolean') setShowTrackIds(st.show_track_ids);
      if (typeof st?.show_association_lines === 'boolean') setShowAssociationLines(st.show_association_lines);
      if (typeof st?.show_behavior_overlays === 'boolean') setShowBehaviorOverlays(st.show_behavior_overlays);
      if (typeof st?.pose_enabled === 'boolean') setPoseEnabled(st.pose_enabled);
      if (setRes?.settings?.pose_enabled !== undefined && st?.pose_enabled === undefined) {
        setPoseEnabled(Boolean(setRes.settings.pose_enabled));
      }
      if (setRes?.settings?.confidence_threshold !== undefined) {
        setConfThresh(Number(setRes.settings.confidence_threshold));
      }
      if (setRes?.settings?.active_model) {
        setModelName(String(setRes.settings.active_model).split('/').pop());
      }
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refreshAll();
    return () => {
      stopBrowserCapture();
      if (prevBlobRef.current) {
        URL.revokeObjectURL(prevBlobRef.current);
        prevBlobRef.current = null;
      }
    };
  }, [refreshAll, stopBrowserCapture]);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  useWebSocket(
    '/ws/video?encoding=binary',
    useCallback((msg) => {
      if (msg.type === 'binary_frame' && msg.objectUrl) {
        if (prevBlobRef.current) URL.revokeObjectURL(prevBlobRef.current);
        prevBlobRef.current = msg.objectUrl;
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
        setFrameMeta(msg);
      }
    }, []),
    true
  );

  useWebSocket(
    '/ws/stats',
    useCallback(
      (msg) => {
        if (msg.type === 'stats_update') {
          setStatus(msg);
          if (!msg.running) {
            setFrameMeta(null);
            if (msg.last_error) setError(msg.last_error);
            if (msg.status === 'STOPPED' || msg.status === 'COMPLETED' || msg.status === 'ERROR') {
              stopBrowserCapture();
            }
          }
        }
      },
      [stopBrowserCapture]
    ),
    true
  );

  const startBrowserCapture = async (sessionId, camId) => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Browser camera API (navigator.mediaDevices.getUserMedia) is unavailable on this context.');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 } },
      audio: false,
    });
    mediaStreamRef.current = stream;
    const vid = browserVideoRef.current;
    if (!vid) {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error('Video capture element not ready.');
    }
    vid.srcObject = stream;
    await vid.play();
    setBrowserStreamActive(true);

    browserLoopRef.current = setInterval(async () => {
      if (inFlightFrameRef.current || !vid.videoWidth || !vid.videoHeight) return;
      const canvas = browserCanvasRef.current;
      if (!canvas) return;
      canvas.width = vid.videoWidth;
      canvas.height = vid.videoHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
      const b64 = canvas.toDataURL('image/jpeg', 0.72);
      inFlightFrameRef.current = true;
      try {
        await api.pushBrowserFrame({
          frame_b64: b64,
          camera_id: camId,
          session_id: sessionId,
          timestamp_ms: Date.now(),
        });
      } catch {
        // Session may have stopped cleanly
      } finally {
        inFlightFrameRef.current = false;
      }
    }, 100);
  };

  const handleStart = async () => {
    setLoading(true);
    setError('');
    setSnapshotInfo(null);
    stopBrowserCapture();
    try {
      const res = await api.startDetection({
        source_type: sourceType,
        source_path: sourcePath || null,
        camera_id: cameraId,
        spatial_mode: spatialMode,
        model_name: modelName,
        confidence_threshold: Number(confThresh),
        show_depth_overlay: showDepth,
        show_boxes: showBoxes,
        show_track_ids: showTrackIds,
        show_association_lines: showAssociationLines,
        show_behavior_overlays: showBehaviorOverlays,
        pose_enabled: poseEnabled,
        playback_speed: Number(speed),
        loop_video: sourceType === 'demo' ? loopDemo : false,
      });
      setStatus(res.status);
      if (sourceType === 'browser_webcam') {
        await startBrowserCapture(res.status.session_id, cameraId);
      }
    } catch (err) {
      stopBrowserCapture();
      try {
        await api.stopDetection();
      } catch {
        // ignore cleanup
      }
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleStop = async () => {
    setLoading(true);
    stopBrowserCapture();
    try {
      const res = await api.stopDetection();
      setStatus(res.status);
      setFrameMeta(null);
      if (prevBlobRef.current) {
        URL.revokeObjectURL(prevBlobRef.current);
        prevBlobRef.current = null;
      }
      setFrameUrl(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRestart = async () => {
    setLoading(true);
    setError('');
    stopBrowserCapture();
    try {
      const res = await api.restartDetection();
      setStatus(res.status);
      if (res.status?.source_type === 'browser_webcam') {
        await startBrowserCapture(res.status.session_id, res.status.camera_id);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleControl = async (action, extra = {}) => {
    try {
      const res = await api.controlDetection({ action, ...extra });
      setStatus(res.status);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleScreenshot = async () => {
    setError('');
    try {
      const res = await api.captureSnapshot();
      setSnapshotInfo(res.snapshot_url);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRecordingToggle = async () => {
    setError('');
    try {
      if (status?.recording_active) {
        const res = await api.stopRecording();
        setSnapshotInfo(res.recording_url);
      } else {
        await api.startRecording();
      }
      await refreshAll();
    } catch (err) {
      setError(err.message);
    }
  };

  const toggleFullscreen = () => {
    if (!stageRef.current) return;
    if (!document.fullscreenElement) {
      stageRef.current.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  };

  const running = Boolean(status?.running);
  const paused = Boolean(status?.paused);
  const connStatus = status?.status || 'OFFLINE';
  const isLiveData = Boolean(frameMeta?.is_live_data ?? status?.is_live_data);
  const detections = useMemo(() => frameMeta?.detections || [], [frameMeta]);
  const classCounts = frameMeta?.class_counts || status?.class_counts || {};

  return (
    <div className="space-y-5">
      {/* Hidden WebRTC getUserMedia capture elements */}
      <video ref={browserVideoRef} playsInline muted className="hidden" />
      <canvas ref={browserCanvasRef} className="hidden" />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-bold text-white tracking-tight">Live Detection Monitor</h2>
          <p className="text-sm text-slate-400">
            Real-time webcam, browser camera, RTSP CCTV, and local footage monitoring with ByteTrack IDs &amp; spatial proximity alerts.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <StatusBadge value={connStatus} />
          <span className="px-2.5 py-1 rounded-md bg-[#091225] border border-slate-800 text-xs font-mono text-cyan-300">
            Session {formatTimer(frameMeta?.session_duration_sec ?? status?.session_duration_sec)}
          </span>
          <button
            type="button"
            onClick={refreshAll}
            className="p-2 rounded-lg bg-[#091225] border border-slate-800 text-slate-300 hover:text-white"
            title="Discover Cameras & Refresh Status"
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

      {frameMeta?.depth_fallback_reason && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-300">
          {frameMeta.depth_fallback_reason}
        </div>
      )}

      {snapshotInfo && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-300 flex items-center justify-between">
          <span>Saved evidence media: {snapshotInfo}</span>
          <a href={snapshotInfo} target="_blank" rel="noreferrer" className="underline font-semibold">
            Open Media
          </a>
        </div>
      )}

      {/* Primary Camera & Pipeline Controls */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-6 gap-3.5 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Camera / Input Source</label>
            <select
              value={sourceType}
              onChange={(e) => {
                const st = e.target.value;
                setSourceType(st);
                if (st === 'webcam') setSourcePath('0');
                else if (st === 'browser_webcam') setSourcePath('browser');
                else setSourcePath('');
              }}
              className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
            >
              <option value="webcam">Server Webcam (OpenCV)</option>
              <option value="browser_webcam">Browser Webcam (getUserMedia)</option>
              <option value="rtsp">Authorized RTSP Stream</option>
              <option value="local">Local CCTV Video Path</option>
              <option value="demo">Demo Mode (Explicit Sample Video)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">
              {sourceType === 'webcam'
                ? 'Detected / Index'
                : sourceType === 'browser_webcam'
                ? 'Browser Permission'
                : sourceType === 'demo'
                ? 'Demo Video Clip'
                : sourceType === 'rtsp'
                ? 'RTSP URL'
                : 'File Path'}
            </label>
            {sourceType === 'demo' ? (
              <select
                value={sourcePath}
                onChange={(e) => setSourcePath(e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              >
                <option value="">Default Demo Video</option>
                {demoList.map((d) => (
                  <option key={d.path} value={d.path}>
                    {d.name} ({d.size_mb} MB)
                  </option>
                ))}
              </select>
            ) : sourceType === 'browser_webcam' ? (
              <div className="rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-xs text-slate-300">
                {browserStreamActive ? 'WebRTC Camera Streaming' : 'Will prompt browser permission on Start'}
              </div>
            ) : sourceType === 'webcam' && discoveredCams.some((c) => c.source_type === 'webcam') ? (
              <select
                value={sourcePath}
                onChange={(e) => setSourcePath(e.target.value)}
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              >
                {discoveredCams
                  .filter((c) => c.source_type === 'webcam')
                  .map((c) => (
                    <option key={c.camera_id} value={c.source_target}>
                      {c.name} ({c.resolution})
                    </option>
                  ))}
                <option value="0">Camera Index 0 (Manual)</option>
                <option value="1">Camera Index 1 (Manual)</option>
              </select>
            ) : (
              <input
                type="text"
                value={sourcePath}
                onChange={(e) => setSourcePath(e.target.value)}
                placeholder={
                  sourceType === 'webcam'
                    ? '0'
                    : sourceType === 'rtsp'
                    ? 'rtsp://192.168.1.50:554/stream1'
                    : 'datasets/demo/parking_lot_demo.mp4'
                }
                className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
              />
            )}
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Spatial Strategy</label>
            <select
              value={spatialMode}
              onChange={(e) => {
                const mode = e.target.value;
                setSpatialMode(mode);
                if (running) handleControl('set_mode', { spatial_mode: mode });
              }}
              className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
            >
              {MODES.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">Model &amp; Camera ID</label>
            <div className="flex gap-2">
              <select
                value={modelName}
                onChange={(e) => {
                  const m = e.target.value;
                  setModelName(m);
                  if (running) handleControl('update_thresholds', { active_model: `models/${m}` });
                }}
                className="flex-1 rounded-lg bg-[#050a14] border border-slate-700 px-2 py-2 text-xs text-slate-100"
              >
                <option value="yolo11n.pt">YOLO11n (Fast)</option>
                <option value="yolo11s.pt">YOLO11s (Accurate)</option>
                <option value="best.pt">Custom best.pt</option>
              </select>
              <input
                type="text"
                value={cameraId}
                onChange={(e) => setCameraId(e.target.value)}
                className="w-20 rounded-lg bg-[#050a14] border border-slate-700 px-2 py-2 text-xs text-slate-100"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-400 mb-1">
              Confidence ({Number(confThresh).toFixed(2)}) &amp; Speed
            </label>
            <div className="flex items-center gap-2">
              <input
                type="range"
                min={0.15}
                max={0.9}
                step={0.05}
                value={confThresh}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setConfThresh(v);
                  if (running) handleControl('update_thresholds', { confidence_threshold: v });
                }}
                className="flex-1 accent-cyan-400"
              />
              <select
                value={speed}
                onChange={(e) => {
                  const sp = Number(e.target.value);
                  setSpeed(sp);
                  if (running) handleControl('set_speed', { playback_speed: sp });
                }}
                className="w-16 rounded-lg bg-[#050a14] border border-slate-700 px-1.5 py-2 text-xs text-slate-100"
              >
                <option value={0.5}>0.5x</option>
                <option value={1.0}>1.0x</option>
                <option value={1.5}>1.5x</option>
                <option value={2.0}>2.0x</option>
              </select>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {!running ? (
              <button
                type="button"
                disabled={loading}
                onClick={handleStart}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition disabled:opacity-50"
              >
                <Play className="w-4 h-4" />
                Start Detection
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => handleControl(paused ? 'resume' : 'pause')}
                  className="flex-1 inline-flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-white text-xs font-medium"
                >
                  {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
                  {paused ? 'Resume' : 'Pause'}
                </button>
                <button
                  type="button"
                  disabled={loading}
                  onClick={handleStop}
                  className="flex-1 inline-flex items-center justify-center gap-1 px-2.5 py-2 rounded-lg bg-red-500/20 hover:bg-red-500/30 border border-red-500/40 text-red-300 text-xs font-semibold"
                >
                  <Square className="w-3.5 h-3.5" />
                  Stop
                </button>
              </>
            )}
          </div>
        </div>

        {/* Secondary Interactive Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-slate-800/80 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!running}
              onClick={handleRestart}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#050a14] border border-slate-700 text-slate-300 hover:text-white disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restart Camera
            </button>

            <button
              type="button"
              disabled={!isLiveData}
              onClick={handleScreenshot}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#050a14] border border-slate-700 text-slate-300 hover:text-white disabled:opacity-40"
            >
              <Camera className="w-3.5 h-3.5 text-cyan-400" />
              Screenshot
            </button>

            <button
              type="button"
              disabled={!isLiveData}
              onClick={handleRecordingToggle}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border disabled:opacity-40 ${
                status?.recording_active
                  ? 'bg-red-500/20 border-red-500/50 text-red-300'
                  : 'bg-[#050a14] border-slate-700 text-slate-300 hover:text-white'
              }`}
            >
              <Circle className={`w-3.5 h-3.5 ${status?.recording_active ? 'fill-red-500 animate-pulse' : ''}`} />
              {status?.recording_active ? 'Stop Recording' : 'Record Clip'}
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !showBoxes;
                setShowBoxes(next);
                if (running) handleControl('toggle_boxes', { show_boxes: next });
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
                showBoxes
                  ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                  : 'bg-[#050a14] border-slate-700 text-slate-400'
              }`}
            >
              {showBoxes ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
              Bounding Boxes
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !showTrackIds;
                setShowTrackIds(next);
                if (running) handleControl('toggle_track_ids', { show_track_ids: next });
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
                showTrackIds
                  ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                  : 'bg-[#050a14] border-slate-700 text-slate-400'
              }`}
            >
              <Tag className="w-3.5 h-3.5" />
              Tracking IDs
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !showDepth;
                setShowDepth(next);
                if (running) handleControl('toggle_depth', { show_depth_overlay: next });
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
                showDepth
                  ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                  : 'bg-[#050a14] border-slate-700 text-slate-400'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              Depth Overlay
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !showAssociationLines;
                setShowAssociationLines(next);
                if (running) handleControl('toggle_association_lines', { show_association_lines: next });
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
                showAssociationLines
                  ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                  : 'bg-[#050a14] border-slate-700 text-slate-400'
              }`}
            >
              <GitBranch className="w-3.5 h-3.5" />
              Association Lines
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !showBehaviorOverlays;
                setShowBehaviorOverlays(next);
                if (running) handleControl('toggle_behavior_overlays', { show_behavior_overlays: next });
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
                showBehaviorOverlays
                  ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                  : 'bg-[#050a14] border-slate-700 text-slate-400'
              }`}
            >
              <ShieldAlert className="w-3.5 h-3.5" />
              Behavior Overlays
            </button>

            <button
              type="button"
              onClick={() => {
                const next = !poseEnabled;
                setPoseEnabled(next);
                if (running) handleControl('toggle_pose', { pose_enabled: next });
              }}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
                poseEnabled
                  ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                  : 'bg-[#050a14] border-slate-700 text-slate-400'
              }`}
            >
              Pose ({poseEnabled ? 'ON' : 'OFF'})
            </button>

            {sourceType === 'demo' && (
              <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={loopDemo}
                  onChange={(e) => setLoopDemo(e.target.checked)}
                  className="accent-cyan-400"
                />
                Loop Demo Clip
              </label>
            )}
          </div>

          <button
            type="button"
            onClick={toggleFullscreen}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#050a14] border border-slate-700 text-slate-300 hover:text-white"
          >
            {isFullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
            {isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
          </button>
        </div>
      </div>

      {/* Main Video Stage + Activity Panel */}
      <div className="grid grid-cols-1 xl:grid-cols-4 gap-5">
        <div ref={stageRef} className="xl:col-span-3 rounded-xl border border-slate-800 bg-[#091225] p-4 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-3 text-xs text-slate-400">
            <div className="flex flex-wrap items-center gap-4">
              <span className="flex items-center gap-1.5 text-slate-200 font-medium">
                <Radio className={`w-3.5 h-3.5 ${connStatus === 'LIVE' ? 'text-emerald-400 animate-pulse' : 'text-slate-500'}`} />
                {status?.status_message || 'Camera Offline'}
              </span>
              <span>
                FPS:{' '}
                <strong className="text-cyan-400">
                  {isLiveData && frameMeta?.fps != null ? frameMeta.fps.toFixed(1) : 'Unavailable'}
                </strong>
              </span>
              <span>
                YOLO:{' '}
                <strong className="text-slate-200">
                  {isLiveData && frameMeta?.inference_ms != null ? `${frameMeta.inference_ms.toFixed(1)} ms` : 'Unavailable'}
                </strong>
              </span>
              <span>
                Dropped: <strong className="text-slate-200">{status?.dropped_frames ?? 0}</strong>
              </span>
            </div>
            <div>
              Persons:{' '}
              <strong className="text-white">{isLiveData ? (frameMeta?.person_count ?? 0) : 'Unavailable'}</strong>{' '}
              &bull; Vehicles:{' '}
              <strong className="text-white">{isLiveData ? (frameMeta?.vehicle_count ?? 0) : 'Unavailable'}</strong>{' '}
              (Parked:{' '}
              <strong className="text-emerald-400">{isLiveData ? (frameMeta?.parked_vehicle_count ?? 0) : '-'}</strong>{' '}
              / Unique:{' '}
              <strong className="text-cyan-300">{frameMeta?.unique_vehicle_count ?? status?.unique_vehicle_count ?? 0}</strong>)
            </div>
          </div>

          <div className="rounded-lg bg-black border border-slate-800 aspect-video flex items-center justify-center overflow-hidden">
            {frameUrl ? (
              <img src={frameUrl} alt="Live detection canvas" className="w-full h-full object-contain" />
            ) : (
              <div className="text-center p-10">
                <VideoOff className="w-12 h-12 text-slate-600 mx-auto mb-3" />
                <p className="text-sm text-slate-300 font-medium">
                  {running ? status?.status_message || 'Connecting video stream...' : 'Camera Offline — No Active Stream'}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  Select Webcam, Browser Camera, Authorized RTSP stream, or Local Video and press Start Detection.
                </p>
              </div>
            )}
          </div>

          {/* Per-Class Vehicle Counts Bar */}
          <div className="grid grid-cols-5 gap-2 mt-3">
            {['car', 'motorcycle', 'truck', 'bus', 'bicycle'].map((cls) => (
              <div key={cls} className="rounded-lg border border-slate-800 bg-[#060d1c] px-3 py-2 text-center">
                <p className="text-[10px] uppercase tracking-wider text-slate-400">{cls}</p>
                <p className="text-base font-bold text-white tabular-nums">
                  {isLiveData ? (classCounts[cls] ?? 0) : '-'}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* Active Behavioral & Proximity Events */}
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-4 flex flex-col">
          <div className="flex items-center justify-between gap-2 mb-2">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Eye className="w-4 h-4 text-cyan-400" />
              Behavioral &amp; Proximity Events
            </h3>
            <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
              Action Classifier: {frameMeta?.action_classifier_status?.status || status?.action_classifier_status?.status || 'UNAVAILABLE'}
            </span>
          </div>
          <p className="text-[11px] text-slate-500 mb-3">
            Lines: Green=Associated &bull; Yellow=Proximity &bull; Orange=Physical Interaction &bull; Red=High Priority Review
          </p>

          <div className="space-y-2.5 overflow-y-auto flex-1 max-h-[480px] pr-1">
            {Array.isArray(frameMeta?.behavioral_events) && frameMeta.behavioral_events.length > 0 && (
              <div className="space-y-2 pb-2 border-b border-slate-800/80">
                <p className="text-[10px] uppercase tracking-wider text-cyan-300 font-semibold">
                  Cross-Vehicle Behavioral Sequences
                </p>
                {frameMeta.behavioral_events.map((bev, i) => (
                  <div key={`${bev.event_uid || i}`} className="rounded-lg border border-slate-700/80 bg-[#060d1c] p-3 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-white">
                        P{String(bev.person_id).padStart(3, '0')}
                        {bev.previous_vehicle_id ? ` (V${String(bev.previous_vehicle_id).padStart(3, '0')})` : ''}
                        {' -> '}V{String(bev.target_vehicle_id).padStart(3, '0')}
                      </span>
                      <StatusBadge value={bev.severity || bev.state} />
                    </div>
                    <p className="text-[11px] font-medium text-cyan-300">{bev.start_attempt_label || bev.state}</p>
                    <p className="text-[11px] text-slate-300">{bev.explanation}</p>
                    <div className="flex items-center justify-between text-[10px] text-slate-400 pt-1">
                      <span>Dur: {Number(bev.interaction_duration_sec || 0).toFixed(1)}s</span>
                      <span>Heuristic Risk: {Number(bev.heuristic_risk_score || 0).toFixed(0)}/100</span>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {!frameMeta?.activities || frameMeta.activities.length === 0 ? (
              (!frameMeta?.behavioral_events || frameMeta.behavioral_events.length === 0) && (
                <div className="text-xs text-slate-500 py-8 text-center">
                  {isLiveData ? 'No elevated person-vehicle events in current frame.' : 'No Live Data — Stream inactive.'}
                </div>
              )
            ) : (
              frameMeta.activities.map((act, idx) => (
                <div key={`${act.person_id}-${act.vehicle_id}-${idx}`} className="rounded-lg border border-slate-800 bg-[#060d1c] p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold text-white">
                      Person P{act.person_id} &harr; Vehicle V{act.vehicle_id}
                    </span>
                    <StatusBadge value={act.state} />
                  </div>
                  <p className="text-xs text-slate-300 mt-1">{act.activity_type}</p>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400">
                    <span>Duration: {act.duration_sec}s</span>
                    <span>Approaches: {act.approach_count}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Live Tracked Objects Table */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold text-white">Real-Time Tracked Vehicles &amp; Persons</h3>
          <span className="text-xs text-slate-400">
            Active tracks in current frame: <strong className="text-cyan-400">{detections.length}</strong>
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">Track ID</th>
                <th className="py-2 pr-4">Object Type</th>
                <th className="py-2 pr-4">Confidence</th>
                <th className="py-2 pr-4">Movement Status</th>
                <th className="py-2 pr-4">First Detected (s)</th>
                <th className="py-2 pr-4">Visible Duration</th>
                <th className="py-2">Event Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {detections.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    {isLiveData ? 'No vehicles or persons currently visible in frame.' : 'No Active Stream — Start detection to populate live tracks.'}
                  </td>
                </tr>
              ) : (
                detections.map((d) => (
                  <tr key={`${d.label_tag}-${d.track_id}`} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-4 font-mono font-bold text-cyan-300">{d.label_tag || d.track_id}</td>
                    <td className="py-2.5 pr-4 capitalize text-slate-200">{d.class_name}</td>
                    <td className="py-2.5 pr-4 text-slate-300">{(Number(d.confidence || 0) * 100).toFixed(1)}%</td>
                    <td className="py-2.5 pr-4">
                      <StatusBadge value={d.is_parked ? 'STATIONARY' : (d.movement || 'moving').toUpperCase()} />
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-400">{Number(d.first_seen_ts || 0).toFixed(1)}s</td>
                    <td className="py-2.5 pr-4 font-mono text-white">{Number(d.visible_duration_sec || 0).toFixed(1)}s</td>
                    <td className="py-2.5">
                      <StatusBadge value={d.event_state || 'NORMAL'} />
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
