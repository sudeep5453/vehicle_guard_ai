/** Centralized REST & WebSocket API client for VEHICLE GUARD AI */

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || err.message || detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  const contentType = res.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    return res.json();
  }
  return res;
}

export function getWsUrl(channelPath) {
  const envWs = (import.meta.env.VITE_WS_BASE_URL || '').replace(/\/+$/, '');
  if (envWs) {
    return `${envWs}${channelPath}`;
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${channelPath}`;
}

function buildQuery(params = {}) {
  const q = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '') q.append(k, String(v));
  });
  const qs = q.toString();
  return qs ? `?${qs}` : '';
}

export const api = {
  getHealth: () => request('/api/health'),
  getDashboard: () => request('/api/dashboard'),
  getAnalytics: (range = '15m') => request(`/api/analytics${buildQuery({ range })}`),

  // Cameras & Discovery
  getCameras: () => request('/api/cameras'),
  registerCamera: (payload) =>
    request('/api/cameras', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getCameraStatus: (id) => request(`/api/cameras/${encodeURIComponent(id)}/status`),

  // Detection & Live Controls
  startDetection: (payload) =>
    request('/api/detection/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  stopDetection: () => request('/api/detection/stop', { method: 'POST' }),
  pauseDetection: () => request('/api/detection/pause', { method: 'POST' }),
  resumeDetection: () => request('/api/detection/resume', { method: 'POST' }),
  restartDetection: () => request('/api/detection/restart', { method: 'POST' }),
  controlDetection: (payload) =>
    request('/api/detection/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getDetectionStatus: () => request('/api/detection/status'),
  getLiveDetection: () => request('/api/detection/live'),
  getDetectionHistory: (params = {}) => request(`/api/detection/history${buildQuery(params)}`),
  pushBrowserFrame: (payload) =>
    request('/api/detection/browser-frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  captureSnapshot: () => request('/api/detection/snapshot', { method: 'POST' }),
  startRecording: () => request('/api/detection/recording/start', { method: 'POST' }),
  stopRecording: () => request('/api/detection/recording/stop', { method: 'POST' }),

  // Vehicles Tracking
  getLiveVehicles: () => request('/api/vehicles/live'),
  getVehicleHistory: (params = {}) => request(`/api/vehicles/history${buildQuery(params)}`),
  getVehicleStatistics: () => request('/api/vehicles/statistics'),

  // Behavioral Security Monitoring
  getBehaviorSummary: () => request('/api/behavior/summary'),
  getBehaviorEvents: (params = {}) => request(`/api/behavior/events${buildQuery(params)}`),
  getBehaviorAssociations: (params = {}) => request(`/api/behavior/associations${buildQuery(params)}`),
  getBehaviorTimeline: (eventUid) => request(`/api/behavior/timelines/${encodeURIComponent(eventUid)}`),
  getParkingZones: () => request('/api/behavior/zones'),
  saveParkingZones: (parkingZones) =>
    request('/api/behavior/zones', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ parking_zones: parkingZones }),
    }),

  // Uploaded Videos
  uploadVideo: (file, spatialMode = 'adaptive_perspective', autoProcess = true) => {
    const form = new FormData();
    form.append('file', file);
    form.append('spatial_mode', spatialMode);
    form.append('auto_process', String(autoProcess));
    return request('/api/upload', { method: 'POST', body: form });
  },
  uploadVideoWithProgress: (file, spatialMode = 'adaptive_perspective', autoProcess = true, onProgress = null) =>
    new Promise((resolve, reject) => {
      const form = new FormData();
      form.append('file', file);
      form.append('spatial_mode', spatialMode);
      form.append('auto_process', String(autoProcess));

      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/api/upload`);
      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable && onProgress) {
          onProgress(Math.round((evt.loaded / evt.total) * 100));
        }
      };
      xhr.onload = () => {
        try {
          const parsed = JSON.parse(xhr.responseText || '{}');
          if (xhr.status >= 200 && xhr.status < 300) {
            resolve(parsed);
          } else {
            reject(new Error(parsed.detail || parsed.message || `HTTP ${xhr.status}`));
          }
        } catch {
          reject(new Error(`HTTP ${xhr.status}`));
        }
      };
      xhr.onerror = () => reject(new Error('Network error during video upload.'));
      xhr.send(form);
    }),
  getVideos: () => request('/api/videos'),
  getVideoJob: (jobUid) => request(`/api/videos/${jobUid}`),
  getVideoProgress: (jobUid) => request(`/api/video/${jobUid}/progress`),
  cancelVideoJob: (jobUid) => request(`/api/video/${jobUid}/cancel`, { method: 'POST' }),
  getVideoDownloadUrl: (jobUid, format = 'mp4') =>
    `${API_BASE}/api/video/${jobUid}/download${buildQuery({ format })}`,

  // Depth Frame Analysis
  analyzeDepth: ({ file = null, videoPath = null, frameIndex = 30, depthDiffThreshold = null }) => {
    const form = new FormData();
    if (file) form.append('file', file);
    if (videoPath) form.append('video_path', videoPath);
    form.append('frame_index', String(frameIndex));
    if (depthDiffThreshold !== null && depthDiffThreshold !== undefined) {
      form.append('depth_diff_threshold', String(depthDiffThreshold));
    }
    return request('/api/depth/analyze', { method: 'POST', body: form });
  },

  // Alerts
  getAlerts: (params = {}) => request(`/api/alerts${buildQuery(params)}`),
  reviewAlert: (id, payload) =>
    request(`/api/alerts/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getAlertExportUrl: (params = {}) => `${API_BASE}/api/alerts/export${buildQuery(params)}`,

  // Datasets
  getDatasets: () => request('/api/datasets'),
  downloadDatasets: (payload) =>
    request('/api/datasets/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getDatasetAnnotations: (params = {}) => request(`/api/datasets/annotations${buildQuery(params)}`),
  updateDatasetAnnotation: (id, payload) =>
    request(`/api/datasets/annotations/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  // Training
  startTraining: (payload) =>
    request('/api/training/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getTrainingStatus: () => request('/api/training/status'),
  selectCheckpoint: (modelName) =>
    request('/api/training/select', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model_name: modelName }),
    }),

  // Metrics & Settings
  getMetrics: () => request('/api/metrics'),
  triggerEvaluation: (payload = { max_samples: 150, run_depth: true }) =>
    request('/api/metrics/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getSettings: () => request('/api/settings'),
  updateSettings: (payload) =>
    request('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  runRetentionCleanup: () => request('/api/settings/retention-cleanup', { method: 'POST' }),
};
