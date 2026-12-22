import React, { useCallback, useEffect, useState } from 'react';
import Sidebar from './components/Sidebar';
import DashboardPage from './pages/DashboardPage';
import LiveDetectionPage from './pages/LiveDetectionPage';
import VideoAnalysisPage from './pages/VideoAnalysisPage';
import DepthAnalysisPage from './pages/DepthAnalysisPage';
import AlertHistoryPage from './pages/AlertHistoryPage';
import PerformancePage from './pages/PerformancePage';
import DatasetManagementPage from './pages/DatasetManagementPage';
import ModelTrainingPage from './pages/ModelTrainingPage';
import SettingsPage from './pages/SettingsPage';
import AboutProjectPage from './pages/AboutProjectPage';
import { api } from './services/api';
import { useWebSocket } from './hooks/useWebSocket';
import { playAlertChime } from './utils/audioAlert';

export default function App() {
  const [activePage, setActivePage] = useState('dashboard');
  const [liveRunning, setLiveRunning] = useState(false);
  const [pendingAlerts, setPendingAlerts] = useState(0);
  const [toastAlert, setToastAlert] = useState(null);
  const [audioEnabled, setAudioEnabled] = useState(true);

  const syncHeaderStatus = useCallback(async () => {
    try {
      const [dash, settingsRes] = await Promise.all([api.getDashboard(), api.getSettings()]);
      setLiveRunning(Boolean(dash?.live?.running));
      setPendingAlerts(dash?.summary?.pending_review_alerts ?? 0);
      setAudioEnabled(Boolean(settingsRes?.settings?.audio_alerts_enabled ?? true));
    } catch {
      // backend might be booting
    }
  }, []);

  const { connected: statsConnected } = useWebSocket(
    '/ws/stats',
    useCallback((msg) => {
      if (msg?.type === 'stats_update') {
        setLiveRunning(Boolean(msg.running));
      }
    }, []),
    true
  );

  useEffect(() => {
    syncHeaderStatus();
  }, [syncHeaderStatus]);

  useEffect(() => {
    if (statsConnected) return undefined;
    const t = setInterval(syncHeaderStatus, 15000);
    return () => clearInterval(t);
  }, [statsConnected, syncHeaderStatus]);

  useWebSocket(
    '/ws/alerts',
    useCallback(
      (msg) => {
        if (msg.type === 'new_alert' && msg.alert) {
          setToastAlert(msg.alert);
          setPendingAlerts((n) => n + 1);
          if (audioEnabled) {
            playAlertChime(msg.alert.severity || 'MEDIUM');
          }
          setTimeout(() => setToastAlert(null), 6000);
        }
      },
      [audioEnabled]
    ),
    true
  );

  const renderPage = () => {
    switch (activePage) {
      case 'dashboard':
        return <DashboardPage onNavigate={setActivePage} />;
      case 'live':
        return <LiveDetectionPage />;
      case 'video':
        return <VideoAnalysisPage />;
      case 'depth':
        return <DepthAnalysisPage />;
      case 'alerts':
        return <AlertHistoryPage />;
      case 'performance':
        return <PerformancePage />;
      case 'datasets':
        return <DatasetManagementPage />;
      case 'training':
        return <ModelTrainingPage />;
      case 'settings':
        return <SettingsPage />;
      case 'about':
        return <AboutProjectPage />;
      default:
        return <DashboardPage onNavigate={setActivePage} />;
    }
  };

  return (
    <div className="min-h-screen flex bg-[#050a14] text-slate-100">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        liveRunning={liveRunning}
        pendingAlerts={pendingAlerts}
      />

      <main className="flex-1 min-w-0 p-6 lg:p-8 overflow-y-auto">
        {toastAlert && (
          <div className="fixed bottom-5 right-5 z-50 max-w-sm rounded-xl border border-red-500/60 bg-[#0c1428]/95 p-4 shadow-2xl shadow-black/70 backdrop-blur">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-xs font-bold text-red-400 uppercase tracking-wider">
                  Alert ({toastAlert.severity}) &bull; {toastAlert.review_status === 'PENDING_REVIEW' ? 'Requires Human Review' : toastAlert.review_status}
                </p>
                <p className="text-sm font-semibold text-white mt-0.5">{toastAlert.activity_type}</p>
                <p className="text-xs text-slate-300 mt-0.5">
                  {toastAlert.camera_id} &bull; P{String(toastAlert.person_track_id).padStart(3, '0')}
                  {toastAlert.previous_vehicle_id ? ` (prev V${String(toastAlert.previous_vehicle_id).padStart(3, '0')})` : ''}
                  {' -> '}V{String(toastAlert.target_vehicle_id || toastAlert.vehicle_track_id).padStart(3, '0')}
                </p>
                {toastAlert.risk_score != null && (
                  <p className="text-[11px] text-amber-300 mt-0.5">
                    Heuristic Risk Score: {Number(toastAlert.risk_score).toFixed(0)}/100 ({toastAlert.evidence_reliability || 'MEDIUM'} evidence)
                  </p>
                )}
              </div>
              <button
                type="button"
                onClick={() => {
                  setToastAlert(null);
                  setActivePage('alerts');
                }}
                className="text-xs font-semibold text-cyan-400 hover:text-cyan-300"
              >
                Review
              </button>
            </div>
          </div>
        )}

        {renderPage()}
      </main>
    </div>
  );
}
