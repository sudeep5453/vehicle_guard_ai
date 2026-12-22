import React from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Cpu,
  Database,
  FileVideo,
  Info,
  Layers,
  LayoutDashboard,
  Settings,
  ShieldCheck,
  Video,
} from 'lucide-react';

export const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'live', label: 'Live Detection', icon: Video },
  { id: 'video', label: 'Video Analysis', icon: FileVideo },
  { id: 'depth', label: 'Depth Analysis', icon: Layers },
  { id: 'alerts', label: 'Alert History', icon: AlertTriangle },
  { id: 'performance', label: 'Performance', icon: BarChart3 },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'training', label: 'Model Training', icon: Cpu },
  { id: 'settings', label: 'Settings', icon: Settings },
  { id: 'about', label: 'About Project', icon: Info },
];

export default function Sidebar({ activePage, onNavigate, liveRunning, pendingAlerts }) {
  return (
    <aside className="w-64 shrink-0 border-r border-slate-800/80 bg-[#070d1d] flex flex-col justify-between min-h-screen">
      <div>
        {/* Brand Header */}
        <div className="px-5 py-5 border-b border-slate-800/80">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-cyan-500/15 border border-cyan-500/40 flex items-center justify-center text-cyan-400 shadow-lg shadow-cyan-950/50">
              <ShieldCheck className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-wider text-white">VEHICLE GUARD AI</h1>
              <p className="text-[11px] text-cyan-400/90 font-medium">Surveillance Analytics</p>
            </div>
          </div>

          <div className="mt-4 flex items-center justify-between px-3 py-1.5 rounded-lg bg-[#0b152c] border border-slate-800 text-xs">
            <span className="flex items-center gap-2 text-slate-300">
              <Activity className={`w-3.5 h-3.5 ${liveRunning ? 'text-emerald-400 animate-pulse' : 'text-slate-500'}`} />
              Pipeline
            </span>
            <span className={`font-semibold ${liveRunning ? 'text-emerald-400' : 'text-slate-400'}`}>
              {liveRunning ? 'ACTIVE' : 'STANDBY'}
            </span>
          </div>
        </div>

        {/* Navigation Links */}
        <nav className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-lg text-sm font-medium transition-all ${
                  active
                    ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/40 shadow-sm shadow-cyan-950/60'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/40 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-3">
                  <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : 'text-slate-500'}`} />
                  {item.label}
                </span>
                {item.id === 'alerts' && pendingAlerts > 0 && (
                  <span className="px-1.5 py-0.5 text-[10px] font-bold rounded-full bg-red-500/20 text-red-400 border border-red-500/40">
                    {pendingAlerts}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Institution Footer */}
      <div className="p-4 border-t border-slate-800/80 text-[11px] text-slate-400 bg-[#050a14]/60">
        <p className="font-semibold text-slate-300">VVIT &bull; AI &amp; Data Science</p>
        <p className="mt-0.5 text-slate-500">Final Year B.Tech &bull; Batch A9</p>
      </div>
    </aside>
  );
}
