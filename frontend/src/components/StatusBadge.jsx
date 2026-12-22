import React from 'react';

const STYLE_MAP = {
  NORMAL: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40',
  PROXIMITY: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/40',
  LOITERING: 'bg-orange-500/15 text-orange-400 border-orange-500/40',
  INTERACTION_REVIEW: 'bg-red-500/15 text-red-400 border-red-500/40',
  ALERT: 'bg-red-600/20 text-red-300 border-red-500/50',
  RESOLVED: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
  GREEN: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40',
  YELLOW: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/40',
  ORANGE: 'bg-orange-500/15 text-orange-400 border-orange-500/40',
  RED: 'bg-red-600/20 text-red-300 border-red-500/50',
  ENTERING: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
  STOPPING: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  PARKED: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40',
  OCCUPIED: 'bg-sky-500/15 text-sky-300 border-sky-500/40',
  INTERACTION: 'bg-orange-500/15 text-orange-300 border-orange-500/40',
  DEPARTING: 'bg-purple-500/15 text-purple-300 border-purple-500/40',
  LOST: 'bg-slate-600/20 text-slate-400 border-slate-600/50',
  ASSOCIATED_VEHICLE_PARKED: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  PERSON_SEPARATED: 'bg-sky-500/15 text-sky-300 border-sky-500/40',
  APPROACHING_OTHER_VEHICLE: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/40',
  OTHER_VEHICLE_PROXIMITY: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/40',
  PHYSICAL_INTERACTION: 'bg-orange-500/15 text-orange-300 border-orange-500/40',
  POSSIBLE_START_ATTEMPT: 'bg-red-500/20 text-red-300 border-red-500/50',
  VEHICLE_MOVEMENT_DETECTED: 'bg-red-600/25 text-red-200 border-red-500/60',
  HIGH_PRIORITY_REVIEW: 'bg-red-600/25 text-red-200 border-red-500/60',
  OBSERVED_ARRIVAL: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  PEDESTRIAN_NO_VEHICLE: 'bg-slate-600/20 text-slate-300 border-slate-600/50',
  UNCERTAIN: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  UNAVAILABLE: 'bg-slate-700/30 text-slate-400 border-slate-600/50',
  LIVE: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40',
  CONNECTING: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
  RECONNECTING: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  PAUSED: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/40',
  OFFLINE: 'bg-slate-600/20 text-slate-300 border-slate-600/50',
  STOPPED: 'bg-slate-600/20 text-slate-300 border-slate-600/50',
  ERROR: 'bg-red-500/20 text-red-400 border-red-500/50',
  STATIONARY: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
  MOVING: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
  LOW: 'bg-yellow-500/15 text-yellow-300 border-yellow-500/40',
  MEDIUM: 'bg-orange-500/15 text-orange-400 border-orange-500/40',
  HIGH: 'bg-red-500/20 text-red-400 border-red-500/50',
  PENDING_REVIEW: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  CONFIRMED_SUSPICIOUS: 'bg-red-500/20 text-red-300 border-red-500/50',
  DISMISSED_FALSE_ALARM: 'bg-slate-600/20 text-slate-300 border-slate-600/50',
  COMPLETED: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40',
  PROCESSING: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
  QUEUED: 'bg-slate-600/20 text-slate-300 border-slate-600/50',
  CANCELLED: 'bg-slate-600/20 text-slate-400 border-slate-600/50',
  RUNNING: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40',
  FAILED: 'bg-red-500/20 text-red-400 border-red-500/50',
  APPROVED: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/40',
  PENDING: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
  REJECTED: 'bg-red-500/15 text-red-400 border-red-500/50',
};

export default function StatusBadge({ value }) {
  const key = String(value || '').toUpperCase();
  const cls = STYLE_MAP[key] || 'bg-slate-700/30 text-slate-300 border-slate-600/40';
  return (
    <span className={`inline-flex items-center px-2 py-0.5 rounded-md text-[11px] font-semibold border ${cls}`}>
      {String(value || 'UNKNOWN').replace(/_/g, ' ')}
    </span>
  );
}
