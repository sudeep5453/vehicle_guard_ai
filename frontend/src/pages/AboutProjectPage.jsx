import React from 'react';
import { Cpu, GraduationCap, Layers, ShieldCheck } from 'lucide-react';

export default function AboutProjectPage() {
  return (
    <div className="space-y-6 max-w-5xl">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">About VEHICLE GUARD AI</h2>
        <p className="text-sm text-slate-400">
          Final-Year B.Tech Capstone Project &bull; Real-Time Vehicle Theft and Vandalism Detection Using Computer Vision
        </p>
      </div>

      {/* Institution Banner */}
      <div className="rounded-xl border border-cyan-500/30 bg-gradient-to-br from-[#0a1936] to-[#071022] p-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div className="flex items-start gap-4">
          <div className="p-3 rounded-xl bg-cyan-500/15 border border-cyan-500/40 text-cyan-400">
            <GraduationCap className="w-7 h-7" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white">Vasireddy Venkatadri Institute of Technology (VVIT)</h3>
            <p className="text-sm text-cyan-300 font-medium">Department of Artificial Intelligence and Data Science</p>
            <p className="text-xs text-slate-400 mt-1">Batch: A9 &bull; Academic Capstone Project</p>
          </div>
        </div>
      </div>

      {/* Abstract & Architecture */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-3">
          <h4 className="text-sm font-semibold text-white flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-cyan-400" />
            Project Abstract &amp; Problem Statement
          </h4>
          <p className="text-xs text-slate-300 leading-relaxed">
            Conventional CCTV parking surveillance relies heavily on passive recording or simplistic 2D pixel distance heuristics, causing high false-alarm rates when distant pedestrians visually overlap foreground vehicles due to perspective projection.
          </p>
          <p className="text-xs text-slate-300 leading-relaxed">
            VEHICLE GUARD AI combines YOLO11 object detection, ByteTrack multi-object tracking (with StrongSORT-inspired appearance association and OC-SORT-inspired observation-centric recovery), adaptive perspective scaling, Intel DPT-Large monocular relative depth verification, and a real-time temporal state machine to flag prolonged loitering and review-worthy vehicle interactions while preserving human oversight.
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-3">
          <h4 className="text-sm font-semibold text-white flex items-center gap-2">
            <Layers className="w-4 h-4 text-cyan-400" />
            Three Spatial Analysis Strategies
          </h4>
          <ul className="text-xs text-slate-300 space-y-2 list-disc list-inside">
            <li>
              <strong className="text-white">Method A (Fixed 2D Euclidean):</strong> Baseline ground-contact pixel threshold. Fast, but sensitive to camera perspective distortion.
            </li>
            <li>
              <strong className="text-white">Method B (Adaptive Perspective):</strong> Dynamically scales proximity thresholds using object geometry, vertical ground-plane alignment, and optional homography calibration.
            </li>
            <li>
              <strong className="text-white">Method C (3D Depth Verification):</strong> Uses Intel/dpt-large monocular relative depth maps with frame-interval caching to verify person-vehicle depth consistency and suppress cross-plane false alarms.
            </li>
          </ul>
        </div>
      </div>

      {/* Technology Stack & Limitations */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-3">
          <h4 className="text-sm font-semibold text-white flex items-center gap-2">
            <Cpu className="w-4 h-4 text-cyan-400" />
            Core Technology Stack
          </h4>
          <div className="grid grid-cols-2 gap-2 text-xs text-slate-300">
            <div className="p-2 rounded bg-[#050a14] border border-slate-800">Ultralytics YOLO11n / 11s</div>
            <div className="p-2 rounded bg-[#050a14] border border-slate-800">ByteTrack + Strong/OC-SORT</div>
            <div className="p-2 rounded bg-[#050a14] border border-slate-800">Intel/dpt-large (HF)</div>
            <div className="p-2 rounded bg-[#050a14] border border-slate-800">FastAPI + WebSockets</div>
            <div className="p-2 rounded bg-[#050a14] border border-slate-800">SQLite + SQLAlchemy</div>
            <div className="p-2 rounded bg-[#050a14] border border-slate-800">React + Vite + Tailwind</div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-3">
          <h4 className="text-sm font-semibold text-white">Ethical Scope &amp; Technical Limitations</h4>
          <ul className="text-xs text-slate-300 space-y-1.5 list-disc list-inside">
            <li>Red alerts flag review-worthy behavioral proximity/loitering, never proof of criminal intent or ownership.</li>
            <li>The system never infers authorization, identity, or criminal intent from personal appearance.</li>
            <li>Monocular DPT-Large estimates affine-invariant relative depth, not metric meters without camera calibration.</li>
            <li>Heavy occlusion, extreme low light, and uncalibrated wide-angle fisheye lenses can degrade depth and detection accuracy.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
