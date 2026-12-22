import React, { useCallback, useEffect, useState } from 'react';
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
import { CheckCircle, Cpu, Loader2, Play } from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { api } from '../services/api';
import { useWebSocket } from '../hooks/useWebSocket';

export default function ModelTrainingPage() {
  const [baseModel, setBaseModel] = useState('yolo11n.pt');
  const [epochs, setEpochs] = useState(50);
  const [imgsz, setImgsz] = useState(640);
  const [batchSize, setBatchSize] = useState('auto');
  const [optimizer, setOptimizer] = useState('AdamW');
  const [patience, setPatience] = useState(10);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState('');

  const loadStatus = useCallback(async () => {
    try {
      const res = await api.getTrainingStatus();
      setStatus(res);
      setError('');
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    loadStatus();
    const timer = setInterval(loadStatus, 4000);
    return () => clearInterval(timer);
  }, [loadStatus]);

  useWebSocket(
    '/ws/training',
    useCallback(() => {
      loadStatus();
    }, [loadStatus]),
    true
  );

  const handleStart = async () => {
    setError('');
    try {
      await api.startTraining({
        base_model: baseModel,
        epochs: Number(epochs),
        imgsz: Number(imgsz),
        batch_size: batchSize === 'auto' ? 'auto' : Number(batchSize),
        optimizer,
        patience: Number(patience),
      });
      await loadStatus();
    } catch (err) {
      setError(err.message);
    }
  };

  const handleSelectCheckpoint = async (name) => {
    try {
      await api.selectCheckpoint(name);
      await loadStatus();
    } catch (err) {
      setError(err.message);
    }
  };

  const isRunning = Boolean(status?.is_running);
  const latest = status?.latest_run;
  const history = latest?.history || [];
  const checkpoints = status?.checkpoints || [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white tracking-tight">YOLO11 Custom Model Training</h2>
        <p className="text-sm text-slate-400">
          Transfer learning on the custom 6-class surveillance dataset (person, car, motorcycle, truck, bus, bicycle).
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-4 py-3 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* Training Config Form */}
      <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-4 items-end">
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Base Model</label>
          <select
            value={baseModel}
            onChange={(e) => setBaseModel(e.target.value)}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          >
            <option value="yolo11n.pt">YOLO11n (Fast)</option>
            <option value="yolo11s.pt">YOLO11s (Higher Accuracy)</option>
            <option value="best.pt">models/best.pt (Resume/Fine-tune)</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Epochs</label>
          <input
            type="number"
            min={1}
            max={300}
            value={epochs}
            onChange={(e) => setEpochs(e.target.value)}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Image Size</label>
          <select
            value={imgsz}
            onChange={(e) => setImgsz(e.target.value)}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          >
            <option value={416}>416</option>
            <option value={640}>640</option>
            <option value={800}>800</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Batch Size</label>
          <select
            value={batchSize}
            onChange={(e) => setBatchSize(e.target.value)}
            className="w-full rounded-lg bg-[#050a14] border border-slate-700 px-3 py-2 text-sm text-slate-100"
          >
            <option value="auto">Auto (Hardware)</option>
            <option value="4">4</option>
            <option value="8">8</option>
            <option value="16">16</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-400 mb-1">Optimizer &amp; Patience</label>
          <div className="flex gap-2">
            <select
              value={optimizer}
              onChange={(e) => setOptimizer(e.target.value)}
              className="flex-1 rounded-lg bg-[#050a14] border border-slate-700 px-2 py-2 text-sm text-slate-100"
            >
              <option value="AdamW">AdamW</option>
              <option value="SGD">SGD</option>
              <option value="auto">Auto</option>
            </select>
            <input
              type="number"
              min={1}
              max={50}
              value={patience}
              onChange={(e) => setPatience(e.target.value)}
              className="w-16 rounded-lg bg-[#050a14] border border-slate-700 px-2 py-2 text-sm text-slate-100"
            />
          </div>
        </div>

        <button
          type="button"
          disabled={isRunning}
          onClick={handleStart}
          className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-sm transition disabled:opacity-50"
        >
          {isRunning ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
          {isRunning ? 'Training...' : 'Start Training'}
        </button>
      </div>

      {/* Latest Run Progress & Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Training Loss &amp; Validation Metrics</h3>
            {latest && <StatusBadge value={latest.status} />}
          </div>

          {latest ? (
            <>
              <div className="text-xs text-slate-400 flex flex-wrap gap-4">
                <span>Run: <strong className="text-cyan-300">{latest.run_uid}</strong></span>
                <span>Epoch: <strong className="text-white">{latest.current_epoch} / {latest.epochs}</strong></span>
                {latest.metrics?.map50 !== undefined && (
                  <span>mAP@50: <strong className="text-emerald-400">{Number(latest.metrics.map50).toFixed(4)}</strong></span>
                )}
              </div>

              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={history}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="epoch" stroke="#94a3b8" fontSize={11} />
                    <YAxis stroke="#94a3b8" fontSize={11} />
                    <Tooltip contentStyle={{ backgroundColor: '#081124', borderColor: '#1e293b' }} />
                    <Legend />
                    <Line type="monotone" dataKey="train_loss" stroke="#f97316" name="Train Loss" strokeWidth={2} />
                    <Line type="monotone" dataKey="val_loss" stroke="#eab308" name="Val Loss" strokeWidth={2} />
                    <Line type="monotone" dataKey="map50" stroke="#22d3ee" name="mAP@50" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </>
          ) : (
            <p className="text-xs text-slate-500 py-12 text-center">
              No training runs logged yet. Pretrained YOLO11n/YOLO11s models remain active until custom training completes.
            </p>
          )}
        </div>

        {/* Checkpoint Selection */}
        <div className="rounded-xl border border-slate-800 bg-[#091225] p-5 space-y-3">
          <h3 className="text-sm font-semibold text-white flex items-center gap-2">
            <Cpu className="w-4 h-4 text-cyan-400" />
            Available Model Checkpoints
          </h3>
          <div className="space-y-2.5">
            {checkpoints.map((cp) => (
              <div
                key={cp.name}
                className={`rounded-lg border p-3 flex items-center justify-between gap-3 ${
                  cp.active
                    ? 'border-cyan-500/60 bg-cyan-500/10'
                    : 'border-slate-800 bg-[#060d1c]'
                }`}
              >
                <div>
                  <p className="text-xs font-semibold text-white">{cp.name}</p>
                  <p className="text-[11px] text-slate-400">
                    {cp.exists ? `${cp.size_mb} MB` : 'Not yet generated'}
                  </p>
                </div>
                {cp.active ? (
                  <span className="inline-flex items-center gap-1 text-xs font-semibold text-cyan-300">
                    <CheckCircle className="w-3.5 h-3.5" />
                    Active
                  </span>
                ) : (
                  <button
                    type="button"
                    disabled={!cp.exists}
                    onClick={() => handleSelectCheckpoint(cp.name)}
                    className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 disabled:opacity-40"
                  >
                    Activate
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
