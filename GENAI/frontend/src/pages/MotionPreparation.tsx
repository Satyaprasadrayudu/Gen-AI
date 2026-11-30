import React, { useEffect, useState } from 'react';
import { Layers, Play, CheckCircle2, AlertCircle, BarChart2 } from 'lucide-react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import { datasetsApi, motionApi } from '../services/api';

export const MotionPreparation: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);

  // Configuration
  const [seqLen, setSeqLen] = useState(30);
  const [step, setStep] = useState(15);
  const [features, setFeatures] = useState<string[]>(['x', 'y', 'z']);
  const [normalize, setNormalize] = useState(true);

  // State
  const [preparing, setPreparing] = useState(false);
  const [result, setResult] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    datasetsApi.list().then((res) => {
      setDatasets(res.data || []);
      if (res.data && res.data.length > 0) {
        setSelectedDatasetId(res.data[0].id);
      }
    });
  }, []);

  useEffect(() => {
    if (selectedDatasetId) {
      motionApi
        .getSequences(selectedDatasetId)
        .then((res) => setResult(res.data))
        .catch(() => setResult(null));
    }
  }, [selectedDatasetId]);

  const handleToggleFeature = (f: string) => {
    if (features.includes(f)) {
      if (features.length > 1) setFeatures(features.filter((item) => item !== f));
    } else {
      setFeatures([...features, f]);
    }
  };

  const handlePrepare = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDatasetId) return;

    try {
      setPreparing(true);
      setError(null);
      const res = await motionApi.prepare({
        dataset_id: selectedDatasetId,
        sequence_length: seqLen,
        step,
        features,
        normalize,
      });
      setResult(res.data);
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Motion sequence preparation failed');
    } finally {
      setPreparing(false);
    }
  };

  const chartData =
    result?.class_distribution
      ? Object.entries(result.class_distribution).map(([label, count]) => ({
          label,
          count,
        }))
      : [];

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h1 className="text-2xl font-bold text-ink-900 tracking-tight">
            Motion Sequence Preparation
          </h1>
          <p className="text-xs text-ink-400 mt-1">
            Window extracted landmarks into fixed-length temporal sequences with hip-centric normalization.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label className="text-xs font-semibold text-ink-500">Dataset:</label>
          <select
            value={selectedDatasetId || ''}
            onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
            className="text-xs p-2 rounded-lg border border-ink-200 bg-white"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="p-4 bg-red-50 border border-red-200 text-red-700 text-xs rounded-xl flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Grid: Form on Left, Results on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Configuration Form */}
        <div className="lg:col-span-5 bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
          <h3 className="font-bold text-sm text-ink-800">Sequence Windowing Parameters</h3>

          <form onSubmit={handlePrepare} className="space-y-4">
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-xs font-semibold text-ink-600 mb-1">
                  Sequence Length (T frames)
                </label>
                <input
                  type="number"
                  min={10}
                  max={120}
                  value={seqLen}
                  onChange={(e) => setSeqLen(Number(e.target.value))}
                  className="w-full text-xs p-2.5 rounded-lg border border-ink-200"
                />
              </div>

              <div>
                <label className="block text-xs font-semibold text-ink-600 mb-1">
                  Stride / Step (overlap)
                </label>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={step}
                  onChange={(e) => setStep(Number(e.target.value))}
                  className="w-full text-xs p-2.5 rounded-lg border border-ink-200"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink-600 mb-2">
                Features per Joint
              </label>
              <div className="flex gap-4">
                {['x', 'y', 'z', 'visibility'].map((f) => (
                  <label key={f} className="flex items-center gap-2 text-xs text-ink-700 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={features.includes(f)}
                      onChange={() => handleToggleFeature(f)}
                      className="rounded border-ink-300 text-lime-500 focus:ring-lime-400"
                    />
                    <span className="capitalize">{f}</span>
                  </label>
                ))}
              </div>
            </div>

            <div className="pt-2">
              <label className="flex items-center gap-2 text-xs text-ink-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={normalize}
                  onChange={(e) => setNormalize(e.target.checked)}
                  className="rounded border-ink-300 text-lime-500 focus:ring-lime-400"
                />
                <span className="font-semibold">
                  Enable Hip-Centric & Torso-Length Normalization
                </span>
              </label>
              <p className="text-[11px] text-ink-400 mt-1 pl-6">
                Centers hip midpoint at (0,0) and scales by torso length to ensure scale invariance across athletes.
              </p>
            </div>

            <button
              type="submit"
              disabled={preparing}
              className="w-full bg-ink-800 hover:bg-ink-900 text-white font-semibold py-2.5 rounded-lg text-xs shadow-sm transition flex items-center justify-center gap-2 mt-4"
            >
              <Layers className="w-4 h-4 text-lime-400" />
              {preparing ? 'Extracting & Windowing...' : 'Prepare Motion Sequences'}
            </button>
          </form>
        </div>

        {/* Results & Class Distribution */}
        <div className="lg:col-span-7 space-y-6">
          <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
            <h3 className="font-bold text-sm text-ink-800 flex items-center justify-between">
              <span>Prepared Dataset Summary</span>
              {result && (
                <span className="text-[10px] px-2 py-0.5 rounded bg-lime-100 text-lime-800 font-semibold uppercase">
                  Ready for CVAE
                </span>
              )}
            </h3>

            {result ? (
              <div className="space-y-6">
                <div className="grid grid-cols-3 gap-4">
                  <div className="p-4 bg-cream-50 rounded-lg border border-ink-100 text-center">
                    <div className="text-2xl font-bold text-ink-800">{result.n_sequences}</div>
                    <div className="text-[11px] text-ink-400 mt-0.5">Total Sequences</div>
                  </div>
                  <div className="p-4 bg-cream-50 rounded-lg border border-ink-100 text-center">
                    <div className="text-2xl font-bold text-ink-800">{result.sequence_length}</div>
                    <div className="text-[11px] text-ink-400 mt-0.5">Frames per Window</div>
                  </div>
                  <div className="p-4 bg-cream-50 rounded-lg border border-ink-100 text-center">
                    <div className="text-2xl font-bold text-ink-800">{result.n_classes}</div>
                    <div className="text-[11px] text-ink-400 mt-0.5">Activity Classes</div>
                  </div>
                </div>

                {/* Class Distribution Chart */}
                {chartData.length > 0 && (
                  <div>
                    <h4 className="text-xs font-semibold text-ink-600 mb-3">
                      Sequence Distribution by Movement Class
                    </h4>
                    <div className="h-44 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={chartData}>
                          <XAxis dataKey="label" stroke="#8E96AA" fontSize={11} />
                          <YAxis stroke="#8E96AA" fontSize={11} />
                          <Tooltip />
                          <Bar dataKey="count" fill="#8BC34A" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="text-center py-12 text-xs text-ink-400">
                No prepared sequences found. Click "Prepare Motion Sequences" to extract fixed-length windows.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

