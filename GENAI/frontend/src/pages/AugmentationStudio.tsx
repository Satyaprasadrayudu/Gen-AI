import React, { useEffect, useState } from 'react';
import { Shuffle, CheckCircle2, Play, AlertCircle } from 'lucide-react';
import { datasetsApi, augmentationApi } from '../services/api';

export const AugmentationStudio: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);
  const [methods, setMethods] = useState<any[]>([]);
  const [selectedMethods, setSelectedMethods] = useState<Record<string, boolean>>({
    translate: true,
    scale: true,
    rotate_2d: true,
    add_landmark_noise: true,
    temporal_speed: true,
  });
  const [multiplier, setMultiplier] = useState(1);
  const [applying, setApplying] = useState(false);
  const [result, setResult] = useState<any | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    datasetsApi.list().then((res) => {
      setDatasets(res.data || []);
      if (res.data && res.data.length > 0) {
        setSelectedDatasetId(res.data[0].id);
      }
    });

    augmentationApi.getMethods().then((res) => {
      setMethods(res.data || []);
    });
  }, []);

  const handleToggle = (name: string) => {
    setSelectedMethods((prev) => ({ ...prev, [name]: !prev[name] }));
  };

  const handleApply = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDatasetId) return;

    try {
      setApplying(true);
      setError(null);
      const activeConfig: Record<string, any> = {};
      for (const [name, enabled] of Object.entries(selectedMethods)) {
        if (enabled) {
          activeConfig[name] = {};
        }
      }

      const res = await augmentationApi.apply({
        dataset_id: selectedDatasetId,
        config: activeConfig,
        multiplier,
      });
      setResult(res.data);
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Augmentation application failed');
    } finally {
      setApplying(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h1 className="text-2xl font-bold text-ink-900 tracking-tight">Traditional Augmentation Studio</h1>
          <p className="text-xs text-ink-400 mt-1">
            Apply coordinate and temporal transformations as a scientific baseline comparison against CVAE generation.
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

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Method Selection */}
        <div className="lg:col-span-8 bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
          <h3 className="font-bold text-sm text-ink-800">Select Transformation Techniques</h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {methods.map((m) => (
              <div
                key={m.name}
                onClick={() => handleToggle(m.name)}
                className={`p-3.5 rounded-xl border cursor-pointer transition flex items-start gap-3 ${
                  selectedMethods[m.name]
                    ? 'bg-lime-50/50 border-lime-400 ring-1 ring-lime-400'
                    : 'bg-cream-50/50 border-ink-100 hover:border-ink-200'
                }`}
              >
                <input
                  type="checkbox"
                  checked={!!selectedMethods[m.name]}
                  onChange={() => {}}
                  className="mt-0.5 rounded border-ink-300 text-lime-500 focus:ring-lime-400"
                />
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <span className="font-bold text-xs text-ink-800">{m.name}</span>
                    <span className="text-[9px] uppercase px-1.5 py-0.2 rounded bg-ink-100 text-ink-600 font-semibold">
                      {m.category}
                    </span>
                  </div>
                  <p className="text-[11px] text-ink-400 leading-snug">{m.description}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Execution Card */}
        <div className="lg:col-span-4 bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
          <h3 className="font-bold text-sm text-ink-800">Run Baseline Pipeline</h3>

          <form onSubmit={handleApply} className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-ink-600 mb-1">
                Augmentation Multiplier
              </label>
              <input
                type="number"
                min={1}
                max={5}
                value={multiplier}
                onChange={(e) => setMultiplier(Number(e.target.value))}
                className="w-full text-xs p-2.5 rounded-lg border border-ink-200"
              />
              <span className="text-[11px] text-ink-400 mt-1 block">
                {multiplier}x additional copies generated per original training sample.
              </span>
            </div>

            <div className="p-3 bg-cream-50 rounded-lg border border-ink-100 text-[11px] text-ink-500">
              <span className="font-semibold block text-ink-700 mb-0.5">Leakage Guard Active</span>
              Augmentations are applied exclusively to the training split. Held-out test sequences remain
              untouched.
            </div>

            <button
              type="submit"
              disabled={applying}
              className="w-full bg-ink-800 hover:bg-ink-900 text-white font-semibold py-2.5 rounded-lg text-xs shadow-sm transition flex items-center justify-center gap-2"
            >
              <Shuffle className="w-4 h-4 text-lime-400" />
              {applying ? 'Applying Transforms...' : 'Apply Baseline Augmentation'}
            </button>
          </form>

          {result && (
            <div className="pt-4 border-t border-ink-100 space-y-2">
              <div className="text-xs font-bold text-lime-700 flex items-center gap-1.5">
                <CheckCircle2 className="w-4 h-4" />
                Baseline Dataset Prepared
              </div>
              <div className="text-[11px] text-ink-500 space-y-1">
                <div>Original training samples: {result.original_train_count}</div>
                <div>Total augmented training samples: {result.total_augmented_train_count}</div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

