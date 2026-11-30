import React, { useEffect, useState } from 'react';
import { FlaskConical, Trash2, CheckCircle2, Clock, Eye, AlertCircle } from 'lucide-react';
import { experimentsApi } from '../services/api';

export const Experiments: React.FC = () => {
  const [experiments, setExperiments] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedExp, setSelectedExp] = useState<any | null>(null);

  const loadData = async () => {
    try {
      setLoading(true);
      const res = await experimentsApi.list();
      setExperiments(res.data || []);
      if (!selectedExp && res.data && res.data.length > 0) {
        const detail = await experimentsApi.get(res.data[0].id);
        setSelectedExp(detail.data);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleSelect = async (id: number) => {
    try {
      const res = await experimentsApi.get(id);
      setSelectedExp(res.data);
    } catch (err) {
      console.error(err);
    }
  };

  const handleDelete = async (id: number) => {
    if (!confirm('Delete this experiment record?')) return;
    try {
      await experimentsApi.delete(id);
      if (selectedExp?.id === id) setSelectedExp(null);
      await loadData();
    } catch (err) {
      alert('Failed to delete experiment');
    }
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-ink-900 tracking-tight">Experiment Tracking</h1>
        <p className="text-xs text-ink-400 mt-1">
          Complete log of all downstream model evaluations across conditions, seeds, and hyperparameters.
        </p>
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Table of experiments */}
        <div className="lg:col-span-8 bg-white rounded-xl border border-ink-100 shadow-sm p-6 space-y-4">
          <h3 className="font-bold text-sm text-ink-800">Completed & Running Trials</h3>

          {loading ? (
            <div className="text-xs text-ink-400 py-6 text-center">Loading experiments...</div>
          ) : experiments.length === 0 ? (
            <div className="text-center py-12 text-xs text-ink-400">
              No experiments run yet. Go to Evaluation Studio to launch your first trial.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-cream-50 text-ink-400 uppercase tracking-wider">
                  <tr>
                    <th className="p-3 font-semibold">Name</th>
                    <th className="p-3 font-semibold">Condition</th>
                    <th className="p-3 font-semibold">Model</th>
                    <th className="p-3 font-semibold">Accuracy</th>
                    <th className="p-3 font-semibold">Macro F1</th>
                    <th className="p-3 font-semibold">Status</th>
                    <th className="p-3 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-ink-100">
                  {experiments.map((e) => (
                    <tr
                      key={e.id}
                      onClick={() => handleSelect(e.id)}
                      className={`cursor-pointer transition ${
                        selectedExp?.id === e.id ? 'bg-lime-50/60 font-medium' : 'hover:bg-cream-50/50'
                      }`}
                    >
                      <td className="p-3 font-bold text-ink-800">{e.name}</td>
                      <td className="p-3 text-[11px] font-mono text-ink-600">{e.condition}</td>
                      <td className="p-3 uppercase text-[11px] font-semibold">{e.classifier}</td>
                      <td className="p-3 font-mono font-bold text-ink-800">
                        {e.accuracy ? `${(e.accuracy * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="p-3 font-mono text-ink-600">
                        {e.f1_macro ? `${(e.f1_macro * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="p-3">
                        <span
                          className={`text-[10px] px-2 py-0.5 rounded font-semibold uppercase ${
                            e.status === 'done'
                              ? 'bg-lime-100 text-lime-800'
                              : 'bg-yellow-100 text-yellow-800'
                          }`}
                        >
                          {e.status}
                        </span>
                      </td>
                      <td className="p-3 text-right">
                        <button
                          onClick={(evt) => {
                            evt.stopPropagation();
                            handleDelete(e.id);
                          }}
                          className="p-1 text-ink-300 hover:text-red-500 rounded"
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Selected Experiment Inspector */}
        <div className="lg:col-span-4 bg-white rounded-xl border border-ink-100 shadow-sm p-6 space-y-4">
          <h3 className="font-bold text-sm text-ink-800">Experiment Details</h3>

          {selectedExp ? (
            <div className="space-y-4">
              <div>
                <span className="text-[10px] uppercase font-bold px-2 py-0.5 rounded bg-ink-100 text-ink-600">
                  {selectedExp.classifier}
                </span>
                <h4 className="text-base font-bold text-ink-900 mt-2">{selectedExp.name}</h4>
                <div className="text-[11px] text-ink-400 mt-0.5 font-mono">
                  Condition: {selectedExp.condition}
                </div>
              </div>

              {selectedExp.results ? (
                <div className="space-y-3 pt-3 border-t border-ink-100">
                  <div className="grid grid-cols-2 gap-3">
                    <div className="p-3 bg-cream-50 rounded-lg text-center">
                      <div className="text-xl font-bold text-ink-800">
                        {(selectedExp.results.accuracy * 100).toFixed(1)}%
                      </div>
                      <div className="text-[10px] text-ink-400 uppercase font-semibold">Accuracy</div>
                    </div>
                    <div className="p-3 bg-cream-50 rounded-lg text-center">
                      <div className="text-xl font-bold text-ink-800">
                        {(selectedExp.results.f1_macro * 100).toFixed(1)}%
                      </div>
                      <div className="text-[10px] text-ink-400 uppercase font-semibold">Macro F1</div>
                    </div>
                  </div>

                  <div className="text-xs text-ink-600 space-y-1 pt-2">
                    <div className="flex justify-between">
                      <span className="text-ink-400">Training Samples:</span>
                      <span className="font-mono font-semibold">{selectedExp.results.train_samples}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-ink-400">Held-out Test Samples:</span>
                      <span className="font-mono font-semibold">{selectedExp.results.test_samples}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-ink-400">Random Seed:</span>
                      <span className="font-mono font-semibold">{selectedExp.random_seed}</span>
                    </div>
                  </div>

                  {/* Confusion Matrix Table */}
                  {selectedExp.results.confusion_matrix && (
                    <div className="pt-3 border-t border-ink-100">
                      <div className="text-[11px] font-semibold text-ink-600 mb-2">
                        Confusion Matrix
                      </div>
                      <div className="overflow-x-auto">
                        <table className="text-[10px] font-mono border-collapse w-full text-center">
                          <tbody>
                            {selectedExp.results.confusion_matrix.map((row: number[], rIdx: number) => (
                              <tr key={rIdx}>
                                {row.map((val: number, cIdx: number) => (
                                  <td
                                    key={cIdx}
                                    className={`p-1.5 border border-ink-200 ${
                                      rIdx === cIdx ? 'bg-lime-100 font-bold text-lime-900' : 'bg-white'
                                    }`}
                                  >
                                    {val}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="text-xs text-ink-400 py-6 text-center">
                  No evaluation metrics available for this trial.
                </div>
              )}
            </div>
          ) : (
            <div className="text-center py-12 text-xs text-ink-400">
              Select an experiment to view metrics and confusion matrix.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

