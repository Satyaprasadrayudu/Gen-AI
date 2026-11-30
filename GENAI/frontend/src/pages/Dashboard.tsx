import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Database,
  Scan,
  Sparkles,
  BarChart3,
  ArrowRight,
  Clock,
  CheckCircle2,
  AlertCircle,
  Plus,
} from 'lucide-react';
import { datasetsApi, cvaeApi, evaluationApi } from '../services/api';

export const Dashboard: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [experiments, setExperiments] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function loadData() {
      try {
        const [dsRes, runsRes, expRes] = await Promise.allSettled([
          datasetsApi.list(),
          cvaeApi.listRuns(),
          evaluationApi.listExperiments(),
        ]);

        if (dsRes.status === 'fulfilled') setDatasets(dsRes.value.data || []);
        if (runsRes.status === 'fulfilled') setRuns(runsRes.value.data || []);
        if (expRes.status === 'fulfilled') setExperiments(expRes.value.data || []);
      } catch (err) {
        console.error('Failed to load dashboard data:', err);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, []);

  const totalVideos = datasets.reduce((acc, d) => acc + (d.video_count || 0), 0);

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h1 className="text-2xl font-bold text-ink-900 tracking-tight">Research Workspace</h1>
          <p className="text-xs text-ink-400 mt-1">
            Overview of uploaded sports motion datasets, trained CVAE models, and evaluation runs.
          </p>
        </div>
        <Link
          to="/datasets"
          className="bg-lime-400 hover:bg-lime-500 text-ink-900 font-semibold px-4 py-2 rounded-xl text-xs flex items-center gap-2 shadow-sm transition"
        >
          <Plus className="w-4 h-4" />
          Create New Dataset
        </Link>
      </div>

      {/* Metrics Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white p-5 rounded-xl border border-ink-100 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-ink-400 uppercase tracking-wider">Datasets</span>
            <Database className="w-5 h-5 text-ink-400" />
          </div>
          <div className="text-3xl font-extrabold text-ink-800 mt-3">{datasets.length}</div>
          <div className="text-[11px] text-ink-400 mt-1">{totalVideos} videos indexed</div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-ink-100 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-ink-400 uppercase tracking-wider">Total Videos</span>
            <Scan className="w-5 h-5 text-lime-600" />
          </div>
          <div className="text-3xl font-extrabold text-ink-800 mt-3">{totalVideos}</div>
          <div className="text-[11px] text-ink-400 mt-1">Ready for pose extraction</div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-ink-100 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-ink-400 uppercase tracking-wider">CVAE Models</span>
            <Sparkles className="w-5 h-5 text-violet-600" />
          </div>
          <div className="text-3xl font-extrabold text-ink-800 mt-3">{runs.length}</div>
          <div className="text-[11px] text-ink-400 mt-1">
            {runs.filter((r) => r.status === 'done').length} trained checkpoints
          </div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-ink-100 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-ink-400 uppercase tracking-wider">Experiments</span>
            <BarChart3 className="w-5 h-5 text-lime-600" />
          </div>
          <div className="text-3xl font-extrabold text-ink-800 mt-3">{experiments.length}</div>
          <div className="text-[11px] text-ink-400 mt-1">Evaluations completed</div>
        </div>
      </div>

      {/* Two Column Layout: Recent Datasets & Recent CVAE Runs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Datasets */}
        <div className="bg-white rounded-xl border border-ink-100 shadow-sm p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-ink-100 pb-4">
            <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
              <Database className="w-4 h-4 text-ink-500" />
              Active Datasets
            </h3>
            <Link to="/datasets" className="text-xs font-semibold text-lime-600 hover:text-lime-700">
              View All →
            </Link>
          </div>

          {loading ? (
            <div className="text-xs text-ink-400 py-6 text-center">Loading datasets...</div>
          ) : datasets.length === 0 ? (
            <div className="text-center py-8">
              <Database className="w-8 h-8 text-ink-200 mx-auto mb-2" />
              <p className="text-xs font-medium text-ink-400">No datasets found</p>
              <Link
                to="/datasets"
                className="mt-3 inline-block text-xs font-semibold text-lime-600 hover:underline"
              >
                Create your first dataset
              </Link>
            </div>
          ) : (
            <div className="divide-y divide-ink-50">
              {datasets.slice(0, 4).map((d) => (
                <div key={d.id} className="py-3 flex items-center justify-between">
                  <div>
                    <div className="font-semibold text-xs text-ink-800">{d.name}</div>
                    <div className="text-[11px] text-ink-400">
                      Sport: {d.sport || 'General'} • {d.video_count || 0} videos
                    </div>
                  </div>
                  <Link
                    to={`/datasets`}
                    className="text-xs text-ink-400 hover:text-ink-700 font-medium"
                  >
                    Open
                  </Link>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* CVAE Training Runs */}
        <div className="bg-white rounded-xl border border-ink-100 shadow-sm p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-ink-100 pb-4">
            <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-violet-600" />
              Recent CVAE Runs
            </h3>
            <Link to="/generation" className="text-xs font-semibold text-violet-600 hover:text-violet-700">
              Studio →
            </Link>
          </div>

          {loading ? (
            <div className="text-xs text-ink-400 py-6 text-center">Loading training runs...</div>
          ) : runs.length === 0 ? (
            <div className="text-center py-8">
              <Sparkles className="w-8 h-8 text-ink-200 mx-auto mb-2" />
              <p className="text-xs font-medium text-ink-400">No CVAE training runs yet</p>
              <Link
                to="/generation"
                className="mt-3 inline-block text-xs font-semibold text-violet-600 hover:underline"
              >
                Train a CVAE model
              </Link>
            </div>
          ) : (
            <div className="divide-y divide-ink-50">
              {runs.slice(0, 4).map((r) => (
                <div key={r.id} className="py-3 flex items-center justify-between">
                  <div>
                    <div className="font-semibold text-xs text-ink-800">{r.name}</div>
                    <div className="text-[11px] text-ink-400">
                      Latent: {r.latent_dim}d • β={r.beta} • Epochs: {r.epochs}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <span
                      className={`text-[10px] px-2 py-0.5 rounded font-semibold uppercase ${
                        r.status === 'done'
                          ? 'bg-lime-100 text-lime-800'
                          : r.status === 'running'
                          ? 'bg-yellow-100 text-yellow-800'
                          : 'bg-ink-100 text-ink-600'
                      }`}
                    >
                      {r.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Recent Evaluations */}
      <div className="bg-white rounded-xl border border-ink-100 shadow-sm p-6 space-y-4">
        <div className="flex items-center justify-between border-b border-ink-100 pb-4">
          <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-lime-600" />
            Downstream Classifier Evaluations
          </h3>
          <Link to="/experiments" className="text-xs font-semibold text-lime-600 hover:text-lime-700">
            All Experiments →
          </Link>
        </div>

        {experiments.length === 0 ? (
          <div className="text-center py-8 text-xs text-ink-400">
            No evaluations run yet. Prepare sequences and run your first controlled 4-way evaluation.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-cream-50 text-ink-400 uppercase tracking-wider">
                <tr>
                  <th className="p-3 font-semibold">Experiment</th>
                  <th className="p-3 font-semibold">Condition</th>
                  <th className="p-3 font-semibold">Classifier</th>
                  <th className="p-3 font-semibold">Accuracy</th>
                  <th className="p-3 font-semibold">Macro F1</th>
                  <th className="p-3 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-ink-100">
                {experiments.slice(0, 5).map((e) => (
                  <tr key={e.id} className="hover:bg-cream-50/50">
                    <td className="p-3 font-semibold text-ink-800">{e.name}</td>
                    <td className="p-3 text-ink-600 font-mono text-[11px]">{e.condition}</td>
                    <td className="p-3 uppercase text-[11px] font-semibold">{e.classifier}</td>
                    <td className="p-3 font-mono font-bold text-ink-800">
                      {e.accuracy ? `${(e.accuracy * 100).toFixed(1)}%` : '—'}
                    </td>
                    <td className="p-3 font-mono text-ink-600">
                      {e.f1_macro ? (e.f1_macro * 100).toFixed(1) + '%' : '—'}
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
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};

