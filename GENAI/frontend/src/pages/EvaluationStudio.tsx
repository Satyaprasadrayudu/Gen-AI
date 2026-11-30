import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  Play,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  Layers,
  Award,
  HelpCircle,
  Activity,
  FileText,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
  CartesianGrid,
} from 'recharts';
import { datasetsApi, cvaeApi, evaluationApi, jobsApi } from '../services/api';

const CONDITIONS = [
  { id: 'original', label: 'Condition 1: Original Data Only (Baseline)' },
  { id: 'original+traditional', label: 'Condition 2: Original + Traditional Augmentation' },
  { id: 'original+cvae', label: 'Condition 3: Original + CVAE Generated' },
  { id: 'original+traditional+cvae', label: 'Condition 4: Original + Traditional + CVAE' },
];

export const EvaluationStudio: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);
  const [cvaeRuns, setCvaeRuns] = useState<any[]>([]);

  // Experiment Form
  const [expName, setExpName] = useState('exp_condition_comparison');
  const [condition, setCondition] = useState('original');
  const [classifier, setClassifier] = useState('random_forest');
  const [selectedCvaeRunId, setSelectedCvaeRunId] = useState<number | null>(null);

  // Job & Results
  const [evalJobId, setEvalJobId] = useState<string | null>(null);
  const [jobProgress, setJobProgress] = useState(0);
  const [jobMessage, setJobMessage] = useState('');
  const [recentExperiments, setRecentExperiments] = useState<any[]>([]);
  const [selectedExpDetail, setSelectedExpDetail] = useState<any | null>(null);
  const [loadingExp, setLoadingExp] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const loadExperiments = async (datasetId?: number) => {
    try {
      setLoadingExp(true);
      const res = await evaluationApi.listExperiments(datasetId || selectedDatasetId || undefined);
      const exps = res.data || [];
      setRecentExperiments(exps);
      if (exps.length > 0) {
        // Auto-select first done experiment, or first experiment
        const firstDone = exps.find((e: any) => e.status === 'done') || exps[0];
        const detailRes = await evaluationApi.getExperiment(firstDone.id);
        setSelectedExpDetail(detailRes.data);
      } else {
        setSelectedExpDetail(null);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingExp(false);
    }
  };

  useEffect(() => {
    datasetsApi.list().then((res) => {
      const dList = res.data || [];
      setDatasets(dList);
      if (dList.length > 0) {
        setSelectedDatasetId(dList[0].id);
      }
    });
  }, []);

  useEffect(() => {
    if (selectedDatasetId) {
      cvaeApi.listRuns(selectedDatasetId).then((res) => {
        const doneRuns = (res.data || []).filter((r: any) => r.status === 'done');
        setCvaeRuns(doneRuns);
        if (doneRuns.length > 0) {
          setSelectedCvaeRunId(doneRuns[0].id);
        } else {
          setSelectedCvaeRunId(null);
        }
      });
      loadExperiments(selectedDatasetId);
    }
  }, [selectedDatasetId]);

  // Poll evaluation job
  useEffect(() => {
    if (!evalJobId) return;
    const interval = setInterval(async () => {
      try {
        const res = await jobsApi.get(evalJobId);
        const job = res.data;
        setJobProgress(job.progress || 0);
        setJobMessage(job.message || 'Evaluating...');

        if (job.status === 'done' || job.status === 'failed') {
          clearInterval(interval);
          setEvalJobId(null);
          await loadExperiments();
        }
      } catch (err) {
        console.error(err);
      }
    }, 1500);

    return () => clearInterval(interval);
  }, [evalJobId]);

  const handleSelectExperiment = async (expId: number) => {
    try {
      const detailRes = await evaluationApi.getExperiment(expId);
      setSelectedExpDetail(detailRes.data);
    } catch (err) {
      console.error(err);
    }
  };

  const handleRunEvaluation = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    if (!selectedDatasetId) {
      setFormError('Please select an active dataset.');
      return;
    }

    if (condition.includes('cvae') && !selectedCvaeRunId) {
      setFormError('Condition requires a CVAE model. Please train a model in CVAE Studio first.');
      return;
    }

    try {
      const res = await evaluationApi.run({
        dataset_id: selectedDatasetId,
        name: expName,
        condition,
        classifier,
        cvae_run_id: condition.includes('cvae') ? selectedCvaeRunId || undefined : undefined,
      });
      setEvalJobId(res.data.job_id);
      setJobProgress(0);
      setJobMessage('Setting up untouched test partition...');
    } catch (err: any) {
      const msg = err?.response?.data?.detail || 'Failed to start evaluation experiment';
      setFormError(msg);
    }
  };

  const chartData = recentExperiments
    .filter((e) => e.status === 'done' && e.accuracy != null)
    .map((e) => ({
      name: e.name.length > 18 ? e.name.slice(0, 16) + '...' : e.name,
      accuracy: Number((e.accuracy * 100).toFixed(1)),
      f1: Number((e.f1_macro * 100).toFixed(1)),
      condition: e.condition,
    }));

  const requiresCvae = condition.includes('cvae');
  const canSubmit = !evalJobId && (!requiresCvae || (requiresCvae && selectedCvaeRunId));

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-lime-100 text-lime-800 text-xs font-semibold mb-1">
            <Award className="w-3.5 h-3.5" />
            Downstream ML Robustness & Generalization Benchmark
          </div>
          <h1 className="text-2xl font-bold text-ink-900 tracking-tight">Machine Learning Evaluation Studio</h1>
          <p className="text-xs text-ink-400 mt-1">
            Compare Random Forest and SVM downstream classifiers across four strictly controlled augmentation conditions.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label className="text-xs font-semibold text-ink-500">Active Dataset:</label>
          <select
            value={selectedDatasetId || ''}
            onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
            className="text-xs p-2 rounded-lg border border-ink-200 bg-white shadow-sm focus:outline-none focus:ring-2 focus:ring-lime-400"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.sport_category || 'athletics'})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Progress banner */}
      {evalJobId && (
        <div className="p-4 bg-lime-50 border border-lime-200 rounded-xl space-y-2 animate-pulse shadow-sm">
          <div className="flex justify-between items-center text-xs font-semibold text-lime-900">
            <span className="flex items-center gap-2">
              <Activity className="w-4 h-4 animate-spin text-lime-600" />
              ML Evaluation Active: {jobMessage}
            </span>
            <span>{jobProgress}%</span>
          </div>
          <div className="w-full h-2 bg-lime-200 rounded-full overflow-hidden">
            <div
              className="h-full bg-lime-500 transition-all duration-300"
              style={{ width: `${jobProgress}%` }}
            />
          </div>
        </div>
      )}

      {/* Grid: Form on Left, Results on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Launch Form */}
        <div className="lg:col-span-5 bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
          <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
            <BarChart3 className="w-4 h-4 text-lime-600" />
            Launch Controlled Experiment
          </h3>

          <form onSubmit={handleRunEvaluation} className="space-y-4">
            <div>
              <label className="block text-xs font-semibold text-ink-600 mb-1">Experiment Name</label>
              <input
                type="text"
                required
                value={expName}
                onChange={(e) => setExpName(e.target.value)}
                className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-lime-400"
              />
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink-600 mb-1">Experimental Condition</label>
              <select
                value={condition}
                onChange={(e) => setCondition(e.target.value)}
                className="w-full text-xs p-2.5 rounded-lg border border-ink-200 bg-white focus:outline-none focus:ring-2 focus:ring-lime-400"
              >
                {CONDITIONS.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-ink-600 mb-1">Downstream Classifier</label>
              <select
                value={classifier}
                onChange={(e) => setClassifier(e.target.value)}
                className="w-full text-xs p-2.5 rounded-lg border border-ink-200 bg-white focus:outline-none focus:ring-2 focus:ring-lime-400"
              >
                <option value="random_forest">Random Forest (100 Estimators)</option>
                <option value="svm">Support Vector Machine (RBF Kernel)</option>
              </select>
            </div>

            {requiresCvae && (
              <div>
                <label className="block text-xs font-semibold text-ink-600 mb-1">
                  CVAE Model Checkpoint
                </label>
                {cvaeRuns.length === 0 ? (
                  <div className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 p-2.5 rounded-lg space-y-1">
                    <p className="font-semibold flex items-center gap-1">
                      <AlertCircle className="w-3.5 h-3.5 text-amber-600" />
                      No completed CVAE checkpoints
                    </p>
                    <p className="text-ink-500">
                      Condition 3 and 4 inject synthetic sequences from a trained CVAE. Train a model in CVAE Studio first, or select Condition 1 or 2.
                    </p>
                  </div>
                ) : (
                  <select
                    value={selectedCvaeRunId || ''}
                    onChange={(e) => setSelectedCvaeRunId(Number(e.target.value))}
                    className="w-full text-xs p-2.5 rounded-lg border border-ink-200 bg-white focus:outline-none focus:ring-2 focus:ring-lime-400"
                  >
                    {cvaeRuns.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name} (Run #{r.id} • z={r.latent_dim}, β={r.beta})
                      </option>
                    ))}
                  </select>
                )}
              </div>
            )}

            <div className="p-3 bg-cream-50 rounded-lg border border-ink-100 text-[11px] text-ink-500 space-y-1">
              <span className="font-semibold block text-ink-700">Strict Academic Protocol</span>
              <p>• The identical untouched 20% test partition is held out for all 4 conditions.</p>
              <p>• Preprocessing scalers fit only on training data (no data leakage).</p>
              <p>• Augmentations and CVAE synthetic samples inject into training folds only.</p>
            </div>

            {formError && (
              <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-700 flex items-start gap-2">
                <AlertCircle className="w-4 h-4 shrink-0 text-red-500 mt-0.5" />
                <span>{formError}</span>
              </div>
            )}

            <button
              type="submit"
              disabled={!canSubmit}
              className="w-full bg-lime-400 hover:bg-lime-500 disabled:opacity-50 text-ink-900 font-semibold py-2.5 rounded-lg text-xs shadow-sm transition flex items-center justify-center gap-2"
            >
              <Play className="w-4 h-4 fill-current" />
              {evalJobId ? 'Evaluating Classifier...' : 'Run Evaluation Experiment'}
            </button>
          </form>
        </div>

        {/* Results & Comparative Chart */}
        <div className="lg:col-span-7 space-y-6">
          {/* Comparison Bar Chart */}
          <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
            <div className="flex justify-between items-center">
              <h3 className="font-bold text-sm text-ink-800">Condition Accuracy & F1 Comparison</h3>
              <button
                onClick={() => loadExperiments()}
                className="text-xs text-ink-500 hover:text-ink-800 flex items-center gap-1"
                title="Refresh experiments"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Refresh
              </button>
            </div>

            {chartData.length === 0 ? (
              <div className="text-center py-12 text-xs text-ink-400">
                Run experiments to compare classification accuracy across conditions.
              </div>
            ) : (
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 10, right: 15, left: -10, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F1F3F9" />
                    <XAxis dataKey="name" stroke="#8E96AA" fontSize={11} />
                    <YAxis domain={[0, 100]} stroke="#8E96AA" fontSize={11} unit="%" />
                    <Tooltip formatter={(value: any) => [`${value}%`]} />
                    <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '5px' }} />
                    <Bar dataKey="accuracy" fill="#8BC34A" name="Accuracy (%)" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="f1" fill="#7C3AED" name="Macro F1 (%)" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Selected Experiment Metric Detail */}
          {selectedExpDetail?.results ? (
            <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
                    <FileText className="w-4 h-4 text-violet-600" />
                    Detailed Metrics: {selectedExpDetail.name}
                  </h3>
                  <p className="text-[11px] text-ink-400">
                    Condition: <strong className="text-ink-700">{selectedExpDetail.condition}</strong> • Classifier: <strong className="text-ink-700">{selectedExpDetail.classifier}</strong>
                  </p>
                </div>
                <span className="text-[11px] font-mono uppercase bg-lime-100 text-lime-800 font-semibold px-2.5 py-1 rounded">
                  Status: {selectedExpDetail.status}
                </span>
              </div>

              {/* KPI cards */}
              <div className="grid grid-cols-4 gap-3">
                <div className="p-3 bg-cream-50 rounded-lg text-center border border-ink-100">
                  <div className="text-xl font-extrabold text-ink-800">
                    {(selectedExpDetail.results.accuracy * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] text-ink-400 font-semibold uppercase mt-0.5">Accuracy</div>
                </div>

                <div className="p-3 bg-cream-50 rounded-lg text-center border border-ink-100">
                  <div className="text-xl font-extrabold text-ink-800">
                    {(selectedExpDetail.results.f1_macro * 100).toFixed(1)}%
                  </div>
                  <div className="text-[10px] text-ink-400 font-semibold uppercase mt-0.5">Macro F1</div>
                </div>

                <div className="p-3 bg-cream-50 rounded-lg text-center border border-ink-100">
                  <div className="text-xl font-extrabold text-ink-800">
                    {selectedExpDetail.results.train_samples}
                  </div>
                  <div className="text-[10px] text-ink-400 font-semibold uppercase mt-0.5">Train N</div>
                </div>

                <div className="p-3 bg-cream-50 rounded-lg text-center border border-ink-100">
                  <div className="text-xl font-extrabold text-ink-800">
                    {selectedExpDetail.results.test_samples}
                  </div>
                  <div className="text-[10px] text-ink-400 font-semibold uppercase mt-0.5">Held-out N</div>
                </div>
              </div>

              {/* Per-class breakdown */}
              {selectedExpDetail.results.per_class_metrics && (
                <div className="pt-2 border-t border-ink-100 space-y-2">
                  <h4 className="text-xs font-bold text-ink-700">Per-Class Classification Report</h4>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left">
                      <thead>
                        <tr className="border-b border-ink-100 text-[11px] text-ink-400 uppercase">
                          <th className="py-1.5 font-semibold">Activity Class</th>
                          <th className="py-1.5 font-semibold">Precision</th>
                          <th className="py-1.5 font-semibold">Recall</th>
                          <th className="py-1.5 font-semibold">F1-Score</th>
                          <th className="py-1.5 font-semibold">Support</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-ink-50">
                        {Object.entries(selectedExpDetail.results.per_class_metrics)
                          .filter(([key]) => !['accuracy', 'macro avg', 'weighted avg'].includes(key))
                          .map(([cls, metrics]: [string, any]) => (
                            <tr key={cls}>
                              <td className="py-1.5 font-semibold text-ink-800">{cls}</td>
                              <td className="py-1.5">{(metrics.precision * 100).toFixed(1)}%</td>
                              <td className="py-1.5">{(metrics.recall * 100).toFixed(1)}%</td>
                              <td className="py-1.5 font-semibold text-violet-700">
                                {(metrics['f1-score'] * 100).toFixed(1)}%
                              </td>
                              <td className="py-1.5 text-ink-500">{metrics.support}</td>
                            </tr>
                          ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          ) : selectedExpDetail && selectedExpDetail.status === 'failed' ? (
            <div className="bg-red-50 p-6 rounded-xl border border-red-200 text-xs space-y-2">
              <h4 className="font-bold text-red-900 flex items-center gap-1.5">
                <AlertCircle className="w-4 h-4 text-red-600" />
                Experiment Execution Error: {selectedExpDetail.name}
              </h4>
              <p className="text-red-700 font-mono text-[11px] bg-white/70 p-3 rounded border border-red-100">
                {selectedExpDetail.error_message || 'An error occurred during evaluation.'}
              </p>
            </div>
          ) : null}

          {/* Recent Experiments History Table */}
          {recentExperiments.length > 0 && (
            <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-3">
              <h3 className="font-bold text-sm text-ink-800">Experiment Execution History</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead>
                    <tr className="border-b border-ink-100 text-[11px] text-ink-400 uppercase">
                      <th className="py-2 font-semibold">Name</th>
                      <th className="py-2 font-semibold">Condition</th>
                      <th className="py-2 font-semibold">Model</th>
                      <th className="py-2 font-semibold">Accuracy</th>
                      <th className="py-2 font-semibold">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-ink-50">
                    {recentExperiments.map((exp) => (
                      <tr
                        key={exp.id}
                        onClick={() => handleSelectExperiment(exp.id)}
                        className={`cursor-pointer hover:bg-cream-50 transition ${
                          selectedExpDetail?.id === exp.id ? 'bg-lime-50/60 font-semibold' : ''
                        }`}
                      >
                        <td className="py-2 text-ink-800">{exp.name}</td>
                        <td className="py-2 font-mono text-[11px] text-ink-600">{exp.condition}</td>
                        <td className="py-2 uppercase text-[10px] text-ink-500">{exp.classifier}</td>
                        <td className="py-2">
                          {exp.accuracy != null ? (
                            <span className="font-bold text-lime-700">{(exp.accuracy * 100).toFixed(1)}%</span>
                          ) : (
                            <span className="text-ink-300">—</span>
                          )}
                        </td>
                        <td className="py-2">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase ${
                              exp.status === 'done'
                                ? 'bg-lime-100 text-lime-800'
                                : exp.status === 'failed'
                                ? 'bg-red-100 text-red-800'
                                : 'bg-yellow-100 text-yellow-800 animate-pulse'
                            }`}
                          >
                            {exp.status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
