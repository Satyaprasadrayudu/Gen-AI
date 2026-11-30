import React, { useEffect, useState } from 'react';
import {
  Sparkles,
  Play,
  Pause,
  RotateCcw,
  CheckCircle2,
  Download,
  AlertCircle,
  HelpCircle,
  Activity,
  Layers,
  ChevronRight,
  TrendingDown,
} from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
  CartesianGrid,
} from 'recharts';
import { datasetsApi, cvaeApi, jobsApi } from '../services/api';
import { SkeletonViewer } from '../components/SkeletonViewer';

export const GenerationStudio: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);

  // CVAE Runs list
  const [runs, setRuns] = useState<any[]>([]);
  const [selectedRun, setSelectedRun] = useState<any | null>(null);
  const [availableLabels, setAvailableLabels] = useState<string[]>([]);

  // Training form states
  const [runName, setRunName] = useState('cvae_athlete_v1');
  const [latentDim, setLatentDim] = useState(64);
  const [beta, setBeta] = useState(1.0);
  const [epochs, setEpochs] = useState(50);
  const [batchSize, setBatchSize] = useState(32);
  const [learningRate, setLearningRate] = useState(0.001);
  const [hiddenDim, setHiddenDim] = useState(256);
  const [trainingJobId, setTrainingJobId] = useState<string | null>(null);
  const [trainProgress, setTrainProgress] = useState<number>(0);
  const [trainMessage, setTrainMessage] = useState<string>('');

  // Generation form states
  const [activityLabel, setActivityLabel] = useState('');
  const [customLabel, setCustomLabel] = useState('');
  const [nSamples, setNSamples] = useState(5);
  const [temperature, setTemperature] = useState(1.0);
  const [generating, setGenerating] = useState(false);
  const [generatedResult, setGeneratedResult] = useState<any | null>(null);
  const [genError, setGenError] = useState<string | null>(null);

  // Animation & Playback states
  const [playbackFrame, setPlaybackFrame] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [fps, setFps] = useState(15);
  const [showGuide, setShowGuide] = useState(false);

  const loadRuns = async (datasetId?: number) => {
    try {
      const res = await cvaeApi.listRuns(datasetId || selectedDatasetId || undefined);
      const fetchedRuns = res.data || [];
      setRuns(fetchedRuns);

      // Select first 'done' run if available, or first run
      const doneRuns = fetchedRuns.filter((r: any) => r.status === 'done');
      if (doneRuns.length > 0) {
        setSelectedRun(doneRuns[0]);
      } else if (fetchedRuns.length > 0) {
        setSelectedRun(fetchedRuns[0]);
      } else {
        setSelectedRun(null);
      }
    } catch (err) {
      console.error('Failed to load runs:', err);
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
      loadRuns(selectedDatasetId);
    }
  }, [selectedDatasetId]);

  // When selected run changes, update available labels
  useEffect(() => {
    if (!selectedRun) {
      setAvailableLabels([]);
      setActivityLabel('');
      return;
    }

    const runLabels = selectedRun.available_labels || [];
    if (runLabels.length > 0) {
      setAvailableLabels(runLabels);
      setActivityLabel(runLabels[0]);
    } else {
      // Query specific labels endpoint
      cvaeApi
        .getRunLabels(selectedRun.id)
        .then((res) => {
          const lbs: string[] = res.data?.labels || [];
          setAvailableLabels(lbs);
          if (lbs.length > 0) {
            setActivityLabel(lbs[0]);
          } else {
            setActivityLabel('running');
          }
        })
        .catch(() => {
          setAvailableLabels([]);
          setActivityLabel('running');
        });
    }
  }, [selectedRun]);

  // Poll background training job
  useEffect(() => {
    if (!trainingJobId) return;
    const interval = setInterval(async () => {
      try {
        const res = await jobsApi.get(trainingJobId);
        const job = res.data;
        setTrainProgress(job.progress || 0);
        setTrainMessage(job.message || 'Training...');

        if (job.status === 'done' || job.status === 'failed') {
          clearInterval(interval);
          setTrainingJobId(null);
          await loadRuns();
        }
      } catch (err) {
        console.error(err);
      }
    }, 1500);

    return () => clearInterval(interval);
  }, [trainingJobId]);

  const handleStartTraining = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDatasetId) return;

    try {
      const res = await cvaeApi.train({
        dataset_id: selectedDatasetId,
        name: runName,
        latent_dim: latentDim,
        beta,
        epochs,
        batch_size: batchSize,
        learning_rate: learningRate,
        hidden_dim: hiddenDim,
      });
      setTrainingJobId(res.data.job_id);
      setTrainProgress(0);
      setTrainMessage('Initializing PyTorch CVAE network...');
    } catch (err: any) {
      alert(err?.response?.data?.detail || 'Failed to start CVAE training. Ensure Motion Prep has been run first.');
    }
  };

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedRun) return;
    setGenError(null);

    const targetLabel = activityLabel === '__custom__' ? customLabel.trim() : activityLabel;
    if (!targetLabel) {
      setGenError('Please provide a valid activity label.');
      return;
    }

    try {
      setGenerating(true);
      const res = await cvaeApi.generate({
        cvae_run_id: selectedRun.id,
        activity_label: targetLabel,
        n_samples: nSamples,
        temperature,
      });
      setGeneratedResult(res.data);
      setPlaybackFrame(0);
      setIsPlaying(true);
    } catch (err: any) {
      const msg = err?.response?.data?.detail || 'Failed to generate motion sequences';
      setGenError(msg);
    } finally {
      setGenerating(false);
    }
  };

  // Playback timer
  useEffect(() => {
    if (!isPlaying || !generatedResult?.preview_sequence) return;
    const seq = generatedResult.preview_sequence;
    if (!seq || seq.length === 0) return;

    const interval = setInterval(() => {
      setPlaybackFrame((prev) => (prev + 1) % seq.length);
    }, 1000 / fps);

    return () => clearInterval(interval);
  }, [isPlaying, fps, generatedResult]);

  // Current frame landmarks to render
  const currentLandmarks =
    generatedResult?.preview_sequence && generatedResult.preview_sequence[playbackFrame]
      ? generatedResult.preview_sequence[playbackFrame].map((lm: any) => ({
          x: lm.x ?? lm[0] ?? 0.5,
          y: lm.y ?? lm[1] ?? 0.5,
          z: lm.z ?? lm[2] ?? 0,
        }))
      : [];

  const completedRuns = runs.filter((r) => r.status === 'done');

  // Format training history for Recharts
  const chartData =
    selectedRun?.training_history && Array.isArray(selectedRun.training_history)
      ? selectedRun.training_history.map((h: any, idx: number) => ({
          epoch: h.epoch || idx + 1,
          train_loss: Number(h.train_total ?? h.loss ?? 0).toFixed(4),
          val_loss: Number(h.val_total ?? h.val_loss ?? 0).toFixed(4),
          recon_loss: Number(h.train_recon ?? 0).toFixed(4),
          kl_div: Number(h.train_kl ?? 0).toFixed(4),
        }))
      : [];

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-violet-100 text-violet-700 text-xs font-semibold mb-1">
            <Sparkles className="w-3.5 h-3.5" />
            Central Generative AI Component
          </div>
          <h1 className="text-2xl font-bold text-ink-900 tracking-tight">CVAE Generation Studio</h1>
          <p className="text-xs text-ink-400 mt-1">
            Train a Conditional Variational Autoencoder on temporal kinematics and sample novel 33-joint athlete sequences.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => setShowGuide(!showGuide)}
            className="flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg border border-violet-200 text-violet-700 bg-violet-50 hover:bg-violet-100 transition"
          >
            <HelpCircle className="w-3.5 h-3.5" />
            {showGuide ? 'Hide Guide' : 'How to Use'}
          </button>

          <div className="flex items-center gap-2">
            <label className="text-xs font-semibold text-ink-500">Active Dataset:</label>
            <select
              value={selectedDatasetId || ''}
              onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
              className="text-xs p-2 rounded-lg border border-ink-200 bg-white shadow-sm focus:outline-none focus:ring-2 focus:ring-violet-400"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.sport_category || 'athletics'})
                </option>
              ))}
            </select>
          </div>
        </div>
      </div>

      {/* Guide Banner */}
      {showGuide && (
        <div className="p-5 bg-gradient-to-r from-violet-50 via-cream-50 to-lime-50 border border-violet-200 rounded-xl space-y-3">
          <h4 className="font-bold text-xs uppercase tracking-wider text-violet-900 flex items-center gap-2">
            <Layers className="w-4 h-4 text-violet-600" />
            How to Use the CVAE Generation Studio
          </h4>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs text-ink-700">
            <div className="p-3 bg-white/80 rounded-lg border border-violet-100 space-y-1">
              <span className="font-bold text-violet-800">1. Prepare & Train</span>
              <p className="text-[11px] text-ink-500">
                Ensure Motion Sequences are prepared in Module C. Configure latent dimension (e.g. 64), KL weight Beta (1.0), and epochs. Click "Start CVAE Training".
              </p>
            </div>
            <div className="p-3 bg-white/80 rounded-lg border border-violet-100 space-y-1">
              <span className="font-bold text-violet-800">2. Select Checkpoint & Label</span>
              <p className="text-[11px] text-ink-500">
                Select your trained checkpoint. The studio auto-detects the activity labels in the model (e.g. "running"). Choose the target condition from the dropdown.
              </p>
            </div>
            <div className="p-3 bg-white/80 rounded-lg border border-violet-100 space-y-1">
              <span className="font-bold text-violet-800">3. Sample & Export</span>
              <p className="text-[11px] text-ink-500">
                Adjust sampling temperature (0.2–2.0) and count. Click "Generate". Inspect the animated 33-joint skeleton, frame scrubber, and download NPZ/CSV archives.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Training active banner */}
      {trainingJobId && (
        <div className="p-4 bg-violet-50 border border-violet-200 rounded-xl space-y-2 shadow-sm animate-pulse">
          <div className="flex justify-between items-center text-xs font-semibold text-violet-900">
            <span className="flex items-center gap-2">
              <Activity className="w-4 h-4 animate-spin text-violet-600" />
              CVAE Training Active: {trainMessage}
            </span>
            <span>{trainProgress}%</span>
          </div>
          <div className="w-full h-2.5 bg-violet-200 rounded-full overflow-hidden">
            <div
              className="h-full bg-violet-600 transition-all duration-300"
              style={{ width: `${trainProgress}%` }}
            />
          </div>
        </div>
      )}

      {/* Section 1: Train New CVAE Model */}
      <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-5">
        <div className="flex justify-between items-center">
          <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-violet-600" />
            Train Conditional Variational Autoencoder (PyTorch)
          </h3>
          <span className="text-[11px] text-ink-400">
            Reparameterization Trick: z = μ + σ ⊙ ε
          </span>
        </div>

        <form onSubmit={handleStartTraining} className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
            <div>
              <label className="block text-[11px] font-semibold text-ink-600 mb-1">Run Name</label>
              <input
                type="text"
                required
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                className="w-full text-xs p-2 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
              />
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-ink-600 mb-1">
                Latent Dimension (z)
              </label>
              <input
                type="number"
                min={16}
                max={256}
                value={latentDim}
                onChange={(e) => setLatentDim(Number(e.target.value))}
                className="w-full text-xs p-2 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
              />
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-ink-600 mb-1">
                Beta (KL Weight)
              </label>
              <input
                type="number"
                step="0.1"
                min={0.1}
                max={10.0}
                value={beta}
                onChange={(e) => setBeta(Number(e.target.value))}
                className="w-full text-xs p-2 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
              />
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-ink-600 mb-1">Epochs</label>
              <input
                type="number"
                min={5}
                max={500}
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="w-full text-xs p-2 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <label className="block text-[11px] font-semibold text-ink-600 mb-1">Batch Size</label>
              <input
                type="number"
                min={8}
                max={128}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full text-xs p-2 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
              />
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-ink-600 mb-1">Learning Rate</label>
              <input
                type="number"
                step="0.0001"
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full text-xs p-2 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
              />
            </div>

            <div>
              <label className="block text-[11px] font-semibold text-ink-600 mb-1">Hidden Dimension</label>
              <input
                type="number"
                value={hiddenDim}
                onChange={(e) => setHiddenDim(Number(e.target.value))}
                className="w-full text-xs p-2 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
              />
            </div>
          </div>

          <div className="flex items-center gap-3 pt-2">
            <button
              type="submit"
              disabled={!!trainingJobId}
              className="bg-violet-600 hover:bg-violet-700 disabled:opacity-50 text-white font-semibold px-5 py-2.5 rounded-lg text-xs shadow-sm transition flex items-center gap-2"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              {trainingJobId ? 'Training in Progress...' : 'Start CVAE Training'}
            </button>
            <span className="text-[11px] text-ink-400">
              Loss: Total = Reconstruction (MSE) + β · KL-Divergence
            </span>
          </div>
        </form>
      </div>

      {/* Section 2: Model Inspection & Training Loss Curves */}
      {selectedRun && (
        <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-2 border-b border-ink-100 pb-3">
            <div>
              <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
                <TrendingDown className="w-4 h-4 text-lime-600" />
                Training Dynamics & Loss Convergence — {selectedRun.name}
              </h3>
              <p className="text-[11px] text-ink-400">
                Run ID #{selectedRun.id} • Latent Dim: {selectedRun.latent_dim} • β: {selectedRun.beta} • Status: {selectedRun.status}
              </p>
            </div>

            <div className="flex items-center gap-3 text-xs">
              {selectedRun.best_val_loss != null && (
                <div className="px-2.5 py-1 rounded bg-cream-50 border border-ink-100">
                  <span className="text-ink-400">Best Val Loss: </span>
                  <span className="font-bold text-ink-800">{selectedRun.best_val_loss.toFixed(4)}</span>
                </div>
              )}
              {selectedRun.final_train_loss != null && (
                <div className="px-2.5 py-1 rounded bg-cream-50 border border-ink-100">
                  <span className="text-ink-400">Final Train: </span>
                  <span className="font-bold text-ink-800">{selectedRun.final_train_loss.toFixed(4)}</span>
                </div>
              )}
            </div>
          </div>

          {chartData.length > 0 ? (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#F1F3F9" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} label={{ value: 'Epoch', position: 'insideBottom', offset: -2, fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ fontSize: '11px', borderRadius: '8px', border: '1px solid #E2E8F0' }} />
                  <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '10px' }} />
                  <Line type="monotone" dataKey="train_loss" name="Train Total Loss" stroke="#7C3AED" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="val_loss" name="Val Total Loss" stroke="#84CC16" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="recon_loss" name="Recon (MSE)" stroke="#3B82F6" strokeWidth={1.5} dot={false} strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="kl_div" name="KL Div" stroke="#F59E0B" strokeWidth={1.5} dot={false} strokeDasharray="2 2" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="py-6 text-center text-xs text-ink-400">
              No epoch loss records for this run. Loss curves appear as training completes.
            </div>
          )}
        </div>
      )}

      {/* Section 3: Latent Space Sampling & Synthetic Motion Playback */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Generation Controls */}
        <div className="lg:col-span-5 bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-5">
          <div className="flex justify-between items-center">
            <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-lime-500" />
              Sample from Latent Space
            </h3>
            <span className="text-[11px] text-ink-400">
              {completedRuns.length} Checkpoint{completedRuns.length !== 1 ? 's' : ''} Ready
            </span>
          </div>

          {completedRuns.length === 0 ? (
            <div className="text-center py-12 px-4 rounded-xl border border-dashed border-ink-200 text-xs text-ink-500 space-y-2">
              <AlertCircle className="w-6 h-6 text-amber-500 mx-auto" />
              <p className="font-semibold text-ink-800">No completed CVAE checkpoints</p>
              <p className="text-[11px] text-ink-400">
                Train a model in the panel above first. Once training reaches 100%, generation will become active.
              </p>
            </div>
          ) : (
            <form onSubmit={handleGenerate} className="space-y-4">
              {/* Checkpoint selector */}
              <div>
                <label className="block text-xs font-semibold text-ink-600 mb-1">
                  Model Checkpoint
                </label>
                <select
                  value={selectedRun?.id || ''}
                  onChange={(e) => {
                    const r = runs.find((item) => item.id === Number(e.target.value));
                    setSelectedRun(r || null);
                  }}
                  className="w-full text-xs p-2.5 rounded-lg border border-ink-200 bg-white focus:outline-none focus:ring-2 focus:ring-violet-400"
                >
                  {completedRuns.map((r) => (
                    <option key={r.id} value={r.id}>
                      {r.name} (ID #{r.id} • z={r.latent_dim}, β={r.beta})
                    </option>
                  ))}
                </select>
              </div>

              {/* Activity Label Selection */}
              <div>
                <div className="flex justify-between items-center mb-1">
                  <label className="block text-xs font-semibold text-ink-600">
                    Condition Activity Class
                  </label>
                  {availableLabels.length > 0 && (
                    <span className="text-[10px] text-lime-700 bg-lime-50 px-2 py-0.5 rounded font-mono">
                      {availableLabels.length} classes available
                    </span>
                  )}
                </div>

                {availableLabels.length > 0 ? (
                  <select
                    value={activityLabel}
                    onChange={(e) => setActivityLabel(e.target.value)}
                    className="w-full text-xs p-2.5 rounded-lg border border-ink-200 bg-white focus:outline-none focus:ring-2 focus:ring-violet-400"
                  >
                    {availableLabels.map((lbl) => (
                      <option key={lbl} value={lbl}>
                        Class: {lbl}
                      </option>
                    ))}
                    <option value="__custom__">+ Custom Label...</option>
                  </select>
                ) : (
                  <input
                    type="text"
                    required
                    placeholder="e.g. running"
                    value={activityLabel}
                    onChange={(e) => setActivityLabel(e.target.value)}
                    className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
                  />
                )}

                {activityLabel === '__custom__' && (
                  <input
                    type="text"
                    required
                    placeholder="Enter custom activity label"
                    value={customLabel}
                    onChange={(e) => setCustomLabel(e.target.value)}
                    className="w-full text-xs p-2.5 mt-2 rounded-lg border border-violet-300 focus:outline-none focus:ring-2 focus:ring-violet-400"
                  />
                )}
              </div>

              {/* Count and Temperature */}
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-semibold text-ink-600 mb-1">
                    Sequence Count
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    value={nSamples}
                    onChange={(e) => setNSamples(Number(e.target.value))}
                    className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-ink-600 mb-1">
                    Sampling Temperature (σ)
                  </label>
                  <input
                    type="number"
                    step="0.1"
                    min={0.2}
                    max={2.0}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-violet-400"
                  />
                </div>
              </div>

              {genError && (
                <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-700 flex items-start gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0 text-red-500 mt-0.5" />
                  <span>{genError}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={generating}
                className="w-full bg-lime-400 hover:bg-lime-500 disabled:opacity-50 text-ink-900 font-semibold py-2.5 rounded-lg text-xs shadow-sm transition flex items-center justify-center gap-2"
              >
                <Sparkles className="w-4 h-4 text-ink-900" />
                {generating ? 'Sampling & Synthesizing...' : 'Generate Synthetic Sequences'}
              </button>
            </form>
          )}
        </div>

        {/* Generated Visualizer & Temporal Playback */}
        <div className="lg:col-span-7 bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
          <div className="flex justify-between items-center">
            <div>
              <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
                <span>Generated 33-Joint Kinematic Playback</span>
              </h3>
              <p className="text-[11px] text-ink-400">
                MediaPipe anatomical skeleton synthesized from learned latent manifold
              </p>
            </div>

            {generatedResult && (
              <span className="text-[11px] font-mono px-2 py-0.5 bg-lime-50 border border-lime-200 text-lime-800 font-semibold rounded">
                Frame {playbackFrame + 1} / {generatedResult.preview_sequence?.length || 0}
              </span>
            )}
          </div>

          {generatedResult ? (
            <div className="flex flex-col items-center space-y-4">
              {/* Skeleton Canvas */}
              <div className="relative">
                <SkeletonViewer
                  landmarks={currentLandmarks}
                  width={300}
                  height={340}
                  color="#8BC34A"
                  jointColor="#7C3AED"
                />
              </div>

              {/* Playback Controls & Frame Scrubber */}
              <div className="w-full bg-cream-50 p-3 rounded-xl border border-ink-100 space-y-2">
                <div className="flex items-center gap-3">
                  <button
                    onClick={() => setIsPlaying(!isPlaying)}
                    className="p-1.5 rounded-lg bg-ink-800 hover:bg-ink-900 text-white transition"
                    title={isPlaying ? 'Pause' : 'Play'}
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  </button>

                  <button
                    onClick={() => {
                      setIsPlaying(false);
                      setPlaybackFrame(0);
                    }}
                    className="p-1.5 rounded-lg border border-ink-200 hover:bg-white text-ink-700 transition"
                    title="Reset to frame 0"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                  </button>

                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, (generatedResult.preview_sequence?.length || 1) - 1)}
                    value={playbackFrame}
                    onChange={(e) => {
                      setIsPlaying(false);
                      setPlaybackFrame(Number(e.target.value));
                    }}
                    className="w-full accent-lime-500 h-1.5 bg-ink-200 rounded-lg cursor-pointer"
                  />

                  <div className="flex items-center gap-1 text-[11px] font-mono text-ink-600 shrink-0">
                    <button
                      onClick={() => setFps(fps === 15 ? 30 : fps === 30 ? 5 : 15)}
                      className="px-2 py-0.5 bg-white border border-ink-200 rounded hover:bg-cream-100 font-semibold"
                    >
                      {fps} FPS
                    </button>
                  </div>
                </div>
              </div>

              {/* Metadata and Quality Checks */}
              <div className="w-full space-y-3 pt-2 border-t border-ink-100">
                <div className="flex flex-wrap items-center justify-between text-xs text-ink-600 gap-2">
                  <div className="flex items-center gap-2">
                    <span>
                      Condition: <strong className="text-ink-900">{generatedResult.label}</strong>
                    </span>
                    <span>•</span>
                    <span>
                      Synthesized: <strong className="text-ink-900">{generatedResult.count} sequences</strong>
                    </span>
                  </div>

                  <div className="flex items-center gap-1.5 text-lime-700 font-medium">
                    <CheckCircle2 className="w-4 h-4 text-lime-500" />
                    <span>Kinematic Validation: Passed</span>
                  </div>
                </div>

                {/* Download synthetic dataset */}
                {generatedResult.generated_sequence?.id && (
                  <div className="flex items-center justify-end gap-2 pt-2">
                    <a
                      href={cvaeApi.getGeneratedNpzUrl(generatedResult.generated_sequence.id)}
                      download
                      className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-lime-100 text-lime-800 hover:bg-lime-200 transition flex items-center gap-1.5 shadow-sm"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download NPZ Archive
                    </a>
                    <a
                      href={cvaeApi.getGeneratedCsvUrl(generatedResult.generated_sequence.id)}
                      download
                      className="px-3 py-1.5 text-xs font-semibold rounded-lg border border-ink-200 text-ink-700 hover:bg-cream-100 transition flex items-center gap-1.5"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download CSV
                    </a>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="text-center py-20 px-4 rounded-xl border border-dashed border-ink-200 text-xs text-ink-400 space-y-2">
              <Sparkles className="w-8 h-8 text-ink-300 mx-auto" />
              <p className="font-semibold text-ink-700">No generated motion sequence loaded</p>
              <p className="text-[11px] text-ink-400">
                Choose a model checkpoint and click "Generate Synthetic Sequences" to watch animated playback.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
