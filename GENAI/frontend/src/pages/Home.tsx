import React from 'react';
import { Link } from 'react-router-dom';
import {
  Sparkles,
  ArrowRight,
  Layers,
  Database,
  BarChart3,
  Shuffle,
  Activity,
  CheckCircle2,
} from 'lucide-react';
import { SkeletonViewer } from '../components/SkeletonViewer';

// Realistic sample pose landmarks for home visualization (runner/athlete pose)
const DEMO_LANDMARKS = [
  { x: 0.5, y: 0.15, z: 0 }, // nose
  { x: 0.48, y: 0.13, z: 0 }, { x: 0.47, y: 0.13, z: 0 }, { x: 0.46, y: 0.13, z: 0 },
  { x: 0.52, y: 0.13, z: 0 }, { x: 0.53, y: 0.13, z: 0 }, { x: 0.54, y: 0.13, z: 0 },
  { x: 0.44, y: 0.15, z: 0 }, { x: 0.56, y: 0.15, z: 0 },
  { x: 0.48, y: 0.18, z: 0 }, { x: 0.52, y: 0.18, z: 0 },
  // Shoulders
  { x: 0.42, y: 0.25, z: 0 }, { x: 0.58, y: 0.25, z: 0 },
  // Arms
  { x: 0.35, y: 0.35, z: 0 }, { x: 0.65, y: 0.32, z: 0 },
  { x: 0.30, y: 0.42, z: 0 }, { x: 0.72, y: 0.28, z: 0 },
  { x: 0.28, y: 0.43, z: 0 }, { x: 0.75, y: 0.27, z: 0 },
  { x: 0.28, y: 0.42, z: 0 }, { x: 0.74, y: 0.26, z: 0 },
  { x: 0.29, y: 0.41, z: 0 }, { x: 0.73, y: 0.26, z: 0 },
  // Hips
  { x: 0.46, y: 0.48, z: 0 }, { x: 0.54, y: 0.48, z: 0 },
  // Legs
  { x: 0.42, y: 0.65, z: 0 }, { x: 0.60, y: 0.60, z: 0 },
  { x: 0.38, y: 0.85, z: 0 }, { x: 0.68, y: 0.75, z: 0 },
  { x: 0.36, y: 0.88, z: 0 }, { x: 0.70, y: 0.78, z: 0 },
  { x: 0.40, y: 0.90, z: 0 }, { x: 0.72, y: 0.80, z: 0 },
];

export const Home: React.FC = () => {
  return (
    <div className="min-h-screen bg-cream-100 text-ink-700 flex flex-col font-sans">
      {/* Top Navbar */}
      <nav className="h-20 bg-white/90 backdrop-blur border-b border-ink-100 px-8 flex items-center justify-between sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-ink-800 flex items-center justify-center text-lime-400 shadow">
            <Activity className="w-6 h-6" />
          </div>
          <div>
            <span className="font-bold text-xl text-ink-900 tracking-tight">
              Motion<span className="text-lime-500">Augment</span> AI
            </span>
            <span className="block text-[10px] uppercase tracking-wider text-ink-400 font-medium">
              Sports Data Augmentation Platform
            </span>
          </div>
        </div>

        <div className="flex items-center gap-8">
          <a href="#how-it-works" className="text-sm font-medium text-ink-500 hover:text-ink-800 transition">
            How It Works
          </a>
          <a href="#cvae" className="text-sm font-medium text-ink-500 hover:text-ink-800 transition">
            CVAE Architecture
          </a>
          <a href="#comparison" className="text-sm font-medium text-ink-500 hover:text-ink-800 transition">
            Evaluation
          </a>
          <Link
            to="/dashboard"
            className="bg-lime-400 hover:bg-lime-500 text-ink-900 font-semibold px-5 py-2.5 rounded-xl shadow-sm transition flex items-center gap-2 text-sm"
          >
            Launch Workspace
            <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </nav>

      {/* Hero Section */}
      <section className="px-8 py-20 max-w-7xl mx-auto w-full grid grid-cols-1 lg:grid-cols-12 gap-12 items-center">
        <div className="lg:col-span-7 space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-violet-100 text-violet-700 text-xs font-semibold">
            <Sparkles className="w-3.5 h-3.5" />
            Sports Science × Generative AI
          </div>
          <h1 className="text-4xl sm:text-5xl lg:text-6xl font-extrabold text-ink-900 tracking-tight leading-tight">
            Generate Better Motion Data. <br />
            <span className="text-lime-500">Build More Robust Sports AI.</span>
          </h1>
          <p className="text-lg text-ink-500 leading-relaxed max-w-2xl">
            Athlete motion datasets suffer from severe data scarcity and lack of demographic diversity.
            MotionAugment AI extracts 33 human pose landmarks from sports video, trains a Conditional
            Variational Autoencoder (CVAE), and generates synthetic temporal motion sequences to improve
            downstream athletic classification performance.
          </p>

          <div className="flex items-center gap-4 pt-4">
            <Link
              to="/dashboard"
              className="bg-ink-800 hover:bg-ink-900 text-white font-semibold px-6 py-3 rounded-xl shadow-sm transition flex items-center gap-2"
            >
              Open Studio
              <ArrowRight className="w-4 h-4 text-lime-400" />
            </Link>
            <a
              href="#cvae"
              className="border border-ink-200 hover:bg-white text-ink-700 font-semibold px-6 py-3 rounded-xl transition"
            >
              Academic Model Specs
            </a>
          </div>

          <div className="pt-6 grid grid-cols-3 gap-6 border-t border-ink-200">
            <div>
              <div className="text-2xl font-bold text-ink-800">33</div>
              <div className="text-xs text-ink-400 mt-0.5">MediaPipe Landmarks</div>
            </div>
            <div>
              <div className="text-2xl font-bold text-violet-600">β-CVAE</div>
              <div className="text-xs text-ink-400 mt-0.5">Latent Distribution</div>
            </div>
            <div>
              <div className="text-2xl font-bold text-lime-600">4-Way</div>
              <div className="text-xs text-ink-400 mt-0.5">Ablation Evaluation</div>
            </div>
          </div>
        </div>

        {/* Hero Pose Visualizer */}
        <div className="lg:col-span-5 flex justify-center">
          <div className="bg-white p-6 rounded-2xl border border-ink-200 shadow-md flex flex-col items-center">
            <div className="w-full flex justify-between items-center mb-4">
              <span className="text-xs font-semibold uppercase text-ink-400 tracking-wider">
                Live Landmark Projection
              </span>
              <span className="text-[11px] font-mono px-2 py-0.5 bg-lime-100 text-lime-800 rounded">
                MediaPipe Pose
              </span>
            </div>
            <SkeletonViewer landmarks={DEMO_LANDMARKS} width={280} height={360} />
            <div className="text-[11px] text-ink-400 mt-3 text-center">
              Relative z-depth normalized coordinates in real time
            </div>
          </div>
        </div>
      </section>

      {/* The Scarcity Problem */}
      <section className="bg-white py-20 border-y border-ink-100">
        <div className="max-w-7xl mx-auto px-8">
          <div className="max-w-2xl mb-12">
            <h2 className="text-2xl font-bold text-ink-900">Why Synthetic Motion Augmentation?</h2>
            <p className="text-ink-500 mt-2 text-sm leading-relaxed">
              Standard motion capture requires expensive optical suits and controlled lab environments,
              limiting real-world athlete diversity.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            <div className="p-6 rounded-xl border border-ink-100 bg-cream-50">
              <div className="w-10 h-10 rounded-lg bg-red-100 text-red-600 flex items-center justify-center font-bold mb-4">
                1
              </div>
              <h3 className="font-semibold text-ink-800 mb-2">Extreme Data Scarcity</h3>
              <p className="text-xs text-ink-500 leading-relaxed">
                Collecting professional athletic kinematic datasets is labor-intensive and expensive. Most
                academic sports datasets contain fewer than 50 recorded trials per movement class.
              </p>
            </div>

            <div className="p-6 rounded-xl border border-ink-100 bg-cream-50">
              <div className="w-10 h-10 rounded-lg bg-yellow-100 text-yellow-700 flex items-center justify-center font-bold mb-4">
                2
              </div>
              <h3 className="font-semibold text-ink-800 mb-2">Overfitting to Subject Biometrics</h3>
              <p className="text-xs text-ink-500 leading-relaxed">
                Downstream classifiers easily overfit to individual athlete morphology, limb proportions, and
                cadence rather than learning invariant kinetic signatures.
              </p>
            </div>

            <div className="p-6 rounded-xl border border-ink-100 bg-cream-50">
              <div className="w-10 h-10 rounded-lg bg-lime-100 text-lime-700 flex items-center justify-center font-bold mb-4">
                3
              </div>
              <h3 className="font-semibold text-ink-800 mb-2">Generative Latent Diversity</h3>
              <p className="text-xs text-ink-500 leading-relaxed">
                By conditioning a VAE on activity categories, the network learns the underlying manifold of
                human movement, generating realistic variants that regularize training.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* How it Works */}
      <section id="how-it-works" className="py-20 max-w-7xl mx-auto px-8 w-full">
        <div className="text-center max-w-2xl mx-auto mb-16">
          <span className="text-xs font-bold uppercase tracking-wider text-lime-600">Pipeline Flow</span>
          <h2 className="text-3xl font-extrabold text-ink-900 mt-2">End-to-End Sports Science Pipeline</h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-6">
          {[
            { step: '01', title: 'Video Ingest', desc: 'Accepts raw sports footage (MP4, MOV).', icon: Database },
            { step: '02', title: 'Pose Extraction', desc: 'MediaPipe extracts 33 joints per frame.', icon: Activity },
            { step: '03', title: 'Motion Prep', desc: 'Windowed temporal sequences with normalization.', icon: Layers },
            { step: '04', title: 'CVAE Training', desc: 'PyTorch CVAE learns the conditional motion manifold.', icon: Sparkles },
            { step: '05', title: 'ML Evaluation', desc: 'Controlled 4-condition Random Forest & SVM tests.', icon: BarChart3 },
          ].map((item, idx) => {
            const Icon = item.icon;
            return (
              <div key={idx} className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm relative">
                <span className="text-3xl font-black text-ink-100 absolute top-4 right-4">{item.step}</span>
                <Icon className="w-7 h-7 text-lime-500 mb-4" />
                <h4 className="font-bold text-ink-800 text-sm mb-1">{item.title}</h4>
                <p className="text-xs text-ink-400 leading-relaxed">{item.desc}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* CVAE Theory Section */}
      <section id="cvae" className="bg-ink-900 text-white py-20">
        <div className="max-w-7xl mx-auto px-8 grid grid-cols-1 lg:grid-cols-12 gap-12 items-center">
          <div className="lg:col-span-6 space-y-6">
            <span className="text-xs font-bold uppercase tracking-wider text-violet-400">
              Core Generative Architecture
            </span>
            <h2 className="text-3xl font-extrabold tracking-tight">
              Conditional Variational Autoencoder (CVAE)
            </h2>
            <p className="text-sm text-ink-300 leading-relaxed">
              Unlike a standard autoencoder which maps sequences to a single point, the CVAE maps motion to a
              continuous probabilistic latent space parameterized by mean (μ) and log-variance (log σ²).
            </p>

            <div className="p-4 rounded-xl bg-ink-800 border border-ink-700 font-mono text-xs text-lime-400 space-y-2">
              <div>z = μ + σ ⊙ ε, where ε ~ 𝒩(0, I)</div>
              <div className="text-ink-400">Loss = MSE(x, x̂) + β · D_KL(𝒩(μ, σ²) || 𝒩(0, I))</div>
            </div>

            <div className="space-y-2 text-xs text-ink-300">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-lime-400" />
                Reparameterization trick enables gradient backprop through stochastic sampling
              </div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-lime-400" />
                Conditioned on movement classes (running, jumping, kicking)
              </div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-lime-400" />
                Configurable β parameter for disentanglement trade-off
              </div>
            </div>
          </div>

          <div className="lg:col-span-6 bg-ink-800 p-8 rounded-2xl border border-ink-700 space-y-6">
            <h4 className="text-sm font-semibold text-ink-200 uppercase tracking-wider">
              Network Layer Flow
            </h4>
            <div className="space-y-4 text-xs font-mono">
              <div className="p-3 bg-ink-900 rounded border border-ink-700 flex justify-between">
                <span>Input Sequence: [Batch, T × 33 × 3]</span>
                <span className="text-ink-400">+ Class Label c</span>
              </div>
              <div className="text-center text-ink-500">↓ Encoder MLP (LayerNorm + LeakyReLU)</div>
              <div className="p-3 bg-ink-900 rounded border border-violet-500/50 flex justify-between text-violet-300">
                <span>Latent Parameters: μ, log(σ²)</span>
                <span>Dim: 64</span>
              </div>
              <div className="text-center text-ink-500">↓ Reparameterize: z = μ + σ·ε</div>
              <div className="p-3 bg-ink-900 rounded border border-ink-700 flex justify-between">
                <span>Latent Vector z + Condition c</span>
                <span className="text-ink-400">Concatenated</span>
              </div>
              <div className="text-center text-ink-500">↓ Decoder MLP (LayerNorm + LeakyReLU)</div>
              <div className="p-3 bg-ink-900 rounded border border-lime-500/50 flex justify-between text-lime-400">
                <span>Generated Sequence: [Batch, T × 33 × 3]</span>
                <span>Synthetic Motion</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Traditional vs Generative Comparison */}
      <section id="comparison" className="py-20 max-w-7xl mx-auto px-8 w-full">
        <div className="max-w-2xl mb-12">
          <h2 className="text-2xl font-bold text-ink-900">Controlled Augmentation Comparison</h2>
          <p className="text-ink-500 mt-2 text-sm leading-relaxed">
            The platform provides an honest scientific evaluation comparing geometric/noise augmentation
            with deep generative augmentation.
          </p>
        </div>

        <div className="overflow-x-auto bg-white rounded-xl border border-ink-100 shadow-sm">
          <table className="w-full text-left text-xs">
            <thead className="bg-cream-50 border-b border-ink-100 text-ink-500 uppercase tracking-wider">
              <tr>
                <th className="p-4 font-semibold">Aspect</th>
                <th className="p-4 font-semibold">Traditional Augmentation</th>
                <th className="p-4 font-semibold text-lime-700">CVAE Generative Augmentation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-ink-100 text-ink-700">
              <tr>
                <td className="p-4 font-semibold">Techniques</td>
                <td className="p-4">Translation, scaling, 2D rotation, noise, warping</td>
                <td className="p-4 text-violet-700 font-medium">Sampling from learned conditional latent space</td>
              </tr>
              <tr>
                <td className="p-4 font-semibold">Anatomical Plausibility</td>
                <td className="p-4">Preserves 2D frame geometry; can distort natural biomechanics</td>
                <td className="p-4">Learns correlated multi-joint temporal dependencies</td>
              </tr>
              <tr>
                <td className="p-4 font-semibold">Diversity</td>
                <td className="p-4">Linear coordinate transformations</td>
                <td className="p-4">Non-linear novel movement variations</td>
              </tr>
              <tr>
                <td className="p-4 font-semibold">3D Camera Angles</td>
                <td className="p-4 text-red-600">Cannot simulate true 3D perspective shifts</td>
                <td className="p-4 text-amber-700">Implicitly captures cross-athlete recording variance</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Footer */}
      <footer className="bg-white border-t border-ink-100 py-10 mt-auto">
        <div className="max-w-7xl mx-auto px-8 flex flex-col sm:flex-row justify-between items-center gap-4 text-xs text-ink-400">
          <div>
            MotionAugment AI — GenAI-Powered Athlete Motion Data Augmentation & Robustness Platform
          </div>
          <div>Academic Capstone Project • PyTorch + MediaPipe + FastAPI + React</div>
        </div>
      </footer>
    </div>
  );
};

