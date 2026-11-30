// ─── Core Domain Types ───────────────────────────────────────────────────────

export interface Dataset {
  id: number;
  name: string;
  description?: string;
  sport?: string;
  activity_labels?: string[];
  video_count?: number;
  created_at: string;
  updated_at?: string;
}

export interface Video {
  id: number;
  dataset_id: number;
  filename: string;
  original_filename: string;
  file_size?: number;
  duration?: number;
  fps?: number;
  width?: number;
  height?: number;
  status: 'uploaded' | 'processing' | 'processed' | 'failed';
  pose_extracted: boolean;
  created_at: string;
}

export interface Landmark {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface PoseFrame {
  frame_index: number;
  timestamp?: number;
  landmarks: Landmark[];
  pose_world_landmarks?: Landmark[];
}

export interface PoseExtraction {
  id: number;
  video_id: number;
  status: 'pending' | 'running' | 'completed' | 'failed';
  frame_count?: number;
  valid_frames?: number;
  detection_rate?: number;
  error_message?: string;
  created_at: string;
  completed_at?: string;
}

export interface PoseData {
  video_id: number;
  total_frames: number;
  valid_frames: number;
  detection_rate: number;
  frames: PoseFrame[];
}

export interface MotionSequence {
  sequence_id: number;
  label: string;
  frames: number[][];
}

export interface MotionPreparationResult {
  dataset_id: number;
  n_sequences: number;
  sequence_length: number;
  n_features: number;
  class_distribution: Record<string, number>;
  output_path?: string;
}

// ─── CVAE Types ───────────────────────────────────────────────────────────────

export interface CVAERun {
  id: number;
  dataset_id: number;
  name?: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  latent_dim: number;
  epochs: number;
  batch_size: number;
  lr: number;
  beta: number;
  hidden_dim: number;
  random_seed?: number;
  train_loss?: number;
  val_loss?: number;
  best_epoch?: number;
  loss_history?: number[];
  val_loss_history?: number[];
  error_message?: string;
  created_at: string;
  completed_at?: string;
}

export interface GeneratedSequence {
  id: number;
  cvae_run_id: number;
  label: string;
  n_samples: number;
  temperature: number;
  random_seed?: number;
  status: 'pending' | 'running' | 'completed' | 'failed';
  validation_passed?: boolean;
  generated_count?: number;
  sequences?: number[][][];
  created_at: string;
}

// ─── Augmentation Types ───────────────────────────────────────────────────────

export interface AugmentationMethod {
  name: string;
  description: string;
  params: Record<string, { type: string; default: number; min?: number; max?: number }>;
}

export interface AugmentationResult {
  dataset_id: number;
  original_count: number;
  augmented_count: number;
  total_count: number;
  methods_applied: string[];
  output_path?: string;
}

// ─── Evaluation Types ─────────────────────────────────────────────────────────

export interface EvaluationResult {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusion_matrix?: number[][];
  per_class_metrics?: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  labels?: string[];
}

export interface Experiment {
  id: number;
  name: string;
  dataset_id: number;
  condition: 'original' | 'original+traditional' | 'original+cvae' | 'original+traditional+cvae';
  classifier: 'random_forest' | 'svm';
  classifier_params?: Record<string, unknown>;
  cvae_run_id?: number;
  status: 'pending' | 'running' | 'completed' | 'failed';
  results?: EvaluationResult;
  error_message?: string;
  created_at: string;
  completed_at?: string;
}

// ─── Job Types ────────────────────────────────────────────────────────────────

export interface Job {
  id: string;
  type: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  progress?: number;
  message?: string;
  result?: unknown;
  error?: string;
  created_at: string;
  updated_at?: string;
}

// ─── Assistant Types ──────────────────────────────────────────────────────────

export interface AssistantMessage {
  role: 'user' | 'assistant';
  content: string;
  timestamp?: string;
}

export interface AssistantStatus {
  available: boolean;
  model?: string;
  api_key_configured: boolean;
}

// ─── Health Types ─────────────────────────────────────────────────────────────

export interface HealthStatus {
  status: string;
  database: 'connected' | 'disconnected' | 'error';
  storage?: string;
  version?: string;
}

// ─── Dashboard Types ──────────────────────────────────────────────────────────

export interface DashboardStats {
  total_datasets: number;
  total_videos: number;
  processed_videos: number;
  cvae_runs: number;
  experiments: number;
  generated_sequences: number;
}
