import axios from 'axios';

const api = axios.create({
  baseURL: 'http://localhost:8000',
  timeout: 60000,
});

export interface DatasetCreate {
  name: string;
  description?: string;
  sport?: string;
  activity_labels?: string[];
}

export interface VideoUploadParams {
  file: File;
  dataset_id: number;
  activity_label?: string;
  athlete_id?: string;
  session_id?: string;
}

export interface CVAETrainParams {
  dataset_id: number;
  name: string;
  latent_dim?: number;
  sequence_length?: number;
  epochs?: number;
  batch_size?: number;
  learning_rate?: number;
  beta?: number;
  hidden_dim?: number;
  random_seed?: number;
}

export interface GenerateParams {
  cvae_run_id: number;
  activity_label: string;
  n_samples?: number;
  temperature?: number;
  random_seed?: number;
}

export interface ExperimentParams {
  dataset_id: number;
  name: string;
  description?: string;
  condition: string;
  classifier: string;
  cvae_run_id?: number;
  augmentation_config?: Record<string, any>;
  hyperparameters?: Record<string, any>;
  random_seed?: number;
}

export const datasetsApi = {
  list: () => api.get('/api/datasets/'),
  get: (id: number) => api.get(`/api/datasets/${id}`),
  create: (data: DatasetCreate) => api.post('/api/datasets/', data),
  delete: (id: number) => api.delete(`/api/datasets/${id}`),
};

export const videosApi = {
  listByDataset: (datasetId: number) => api.get(`/api/videos/dataset/${datasetId}`),
  get: (id: number) => api.get(`/api/videos/${id}`),
  delete: (id: number) => api.delete(`/api/videos/${id}`),
  upload: (params: VideoUploadParams) => {
    const formData = new FormData();
    formData.append('file', params.file);
    formData.append('dataset_id', params.dataset_id.toString());
    if (params.activity_label) formData.append('activity_label', params.activity_label);
    if (params.athlete_id) formData.append('athlete_id', params.athlete_id);
    if (params.session_id) formData.append('session_id', params.session_id);
    return api.post('/api/videos/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },
};

export const poseApi = {
  extract: (videoId: number) => api.post(`/api/pose/extract/${videoId}`),
  getStatus: (videoId: number) => api.get(`/api/pose/status/${videoId}`),
  getData: (videoId: number) => api.get(`/api/pose/${videoId}/data`),
  getCsvUrl: (videoId: number) => `http://localhost:8000/api/pose/${videoId}/download/csv`,
  getJsonUrl: (videoId: number) => `http://localhost:8000/api/pose/${videoId}/download/json`,
  getNpzUrl: (videoId: number) => `http://localhost:8000/api/pose/${videoId}/download/npz`,
};

export const motionApi = {
  prepare: (data: {
    dataset_id: number;
    sequence_length?: number;
    step?: number;
    features?: string[];
    normalize?: boolean;
  }) => api.post('/api/motion/prepare', data),
  getSequences: (datasetId: number) => api.get(`/api/motion/dataset/${datasetId}/sequences`),
};

export const cvaeApi = {
  train: (params: CVAETrainParams) => api.post('/api/cvae/train', params),
  listRuns: (datasetId?: number) =>
    api.get('/api/cvae/runs', { params: datasetId ? { dataset_id: datasetId } : {} }),
  getRun: (runId: number) => api.get(`/api/cvae/runs/${runId}`),
  getRunLabels: (runId: number) => api.get(`/api/cvae/runs/${runId}/labels`),
  generate: (params: GenerateParams) => api.post('/api/cvae/generate', params),
  listGenerated: (runId?: number) =>
    api.get('/api/cvae/generated', { params: runId ? { run_id: runId } : {} }),
  deleteRun: (runId: number) => api.delete(`/api/cvae/runs/${runId}`),
  getGeneratedNpzUrl: (genId: number) => `http://localhost:8000/api/cvae/generated/${genId}/download/npz`,
  getGeneratedCsvUrl: (genId: number) => `http://localhost:8000/api/cvae/generated/${genId}/download/csv`,
};

export const augmentationApi = {
  getMethods: () => api.get('/api/augmentation/methods'),
  apply: (data: {
    dataset_id: number;
    config: Record<string, any>;
    multiplier?: number;
    random_seed?: number;
  }) => api.post('/api/augmentation/apply', data),
};

export const evaluationApi = {
  run: (params: ExperimentParams) => api.post('/api/evaluation/run', params),
  listExperiments: (datasetId?: number) =>
    api.get('/api/evaluation/experiments', { params: datasetId ? { dataset_id: datasetId } : {} }),
  getExperiment: (id: number) => api.get(`/api/evaluation/experiments/${id}`),
  compare: (ids: number[]) => api.get('/api/evaluation/compare', { params: { ids: ids.join(',') } }),
};

export const experimentsApi = {
  list: () => api.get('/api/experiments/'),
  get: (id: number) => api.get(`/api/experiments/${id}`),
  delete: (id: number) => api.delete(`/api/experiments/${id}`),
};

export const assistantApi = {
  getStatus: () => api.get('/api/assistant/status'),
  chat: (message: string, context?: Record<string, any>) =>
    api.post('/api/assistant/chat', { message, context }),
};

export const jobsApi = {
  list: (jobType?: string) => api.get('/api/jobs/', { params: jobType ? { job_type: jobType } : {} }),
  get: (jobId: string) => api.get(`/api/jobs/${jobId}`),
};

export const healthApi = {
  check: () => api.get('/api/health'),
};

export default api;

