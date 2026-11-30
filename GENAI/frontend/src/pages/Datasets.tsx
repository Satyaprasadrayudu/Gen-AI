import React, { useEffect, useState } from 'react';
import { Database, Plus, Trash2, Video, Upload, AlertCircle } from 'lucide-react';
import { datasetsApi, videosApi } from '../services/api';

export const Datasets: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);
  const [showCreate, setShowCreate] = useState(false);

  // Form states
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [sport, setSport] = useState('football');
  const [labelsInput, setLabelsInput] = useState('walking, running, sprinting, jumping');
  const [creating, setCreating] = useState(false);

  // Selected dataset for viewing/uploading videos
  const [selectedDataset, setSelectedDataset] = useState<any | null>(null);
  const [videos, setVideos] = useState<any[]>([]);
  const [uploading, setUploading] = useState(false);
  const [fileToUpload, setFileToUpload] = useState<File | null>(null);
  const [videoActivity, setVideoActivity] = useState('');
  const [athleteId, setAthleteId] = useState('');
  const [sessionId, setSessionId] = useState('');

  const loadDatasets = async () => {
    try {
      setLoading(true);
      const res = await datasetsApi.list();
      setDatasets(res.data || []);
      if (!selectedDataset && res.data && res.data.length > 0) {
        setSelectedDataset(res.data[0]);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDatasets();
  }, []);

  useEffect(() => {
    if (selectedDataset) {
      videosApi
        .listByDataset(selectedDataset.id)
        .then((res) => setVideos(res.data || []))
        .catch(console.error);
    }
  }, [selectedDataset]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      setCreating(true);
      const activity_labels = labelsInput
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      await datasetsApi.create({ name, description, sport, activity_labels });
      setName('');
      setDescription('');
      setShowCreate(false);
      await loadDatasets();
    } catch (err) {
      alert('Failed to create dataset');
    } finally {
      setCreating(false);
    }
  };

  const handleDelete = async (id: number) => {
    if (!confirm('Are you sure you want to delete this dataset and all associated videos?')) return;
    try {
      await datasetsApi.delete(id);
      if (selectedDataset?.id === id) setSelectedDataset(null);
      await loadDatasets();
    } catch (err) {
      alert('Failed to delete dataset');
    }
  };

  const handleUploadVideo = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!fileToUpload || !selectedDataset) return;
    try {
      setUploading(true);
      await videosApi.upload({
        file: fileToUpload,
        dataset_id: selectedDataset.id,
        activity_label: videoActivity || undefined,
        athlete_id: athleteId || undefined,
        session_id: sessionId || undefined,
      });
      setFileToUpload(null);
      setVideoActivity('');
      setAthleteId('');
      setSessionId('');
      const res = await videosApi.listByDataset(selectedDataset.id);
      setVideos(res.data || []);
      await loadDatasets();
    } catch (err) {
      alert('Video upload failed. Check format (.mp4, .mov, .avi) and size.');
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteVideo = async (id: number) => {
    if (!confirm('Delete this video?')) return;
    try {
      await videosApi.delete(id);
      setVideos(videos.filter((v) => v.id !== id));
      await loadDatasets();
    } catch (err) {
      alert('Failed to delete video');
    }
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex justify-between items-center">
        <div>
          <h1 className="text-2xl font-bold text-ink-900 tracking-tight">Dataset Management</h1>
          <p className="text-xs text-ink-400 mt-1">
            Create sports movement datasets and upload multi-angle athlete videos.
          </p>
        </div>
        <button
          onClick={() => setShowCreate(!showCreate)}
          className="bg-lime-400 hover:bg-lime-500 text-ink-900 font-semibold px-4 py-2 rounded-xl text-xs flex items-center gap-2 shadow-sm transition"
        >
          <Plus className="w-4 h-4" />
          {showCreate ? 'Cancel' : 'New Dataset'}
        </button>
      </div>

      {/* Create Modal / Form */}
      {showCreate && (
        <form
          onSubmit={handleCreate}
          className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4 max-w-xl"
        >
          <h3 className="font-bold text-sm text-ink-800">Create Sports Movement Dataset</h3>
          <div>
            <label className="block text-xs font-semibold text-ink-600 mb-1">Dataset Name</label>
            <input
              type="text"
              required
              placeholder="e.g. Sprinting & Jumping Mechanics"
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-lime-400"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-semibold text-ink-600 mb-1">Sport Category</label>
              <select
                value={sport}
                onChange={(e) => setSport(e.target.value)}
                className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-lime-400 bg-white"
              >
                <option value="football">Football / Soccer</option>
                <option value="basketball">Basketball</option>
                <option value="tennis">Tennis</option>
                <option value="running">Track & Field / Running</option>
                <option value="gymnastics">Gymnastics</option>
                <option value="other">Other Sports</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-semibold text-ink-600 mb-1">
                Activity Labels (comma-separated)
              </label>
              <input
                type="text"
                placeholder="walking, running, jumping"
                value={labelsInput}
                onChange={(e) => setLabelsInput(e.target.value)}
                className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-lime-400"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-semibold text-ink-600 mb-1">Description (optional)</label>
            <textarea
              rows={2}
              placeholder="Athletic trials recorded at 60fps for kinematics evaluation..."
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              className="w-full text-xs p-2.5 rounded-lg border border-ink-200 focus:outline-none focus:ring-2 focus:ring-lime-400"
            />
          </div>

          <button
            type="submit"
            disabled={creating}
            className="bg-ink-800 hover:bg-ink-900 text-white font-semibold px-4 py-2 rounded-lg text-xs"
          >
            {creating ? 'Creating...' : 'Save Dataset'}
          </button>
        </form>
      )}

      {/* Main Grid: Datasets on Left, Selected Dataset Videos on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Datasets List */}
        <div className="lg:col-span-5 space-y-4">
          <h3 className="font-bold text-xs uppercase tracking-wider text-ink-400">Datasets</h3>
          {loading ? (
            <div className="text-xs text-ink-400 py-6 text-center">Loading datasets...</div>
          ) : datasets.length === 0 ? (
            <div className="bg-white p-8 rounded-xl border border-ink-100 text-center text-xs text-ink-400">
              No datasets created. Click "New Dataset" to begin.
            </div>
          ) : (
            <div className="space-y-3">
              {datasets.map((d) => (
                <div
                  key={d.id}
                  onClick={() => setSelectedDataset(d)}
                  className={`p-4 rounded-xl border cursor-pointer transition flex items-center justify-between ${
                    selectedDataset?.id === d.id
                      ? 'bg-white border-lime-500 shadow-sm ring-1 ring-lime-400'
                      : 'bg-white border-ink-100 hover:border-ink-300'
                  }`}
                >
                  <div>
                    <h4 className="font-bold text-sm text-ink-800">{d.name}</h4>
                    <div className="text-[11px] text-ink-400 mt-1">
                      Sport: <span className="capitalize">{d.sport || 'general'}</span> • {d.video_count || 0} videos
                    </div>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDelete(d.id);
                    }}
                    className="p-1.5 text-ink-300 hover:text-red-500 transition rounded"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Selected Dataset Details & Video Upload */}
        <div className="lg:col-span-7 space-y-6">
          {selectedDataset ? (
            <>
              {/* Dataset Header Card */}
              <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
                <div className="flex justify-between items-start">
                  <div>
                    <span className="text-[10px] font-bold uppercase tracking-wider text-lime-700 bg-lime-100 px-2 py-0.5 rounded">
                      {selectedDataset.sport || 'General'}
                    </span>
                    <h2 className="text-lg font-bold text-ink-900 mt-2">{selectedDataset.name}</h2>
                    {selectedDataset.description && (
                      <p className="text-xs text-ink-500 mt-1">{selectedDataset.description}</p>
                    )}
                  </div>
                  <span className="text-xs font-mono text-ink-400">ID: #{selectedDataset.id}</span>
                </div>

                {/* Upload Form */}
                <form
                  onSubmit={handleUploadVideo}
                  className="pt-4 border-t border-ink-100 space-y-3"
                >
                  <h4 className="text-xs font-bold text-ink-700 uppercase tracking-wider flex items-center gap-1.5">
                    <Upload className="w-3.5 h-3.5" />
                    Upload Athlete Movement Video
                  </h4>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                    <div>
                      <label className="block text-[11px] font-semibold text-ink-500 mb-1">
                        Activity Label
                      </label>
                      <input
                        type="text"
                        placeholder="e.g. running"
                        value={videoActivity}
                        onChange={(e) => setVideoActivity(e.target.value)}
                        className="w-full text-xs p-2 rounded-lg border border-ink-200"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-ink-500 mb-1">
                        Athlete ID (for leakage split)
                      </label>
                      <input
                        type="text"
                        placeholder="athlete_01"
                        value={athleteId}
                        onChange={(e) => setAthleteId(e.target.value)}
                        className="w-full text-xs p-2 rounded-lg border border-ink-200"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-ink-500 mb-1">
                        Session ID
                      </label>
                      <input
                        type="text"
                        placeholder="session_01"
                        value={sessionId}
                        onChange={(e) => setSessionId(e.target.value)}
                        className="w-full text-xs p-2 rounded-lg border border-ink-200"
                      />
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <input
                      type="file"
                      accept=".mp4,.mov,.avi"
                      required
                      onChange={(e) => setFileToUpload(e.target.files?.[0] || null)}
                      className="text-xs text-ink-500 file:mr-3 file:py-1.5 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-semibold file:bg-ink-100 file:text-ink-700 hover:file:bg-ink-200"
                    />
                    <button
                      type="submit"
                      disabled={uploading || !fileToUpload}
                      className="bg-lime-400 hover:bg-lime-500 text-ink-900 font-semibold px-4 py-2 rounded-lg text-xs shrink-0 transition"
                    >
                      {uploading ? 'Uploading...' : 'Upload Video'}
                    </button>
                  </div>
                </form>
              </div>

              {/* Videos Table */}
              <div className="bg-white rounded-xl border border-ink-100 shadow-sm p-6 space-y-4">
                <h3 className="font-bold text-sm text-ink-800 flex items-center justify-between">
                  <span>Videos in this Dataset ({videos.length})</span>
                </h3>

                {videos.length === 0 ? (
                  <div className="text-center py-8 text-xs text-ink-400">
                    No videos uploaded yet. Choose an MP4 file above to begin.
                  </div>
                ) : (
                  <div className="divide-y divide-ink-50">
                    {videos.map((v) => (
                      <div key={v.id} className="py-3 flex items-center justify-between">
                        <div className="flex items-center gap-3">
                          <div className="w-8 h-8 rounded bg-ink-100 flex items-center justify-center text-ink-500 shrink-0">
                            <Video className="w-4 h-4" />
                          </div>
                          <div>
                            <div className="font-semibold text-xs text-ink-800">{v.original_filename}</div>
                            <div className="text-[11px] text-ink-400">
                              Activity: {v.activity_label || 'Unlabeled'} • Athlete: {v.athlete_id || 'N/A'} • {v.fps || 30}fps
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center gap-3">
                          <span
                            className={`text-[10px] px-2 py-0.5 rounded font-semibold uppercase ${
                              v.pose_extracted ? 'bg-lime-100 text-lime-800' : 'bg-ink-100 text-ink-500'
                            }`}
                          >
                            {v.pose_extracted ? 'Pose Extracted' : 'Pending'}
                          </span>
                          <button
                            onClick={() => handleDeleteVideo(v.id)}
                            className="p-1 text-ink-300 hover:text-red-500"
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="bg-white p-12 rounded-xl border border-ink-100 text-center text-xs text-ink-400">
              Select or create a dataset to view its videos.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

