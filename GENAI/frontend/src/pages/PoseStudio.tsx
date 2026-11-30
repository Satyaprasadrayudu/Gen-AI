import React, { useEffect, useState } from 'react';
import { Scan, Play, CheckCircle2, Clock, AlertCircle, Download } from 'lucide-react';
import { datasetsApi, videosApi, poseApi, jobsApi } from '../services/api';
import { SkeletonViewer } from '../components/SkeletonViewer';

export const PoseStudio: React.FC = () => {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(null);
  const [videos, setVideos] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);

  // Active extraction tracking
  const [extractingVideoId, setExtractingVideoId] = useState<number | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobProgress, setJobProgress] = useState<number>(0);
  const [jobMessage, setJobMessage] = useState<string>('');

  // Selected video for previewing skeleton
  const [previewVideo, setPreviewVideo] = useState<any | null>(null);
  const [previewLandmarks, setPreviewLandmarks] = useState<any[]>([]);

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
      setLoading(true);
      videosApi
        .listByDataset(selectedDatasetId)
        .then((res) => {
          setVideos(res.data || []);
          if (res.data && res.data.length > 0) {
            setPreviewVideo(res.data[0]);
          }
        })
        .finally(() => setLoading(false));
    }
  }, [selectedDatasetId]);

  // Load landmark preview when previewVideo changes
  useEffect(() => {
    if (previewVideo && previewVideo.pose_extracted) {
      poseApi
        .getData(previewVideo.id)
        .then((res) => {
          const frameList = res.data?.preview_frames || res.data?.frames || [];
          let validFrame = frameList.find((f: any) => f.has_pose && f.landmarks && f.landmarks.length > 0);
          if (!validFrame && res.data?.frames) {
            validFrame = res.data.frames.find((f: any) => f.has_pose && f.landmarks && f.landmarks.length > 0);
          }
          if (validFrame) {
            setPreviewLandmarks(validFrame.landmarks);
          } else {
            setPreviewLandmarks([]);
          }
        })
        .catch((err) => {
          console.error(err);
          setPreviewLandmarks([]);
        });
    } else {
      setPreviewLandmarks([]);
    }
  }, [previewVideo]);

  // Poll background job
  useEffect(() => {
    if (!activeJobId) return;
    const interval = setInterval(async () => {
      try {
        const res = await jobsApi.get(activeJobId);
        const job = res.data;
        setJobProgress(job.progress || 0);
        setJobMessage(job.message || 'Extracting...');

        if (job.status === 'done' || job.status === 'failed') {
          clearInterval(interval);
          setActiveJobId(null);
          setExtractingVideoId(null);
          if (selectedDatasetId) {
            const vRes = await videosApi.listByDataset(selectedDatasetId);
            setVideos(vRes.data || []);
          }
        }
      } catch (err) {
        console.error(err);
      }
    }, 1500);

    return () => clearInterval(interval);
  }, [activeJobId, selectedDatasetId]);

  const handleStartExtraction = async (videoId: number) => {
    try {
      setExtractingVideoId(videoId);
      setJobProgress(0);
      setJobMessage('Initializing MediaPipe Pose Landmarker...');
      const res = await poseApi.extract(videoId);
      setActiveJobId(res.data.job_id);
    } catch (err) {
      alert('Failed to start pose extraction');
      setExtractingVideoId(null);
    }
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h1 className="text-2xl font-bold text-ink-900 tracking-tight">Pose Extraction Studio</h1>
          <p className="text-xs text-ink-400 mt-1">
            MediaPipe Pose landmark extraction (33 joints: x, y, relative-z, visibility) with real-time feedback.
          </p>
        </div>

        {/* Dataset selector */}
        <div className="flex items-center gap-2">
          <label className="text-xs font-semibold text-ink-500">Active Dataset:</label>
          <select
            value={selectedDatasetId || ''}
            onChange={(e) => setSelectedDatasetId(Number(e.target.value))}
            className="text-xs p-2 rounded-lg border border-ink-200 bg-white focus:outline-none focus:ring-2 focus:ring-lime-400"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Progress banner if extracting */}
      {activeJobId && (
        <div className="p-4 bg-lime-50 border border-lime-200 rounded-xl space-y-2">
          <div className="flex justify-between items-center text-xs font-semibold text-lime-900">
            <span>Pose Extraction in Progress: {jobMessage}</span>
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

      {/* Two Column Layout: Videos on Left, Skeleton Preview on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Videos List */}
        <div className="lg:col-span-7 space-y-4">
          <h3 className="font-bold text-xs uppercase tracking-wider text-ink-400">
            Dataset Videos ({videos.length})
          </h3>

          {loading ? (
            <div className="text-xs text-ink-400 py-6 text-center">Loading videos...</div>
          ) : videos.length === 0 ? (
            <div className="bg-white p-8 rounded-xl border border-ink-100 text-center text-xs text-ink-400">
              No videos found in this dataset. Upload videos in Dataset Management.
            </div>
          ) : (
            <div className="space-y-3">
              {videos.map((v) => (
                <div
                  key={v.id}
                  onClick={() => setPreviewVideo(v)}
                  className={`p-4 rounded-xl border transition flex items-center justify-between cursor-pointer ${
                    previewVideo?.id === v.id
                      ? 'bg-white border-lime-500 shadow-sm ring-1 ring-lime-400'
                      : 'bg-white border-ink-100 hover:border-ink-200'
                  }`}
                >
                  <div className="space-y-1">
                    <div className="font-bold text-xs text-ink-800">{v.original_filename}</div>
                    <div className="text-[11px] text-ink-400">
                      Activity: <span className="font-semibold text-ink-600">{v.activity_label || 'Unassigned'}</span> • Athlete: {v.athlete_id || 'N/A'}
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    {v.pose_extracted ? (
                      <span className="text-[10px] px-2 py-0.5 rounded font-bold uppercase bg-lime-100 text-lime-800 flex items-center gap-1">
                        <CheckCircle2 className="w-3 h-3" />
                        Extracted
                      </span>
                    ) : extractingVideoId === v.id ? (
                      <span className="text-[10px] px-2 py-0.5 rounded font-bold uppercase bg-yellow-100 text-yellow-800 animate-pulse">
                        Processing...
                      </span>
                    ) : (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleStartExtraction(v.id);
                        }}
                        className="bg-ink-800 hover:bg-ink-900 text-white font-semibold px-3 py-1.5 rounded-lg text-xs flex items-center gap-1.5 shadow-sm transition"
                      >
                        <Scan className="w-3.5 h-3.5 text-lime-400" />
                        Extract Pose
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Skeleton Preview & Export Box */}
        <div className="lg:col-span-5 space-y-6">
          <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
            <h3 className="font-bold text-sm text-ink-800 flex items-center justify-between">
              <span>Pose Landmark Projection</span>
              {previewVideo?.pose_extracted && (
                <span className="text-[10px] px-2 py-0.5 rounded bg-lime-100 text-lime-800 font-semibold uppercase">
                  33 Joints
                </span>
              )}
            </h3>

            {previewVideo ? (
              <div className="flex flex-col items-center">
                <SkeletonViewer
                  landmarks={previewLandmarks}
                  width={260}
                  height={340}
                  className="mx-auto"
                />
                <div className="text-[11px] text-ink-400 mt-3 text-center">
                  {previewVideo.pose_extracted
                    ? `Showing sample frame from ${previewVideo.original_filename}`
                    : 'Click "Extract Pose" to compute 33-joint landmarks'}
                </div>

                {previewVideo.pose_extracted && (
                  <div className="w-full pt-4 mt-4 border-t border-ink-100 flex items-center justify-center gap-3">
                    <a
                      href={poseApi.getCsvUrl(previewVideo.id)}
                      download
                      className="px-3 py-1.5 text-xs font-semibold rounded-lg border border-ink-200 text-ink-700 hover:bg-cream-50 flex items-center gap-1"
                    >
                      <Download className="w-3.5 h-3.5" /> CSV
                    </a>
                    <a
                      href={poseApi.getJsonUrl(previewVideo.id)}
                      download
                      className="px-3 py-1.5 text-xs font-semibold rounded-lg border border-ink-200 text-ink-700 hover:bg-cream-50 flex items-center gap-1"
                    >
                      <Download className="w-3.5 h-3.5" /> JSON
                    </a>
                    <a
                      href={poseApi.getNpzUrl(previewVideo.id)}
                      download
                      className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-lime-100 text-lime-800 hover:bg-lime-200 flex items-center gap-1"
                    >
                      <Download className="w-3.5 h-3.5" /> NPZ
                    </a>
                  </div>
                )}
              </div>
            ) : (
              <div className="text-center py-12 text-xs text-ink-400">
                Select a video to preview its pose landmarks.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

