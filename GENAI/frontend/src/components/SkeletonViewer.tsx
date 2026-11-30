import React from 'react';

// Standard 33 MediaPipe Pose connections
const POSE_CONNECTIONS: [number, number][] = [
  // Head
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10],
  // Torso
  [11, 12], [11, 23], [12, 24], [23, 24],
  // Left arm
  [11, 13], [13, 15], [15, 17], [15, 19], [15, 21],
  // Right arm
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22],
  // Left leg
  [23, 25], [25, 27], [27, 29], [29, 31],
  // Right leg
  [24, 26], [26, 28], [28, 30], [30, 32],
];

export interface LandmarkPoint {
  x: number;
  y: number;
  z?: number;
  visibility?: number;
}

interface SkeletonViewerProps {
  landmarks: LandmarkPoint[];
  width?: number;
  height?: number;
  color?: string;
  jointColor?: string;
  showJoints?: boolean;
  className?: string;
}

export const SkeletonViewer: React.FC<SkeletonViewerProps> = ({
  landmarks,
  width = 240,
  height = 320,
  color = '#8BC34A',
  jointColor = '#7C3AED',
  showJoints = true,
  className = '',
}) => {
  if (!landmarks || landmarks.length === 0) {
    return (
      <div
        className={`flex items-center justify-center bg-ink-50 rounded-lg text-ink-300 text-xs ${className}`}
        style={{ width, height }}
      >
        No Pose Data
      </div>
    );
  }

  // Normalize points: if values are centered around 0 (e.g. from CVAE/normalization),
  // shift and scale into [0, width] and [0, height].
  const xs = landmarks.map((p) => p.x);
  const ys = landmarks.map((p) => p.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  const isNormalized01 = minX >= 0 && maxX <= 1 && minY >= 0 && maxY <= 1;

  const getPixelCoord = (p: LandmarkPoint): [number, number] => {
    if (isNormalized01) {
      return [p.x * width, p.y * height];
    }
    // Scale from [min, max] with padding
    const pad = 20;
    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;
    const px = pad + ((p.x - minX) / rangeX) * (width - 2 * pad);
    const py = pad + ((p.y - minY) / rangeY) * (height - 2 * pad);
    return [px, py];
  };

  return (
    <svg
      width={width}
      height={height}
      className={`bg-ink-900 rounded-xl overflow-hidden shadow-inner ${className}`}
      viewBox={`0 0 ${width} ${height}`}
    >
      {/* Background grid */}
      <defs>
        <pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">
          <path d="M 20 0 L 0 0 0 20" fill="none" stroke="#2D3444" strokeWidth="0.5" />
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill="url(#grid)" />

      {/* Skeleton Bones / Connections */}
      {POSE_CONNECTIONS.map(([i, j], idx) => {
        if (!landmarks[i] || !landmarks[j]) return null;
        const [x1, y1] = getPixelCoord(landmarks[i]);
        const [x2, y2] = getPixelCoord(landmarks[j]);

        // Dim connections with low visibility
        const vis = Math.min(
          landmarks[i].visibility ?? 1,
          landmarks[j].visibility ?? 1
        );
        const opacity = Math.max(0.2, vis);

        return (
          <line
            key={`bone-${idx}`}
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={color}
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeOpacity={opacity}
          />
        );
      })}

      {/* Skeleton Joints */}
      {showJoints &&
        landmarks.map((p, idx) => {
          const [px, py] = getPixelCoord(p);
          const isMajorJoint = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28].includes(idx);
          const r = isMajorJoint ? 3.5 : 2;
          const fill = isMajorJoint ? color : jointColor;

          return (
            <circle
              key={`joint-${idx}`}
              cx={px}
              cy={py}
              r={r}
              fill={fill}
              stroke="#0D0F16"
              strokeWidth="1"
            />
          );
        })}
    </svg>
  );
};

