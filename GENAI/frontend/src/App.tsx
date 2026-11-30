import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AppLayout } from './layouts/AppLayout';
import { Home } from './pages/Home';
import { Dashboard } from './pages/Dashboard';
import { Datasets } from './pages/Datasets';
import { PoseStudio } from './pages/PoseStudio';
import { MotionPreparation } from './pages/MotionPreparation';
import { GenerationStudio } from './pages/GenerationStudio';
import { AugmentationStudio } from './pages/AugmentationStudio';
import { EvaluationStudio } from './pages/EvaluationStudio';
import { Experiments } from './pages/Experiments';
import { Settings } from './pages/Settings';

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        {/* Standalone Landing Page */}
        <Route path="/" element={<Home />} />

        {/* Workspace Routes Wrapped in AppLayout */}
        <Route element={<AppLayout />}>
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/datasets" element={<Datasets />} />
          <Route path="/pose" element={<PoseStudio />} />
          <Route path="/motion" element={<MotionPreparation />} />
          <Route path="/generation" element={<GenerationStudio />} />
          <Route path="/augmentation" element={<AugmentationStudio />} />
          <Route path="/evaluation" element={<EvaluationStudio />} />
          <Route path="/experiments" element={<Experiments />} />
          <Route path="/settings" element={<Settings />} />
        </Route>

        {/* Fallback */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
