import React, { useEffect, useState } from 'react';
import { Settings as SettingsIcon, Database, CheckCircle2, XCircle, Sparkles, Server } from 'lucide-react';
import { healthApi, assistantApi } from '../services/api';

export const Settings: React.FC = () => {
  const [health, setHealth] = useState<any | null>(null);
  const [geminiStatus, setGeminiStatus] = useState<any | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function checkStatus() {
      try {
        setLoading(true);
        const [hRes, gRes] = await Promise.allSettled([healthApi.check(), assistantApi.getStatus()]);
        if (hRes.status === 'fulfilled') setHealth(hRes.value.data);
        if (gRes.status === 'fulfilled') setGeminiStatus(gRes.value.data);
      } catch (err) {
        console.error(err);
      } finally {
        setLoading(false);
      }
    }
    checkStatus();
  }, []);

  return (
    <div className="space-y-8 max-w-4xl">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-ink-900 tracking-tight">System & Environment Settings</h1>
        <p className="text-xs text-ink-400 mt-1">
          Diagnostics, database connection parameters, and research assistant configuration.
        </p>
      </div>

      {/* Backend & DB Status Card */}
      <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
        <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
          <Server className="w-4 h-4 text-ink-500" />
          Backend Service Status
        </h3>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="p-4 bg-cream-50 rounded-xl border border-ink-100 flex items-center justify-between">
            <div>
              <div className="text-xs font-semibold text-ink-700">FastAPI Server</div>
              <div className="text-[11px] text-ink-400 mt-0.5">http://localhost:8000</div>
            </div>
            <span className="flex items-center gap-1.5 text-xs font-bold text-lime-700">
              <CheckCircle2 className="w-4 h-4 text-lime-500" />
              Online
            </span>
          </div>

          <div className="p-4 bg-cream-50 rounded-xl border border-ink-100 flex items-center justify-between">
            <div>
              <div className="text-xs font-semibold text-ink-700">MySQL Database</div>
              <div className="text-[11px] text-ink-400 mt-0.5">motionaugment_db</div>
            </div>
            {health?.database === 'connected' ? (
              <span className="flex items-center gap-1.5 text-xs font-bold text-lime-700">
                <CheckCircle2 className="w-4 h-4 text-lime-500" />
                Connected
              </span>
            ) : (
              <span className="flex items-center gap-1.5 text-xs font-bold text-amber-700">
                <XCircle className="w-4 h-4 text-amber-500" />
                Disconnected (Check .env)
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Gemini Assistant Card */}
      <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
        <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-violet-600" />
          Optional Gemini Research Assistant
        </h3>
        <p className="text-xs text-ink-500 leading-relaxed">
          Provides academic explanations of CVAE latent distributions, KL divergence vs reconstruction trade-offs,
          and interpretations of confusion matrices.
        </p>

        <div className="p-4 bg-cream-50 rounded-xl border border-ink-100 flex items-center justify-between">
          <div>
            <div className="text-xs font-semibold text-ink-700">Assistant Status</div>
            <div className="text-[11px] text-ink-400 mt-0.5">{geminiStatus?.message || 'Checking...'}</div>
          </div>
          {geminiStatus?.available ? (
            <span className="text-xs font-bold text-violet-700 bg-violet-100 px-2.5 py-1 rounded-full">
              Enabled
            </span>
          ) : (
            <span className="text-xs font-semibold text-ink-400 bg-ink-100 px-2.5 py-1 rounded-full">
              Optional / Disabled
            </span>
          )}
        </div>
      </div>

      {/* MySQL Connection Instructions */}
      <div className="bg-white p-6 rounded-xl border border-ink-100 shadow-sm space-y-4">
        <h3 className="font-bold text-sm text-ink-800 flex items-center gap-2">
          <Database className="w-4 h-4 text-ink-500" />
          MySQL Configuration Guide
        </h3>
        <p className="text-xs text-ink-500 leading-relaxed">
          To connect your local MySQL server, ensure MySQL is running, create the database, and configure your credentials in{' '}
          <code className="bg-ink-100 px-1 py-0.5 rounded text-[11px] font-mono">backend/.env</code>:
        </p>

        <div className="p-4 bg-ink-900 rounded-xl text-ink-200 font-mono text-xs space-y-1">
          <div className="text-ink-400"># In MySQL terminal:</div>
          <div className="text-lime-400">CREATE DATABASE motionaugment_db;</div>
          <div className="text-ink-400 pt-2"># In backend/.env:</div>
          <div>DB_HOST=localhost</div>
          <div>DB_PORT=3306</div>
          <div>DB_NAME=motionaugment_db</div>
          <div>DB_USER=root</div>
          <div>DB_PASSWORD=your_password</div>
        </div>
      </div>
    </div>
  );
};

