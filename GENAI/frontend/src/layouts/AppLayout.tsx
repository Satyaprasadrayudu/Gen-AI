import React from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import {
  LayoutDashboard,
  Database,
  Scan,
  Layers,
  Sparkles,
  Shuffle,
  BarChart3,
  FlaskConical,
  Settings,
  Activity,
} from 'lucide-react';

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/datasets', label: 'Datasets', icon: Database },
  { to: '/pose', label: 'Pose Studio', icon: Scan },
  { to: '/motion', label: 'Motion Prep', icon: Layers },
  { to: '/generation', label: 'CVAE Studio', icon: Sparkles, badge: 'GenAI' },
  { to: '/augmentation', label: 'Augmentation', icon: Shuffle },
  { to: '/evaluation', label: 'Evaluation', icon: BarChart3 },
  { to: '/experiments', label: 'Experiments', icon: FlaskConical },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export const AppLayout: React.FC = () => {
  return (
    <div className="flex h-screen bg-cream-100 overflow-hidden font-sans">
      {/* Sidebar */}
      <aside className="w-64 bg-white border-r border-ink-100 flex flex-col justify-between shrink-0 shadow-sm z-10">
        <div>
          {/* Logo & Brand */}
          <div className="h-16 flex items-center px-6 border-b border-ink-100 gap-3">
            <div className="w-9 h-9 rounded-lg bg-ink-800 flex items-center justify-center text-lime-400 shadow">
              <Activity className="w-5 h-5" />
            </div>
            <div>
              <div className="font-bold text-ink-800 tracking-tight leading-none text-base">
                Motion<span className="text-lime-500">Augment</span>
              </div>
              <div className="text-[10px] uppercase font-semibold tracking-wider text-ink-400 mt-0.5">
                Sports AI Platform
              </div>
            </div>
          </div>

          {/* Navigation Links */}
          <nav className="p-4 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  className={({ isActive }) =>
                    `flex items-center justify-between px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                      isActive
                        ? 'bg-lime-50 text-ink-800 font-semibold border-l-4 border-lime-500'
                        : 'text-ink-500 hover:text-ink-800 hover:bg-cream-100'
                    }`
                  }
                >
                  <div className="flex items-center gap-3">
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </div>
                  {item.badge && (
                    <span className="text-[10px] font-bold px-1.5 py-0.5 rounded bg-violet-100 text-violet-700">
                      {item.badge}
                    </span>
                  )}
                </NavLink>
              );
            })}
          </nav>
        </div>

        {/* Academic / System Info */}
        <div className="p-4 border-t border-ink-100">
          <div className="bg-cream-50 p-3 rounded-lg border border-ink-100">
            <div className="text-xs font-semibold text-ink-700">PyTorch CVAE</div>
            <div className="text-[11px] text-ink-400 mt-0.5">
              Conditional Variational Autoencoder active
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 flex flex-col overflow-y-auto">
        <header className="h-16 bg-white/80 backdrop-blur border-b border-ink-100 px-8 flex items-center justify-between sticky top-0 z-10">
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-lime-500 animate-pulse" />
            <span className="text-xs font-medium text-ink-400">System Ready • Backend 8000</span>
          </div>
          <NavLink
            to="/"
            className="text-xs font-medium text-ink-500 hover:text-ink-800 transition"
          >
            ← Back to Overview
          </NavLink>
        </header>

        <div className="p-8 max-w-7xl w-full mx-auto">
          <Outlet />
        </div>
      </main>
    </div>
  );
};

