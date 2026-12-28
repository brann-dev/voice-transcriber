import { useEffect, useState } from 'react'
import { api } from '../api'
import { formatBytes } from '../logic'
import type { SystemMetrics } from '../types'

function shortGpuName(name: string): string {
  return name.replace(/^NVIDIA\s+GeForce\s+/i, '').replace(/^NVIDIA\s+/i, '')
}

function MeterBar({ percent, tone = 'accent' }: { percent: number; tone?: 'accent' | 'ram' }) {
  const clamped = Math.max(0, Math.min(100, percent))
  const warn = clamped >= 85
  return (
    <span className="mini-meter" aria-hidden="true">
      <span
        className={`mini-meter-fill ${warn ? 'warn' : tone}`}
        style={{ width: `${Math.max(clamped > 0 ? 3 : 0, clamped)}%` }}
      />
    </span>
  )
}

export function SystemBar({ busy }: { busy: boolean }) {
  const [metrics, setMetrics] = useState<SystemMetrics | null>(null)
  const [expanded, setExpanded] = useState(false)

  useEffect(() => {
    let alive = true
    const load = async () => {
      if (document.hidden) return
      try {
        const next = await api.metrics()
        if (alive) setMetrics(next)
      } catch {
        /* stay quiet if backend is momentarily busy */
      }
    }
    void load()
    const timer = window.setInterval(() => void load(), 4000)
    const onVis = () => {
      if (!document.hidden) void load()
    }
    document.addEventListener('visibilitychange', onVis)
    return () => {
      alive = false
      window.clearInterval(timer)
      document.removeEventListener('visibilitychange', onVis)
    }
  }, [busy])

  if (!metrics) return null

  return (
    <footer className="sysbar" aria-label="System resources">
      <div className="sysbar-strip">
        <div className="sysbar-items">
          {metrics.gpus.map((gpu) => (
            <span key={gpu.index} className="sysbar-item" title={gpu.name}>
              <span className="sysbar-label">
                {metrics.gpus.length > 1 ? shortGpuName(gpu.name) : 'Graphics card'}
              </span>
              <MeterBar percent={gpu.percent} tone="accent" />
              <span className="sysbar-val">
                {gpu.used_gb.toFixed(1)} / {gpu.total_gb.toFixed(0)} GB
              </span>
            </span>
          ))}

          {metrics.ram.total_gb > 0 ? (
            <span className="sysbar-item">
              <span className="sysbar-label">Memory</span>
              <MeterBar percent={metrics.ram.percent} tone="ram" />
              <span className="sysbar-val">
                {metrics.ram.used_gb.toFixed(1)} / {metrics.ram.total_gb.toFixed(0)} GB
              </span>
            </span>
          ) : null}

          <span className="sysbar-item muted sysbar-status" title={metrics.engine_status}>
            {metrics.engine_status}
          </span>
        </div>

        <button
          type="button"
          className="sysbar-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? 'Hide details ▴' : 'System details ▾'}
        </button>
      </div>

      {expanded ? (
        <div className="sysbar-drawer">
          {metrics.gpus.map((gpu) => (
            <div key={gpu.index} className="sysbar-row">
              <div className="sysbar-row-head">
                <strong>
                  Graphics card: {gpu.name}
                </strong>
                <span className="sysbar-val">
                  {gpu.used_gb.toFixed(1)} / {gpu.total_gb.toFixed(1)} GB used · {gpu.free_gb.toFixed(1)} GB free
                  {gpu.util_pct !== null ? ` · ${gpu.util_pct}% load` : ''}
                  {gpu.temp_c !== null ? ` · ${gpu.temp_c}°C` : ''}
                </span>
              </div>
              <div className="meter-track">
                <div
                  className={`meter-fill ${gpu.percent >= 85 ? 'warn' : 'accent'}`}
                  style={{ width: `${Math.min(100, gpu.percent)}%` }}
                />
              </div>
            </div>
          ))}

          {metrics.ram.total_gb > 0 ? (
            <div className="sysbar-row">
              <div className="sysbar-row-head">
                <strong>Memory</strong>
                <span className="sysbar-val">
                  {metrics.ram.used_gb.toFixed(1)} / {metrics.ram.total_gb.toFixed(1)} GB used · {metrics.ram.free_gb.toFixed(1)} GB available
                </span>
              </div>
              <div className="meter-track">
                <div
                  className={`meter-fill ${metrics.ram.percent >= 85 ? 'warn' : 'ram'}`}
                  style={{ width: `${Math.min(100, metrics.ram.percent)}%` }}
                />
              </div>
            </div>
          ) : null}

          <div className="sysbar-meta">
            <span>
              <strong>Models on disk:</strong> {formatBytes(metrics.models_bytes)}
            </span>
            <span>
              <strong>Free disk space:</strong> {formatBytes(metrics.disk_free_bytes)}
            </span>
            <span>
              <strong>Engine:</strong> {metrics.engine_status}
            </span>
          </div>
        </div>
      ) : null}
    </footer>
  )
}
