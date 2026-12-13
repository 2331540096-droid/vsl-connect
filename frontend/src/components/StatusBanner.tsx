export function StatusBanner({ tone = 'info', children }: { tone?: 'info' | 'success' | 'warning' | 'error'; children: React.ReactNode }) {
  return <div className={`status-banner ${tone}`} role={tone === 'error' ? 'alert' : 'status'}>{children}</div>
}

