import { useId, type ReactNode } from 'react'
import type { Row } from './api'

export function Section({ title, children, className }: { title: string; children: ReactNode; className?: string }) {
  const id = useId()
  return (
    <section aria-labelledby={id} className={className ?? 'section'}>
      <h2 id={id}>{title}</h2>
      {children}
    </section>
  )
}

export function Metric({ label, value, delta, note }: { label: string; value: string; delta?: string | null; note?: string }) {
  return (
    <div className="metric" role="group" aria-label={label}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      {note && <div className="metric-note">{note}</div>}
      {delta && <div className={`metric-delta ${delta.startsWith('-') ? 'down' : 'up'}`}>{delta}</div>}
    </div>
  )
}

const cell = (v: unknown) => (v === null || v === undefined || v === '' ? '-' : String(v))

export function DataTable({ rows, label, columns }: { rows: Row[]; label: string; columns?: string[] }) {
  const cols = columns ?? Object.keys(rows[0] ?? {})
  return (
    <div className="table-wrap">
      <table aria-label={label}>
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c} scope="col">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c}>{cell(r[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Loading({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="loading">
      <span className="spinner" aria-hidden="true" />
      {children}
    </p>
  )
}
