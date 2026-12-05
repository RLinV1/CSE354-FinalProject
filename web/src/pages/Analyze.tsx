import { useState, type ChangeEvent } from 'react'
import { isNum, num, pct, request, type Presets, type Report } from '../api'
import { Loading, Metric, Section } from '../components'
import SampleLibrary from './SampleLibrary'

const STATUSES = ['covered', 'partial', 'missing'] as const

const INPUTS = [
  ['resume', 'Resume'],
  ['job', 'Job description'],
] as const

type Kind = (typeof INPUTS)[number][0]

function InputPanel({
  kind,
  label,
  text,
  error,
  onText,
  onError,
  onBrowse,
}: {
  kind: Kind
  label: string
  text: string
  error: string | null
  onText: (text: string) => void
  onError: (error: string | null) => void
  onBrowse: () => void
}) {
  const [reading, setReading] = useState(false)

  async function upload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    if (!file) return
    const body = new FormData()
    body.append('file', file)
    setReading(true)
    try {
      const { text } = await request<{ text: string }>('/api/document', { method: 'POST', body })
      onText(text)
      onError(null)
    } catch (e) {
      onError((e as Error).message)
    } finally {
      setReading(false)
    }
  }

  return (
    <div className="panel input">
      <div className="panel-head">
        <h2>{label}</h2>
        <div className="panel-actions">
          <button type="button" className="button secondary" onClick={onBrowse}>
            Browse sample {label.toLowerCase()}s
          </button>
          <label className="button secondary">
            Upload {label.toLowerCase()} <span className="upload-types">(.txt or .pdf)</span>
            <input type="file" accept=".txt,.pdf" className="visually-hidden" onChange={upload} />
          </label>
        </div>
      </div>
      {reading && <Loading>Reading file...</Loading>}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <label htmlFor={`${kind}-text`} className="field-label">
        {label} text
      </label>
      <textarea
        id={`${kind}-text`}
        value={text}
        onChange={(e) => onText(e.target.value)}
        rows={14}
        placeholder="Paste text, pick a sample, or upload a file and fix any extraction errors here."
      />
    </div>
  )
}

function TrainedFit({ fit }: { fit: NonNullable<Report['trained_fit']> }) {
  return (
    <Section title="Trained DeBERTa classifier" className="card">
      <Metric label="Prediction" value={fit.label} />
      <ul className="probs">
        {Object.entries(fit.probabilities).map(([label, p]) => (
          <li key={label}>
            <span>{label}</span>
            <span className="bar" aria-hidden="true">
              <span style={{ width: `${(p ?? 0) * 100}%` }} />
            </span>
            <span>{pct(p)}</span>
          </li>
        ))}
      </ul>
      <p className="muted">
        An AI model trained on thousands of labeled resume and job pairs. It reads both texts in full and shows how sure it
        is of each answer. It is right a bit under half the time on test pairs (random guessing: a third), so treat it as a
        rough signal. Base model: {fit.model}.
      </p>
    </Section>
  )
}

function StatusMark({ status }: { status: string }) {
  const d = status === 'covered' ? 'M2 6.5 4.8 9 10 3' : status === 'partial' ? 'M2 6h8' : 'M3 3l6 6M9 3 3 9'
  return (
    <svg viewBox="0 0 12 12" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <path d={d} />
    </svg>
  )
}

function ReportView({ report }: { report: Report }) {
  const { counts } = report
  const total = counts.covered + counts.partial + counts.missing
  const json = JSON.stringify(report, null, 2)
  return (
    <div className="report">
      <div className="fit-row">
        <Section title="Requirement-based score" className="card score-card">
          <div className="metrics">
            <Metric label="Score" value={isNum(report.overall_score) ? report.overall_score.toFixed(1) : '-'} note="out of 100" />
            <Metric label="Fit" value={report.label} />
            <Metric label="Requirements covered" value={`${counts.covered} of ${total}`} />
          </div>
          {total > 0 && (
            <>
              <div className="coverage" aria-hidden="true">
                {STATUSES.map((s) => (
                  <span key={s} className={s} style={{ flexGrow: counts[s] }} />
                ))}
              </div>
              <ul className="legend">
                {STATUSES.map((s) => (
                  <li key={s} className={s}>
                    {counts[s]} {s}
                  </li>
                ))}
              </ul>
            </>
          )}
        </Section>
        {report.trained_fit && <TrainedFit fit={report.trained_fit} />}
      </div>

      <Section title="Requirements">
        {report.requirements.length === 0 ? (
          <p className="info">No requirements were found in the job description.</p>
        ) : (
          <>
            <ol aria-label="Requirements" className="catalog">
              {report.requirements.map((r, i) => (
                <li key={i}>
                  <article className={`index-card ${r.status}`}>
                    <span className={`card-tab ${r.status}`}>
                      <StatusMark status={r.status} />
                      {r.status}
                    </span>
                    <h3 className="card-req" title={r.text}>
                      {r.text}
                    </h3>
                    <span className="card-call">R-{String(i + 1).padStart(2, '0')}</span>
                    <p className="card-ev">
                      <span className="card-k">{r.status === 'covered' ? 'proved by: ' : 'closest line: '}</span>
                      {r.evidence ?? 'no matching line'}
                    </p>
                    <p className="card-nums">backs it up {num(r.scores.entailment)}</p>
                  </article>
                </li>
              ))}
            </ol>
            <details className="score-details">
              <summary>Model scores for each requirement</summary>
              <div className="table-wrap">
                <table aria-label="Requirement scores">
                  <thead>
                    <tr>
                      {['Requirement', 'Checker verdict', 'Similarity', 'Relevance', 'Backs it up', 'Contradicts'].map(
                        (h) => (
                          <th key={h} scope="col">
                            {h}
                          </th>
                        ),
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {report.requirements.map((r, i) => (
                      <tr key={i}>
                        <td>{r.text}</td>
                        <td>{r.nli}</td>
                        <td className="num">{num(r.scores.bi)}</td>
                        <td className="num">{num(r.scores.cross_prob)}</td>
                        <td className="num">{num(r.scores.entailment)}</td>
                        <td className="num">{num(r.scores.contradiction)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </>
        )}
      </Section>

      <Section title="Missing qualifications">
        {report.missing_qualifications.length ? (
          <ul aria-label="Missing qualifications" className="chips">
            {report.missing_qualifications.map((m) => (
              <li key={m}>{m}</li>
            ))}
          </ul>
        ) : (
          <p>None found.</p>
        )}
      </Section>

      <div className="report-foot">
        <details>
          <summary>Stage scores and extracted entities</summary>
          <pre>
            {JSON.stringify(
              {
                stage_scores: report.stage_scores,
                job_entities: report.job_entities,
                resume_entities: report.resume_entities,
              },
              null,
              2,
            )}
          </pre>
        </details>
        <a
          className="button secondary"
          download="ats_report.json"
          href={`data:application/json;charset=utf-8,${encodeURIComponent(json)}`}
        >
          Download JSON report
        </a>
      </div>
    </div>
  )
}

export default function Analyze() {
  const [text, setText] = useState<Record<Kind, string>>({ resume: '', job: '' })
  const [uploadError, setUploadError] = useState<Record<Kind, string | null>>({ resume: null, job: null })
  const [problems, setProblems] = useState<string[]>([])
  const [loading, setLoading] = useState(false)
  const [report, setReport] = useState<Report | null>(null)
  const [browsing, setBrowsing] = useState<Kind | null>(null)
  const [library, setLibrary] = useState<Presets | null>(null)
  const [libraryError, setLibraryError] = useState<string | null>(null)

  async function browse(kind: Kind) {
    setBrowsing(kind)
    if (library) return
    setLibraryError(null)
    try {
      setLibrary(await request<Presets>('/api/presets'))
    } catch (e) {
      setLibraryError((e as Error).message)
    }
  }

  async function analyze() {
    const empty = INPUTS.filter(([kind]) => !text[kind].trim()).map(
      ([, label]) => `${label} is empty. Paste text or upload a file.`,
    )
    setProblems(empty)
    setReport(null)
    if (empty.length) return
    setLoading(true)
    try {
      setReport(
        await request<Report>('/api/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ resume: text.resume.trim(), job: text.job.trim() }),
        }),
      )
    } catch (e) {
      setProblems([(e as Error).message])
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <h1>Analyze a resume</h1>
      <p className="muted lede">
        Scores come from pretrained NLP models and are not a basis for real hiring decisions. Inputs are sent to the
        local server for analysis and are not saved.
      </p>
      <div className="inputs">
        {INPUTS.map(([kind, label]) => (
          <InputPanel
            key={kind}
            kind={kind}
            label={label}
            text={text[kind]}
            error={uploadError[kind]}
            onText={(t) => setText((s) => ({ ...s, [kind]: t }))}
            onError={(e) => setUploadError((s) => ({ ...s, [kind]: e }))}
            onBrowse={() => browse(kind)}
          />
        ))}
      </div>
      <div className="action-bar">
        <button className="button primary" onClick={analyze} disabled={loading}>
          Analyze
        </button>
        {problems.map((p) => (
          <p key={p} className="error" role="alert">
            {p}
          </p>
        ))}
      </div>
      {loading && <Loading>Analyzing. The first run loads the models and can take 30 seconds or more.</Loading>}
      {report && <ReportView report={report} />}
      {browsing && (
        <SampleLibrary
          kind={browsing}
          library={library}
          error={libraryError}
          onPick={(t) => setText((s) => ({ ...s, ...t }))}
          onClose={() => setBrowsing(null)}
        />
      )}
    </>
  )
}
