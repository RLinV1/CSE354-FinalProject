import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { BASELINES, SCORER_NAMES, isNum, num, pct, request, signed, type Experiment, type ExperimentsData, type PrimaryRow, type ResultsData, type Row } from '../api'
import { axis, COLORS } from '../chart'
import { DataTable, Loading, Metric, Section } from '../components'

type MetricKey = 'accuracy' | 'macro_f1' | 'roc_auc'

const METRICS: Record<MetricKey, [string, string]> = {
  accuracy: ['Right answers', 'Share of test pairs given the right label.'],
  macro_f1: [
    'Score',
    'Right labels, with No, Potential and Good Fit counted equally, so always guessing the most common label scores low. Guessing gets 0.33.',
  ],
  roc_auc: ['Good beats bad', 'Given one Good Fit and one No Fit pair, how often the Good Fit gets the higher score. 0.5 is a coin flip.'],
}

const GUIDE: Row[] = [
  { Number: 'Right answers', 'What it measures': 'Right label out of three', 'Guessing gets': 'about 33%', Perfect: '100%' },
  { Number: 'Score', 'What it measures': 'Right labels, each label counted equally', 'Guessing gets': 'about 0.33', Perfect: '1.0' },
  { Number: 'Good beats bad', 'What it measures': 'Puts a Good Fit above a No Fit', 'Guessing gets': '0.5 (coin flip)', Perfect: '1.0' },
]

const CHANCE: Record<MetricKey, number | null> = { accuracy: null, macro_f1: 1 / 3, roc_auc: 0.5 }

const OTHER: [keyof ResultsData, string, string | null][] = [
  ['hypothesis_forms', 'How the requirement is worded for the checker', 'The requirement as written vs. turned into a full sentence.'],
  ['secondary', 'Ranking resumes for each job', "Take with a grain of salt: the dataset's own ranking was made with similar tools."],
  ['extraction', "Finding skills vs the dataset's skill list", 'The reference skills were found by a program, not by people.'],
  ['gold', 'Hand-labeled requirement pairs', null],
]

const STATUSES = ['covered', 'partial', 'missing']

const delta = (a: number | null, b: number | null | undefined, text: (d: number) => string) =>
  isNum(a) && isNum(b) ? text(a - b) : null

function Headline({ primary, meta }: { primary: PrimaryRow[]; meta: Record<string, unknown> }) {
  const find = (s: string) => primary.find((r) => r.scorer === s)
  const final = find('combined') ?? primary[primary.length - 1]
  const majority = find('majority_class')
  const random = find('random_baseline')
  const n = meta.sample_size ?? '?'
  const below = isNum(final.accuracy) && isNum(majority?.accuracy) && final.accuracy < majority.accuracy
  return (
    <Section title="How good is the final model?">
      <div className="metrics">
        <Metric
          label="Right answers"
          value={pct(final.accuracy)}
          delta={delta(final.accuracy, majority?.accuracy, (d) => `${signed(d * 100, 0)} pts vs always saying No Fit`)}
        />
        <Metric label="Score" value={num(final.macro_f1)} delta={delta(final.macro_f1, random?.macro_f1, (d) => `${signed(d)} vs random`)} />
        <Metric label="Good beats bad" value={num(final.roc_auc)} delta={delta(final.roc_auc, 0.5, (d) => `${signed(d)} vs coin flip`)} />
      </div>
      <p className="muted">
        Our step-by-step checker as downloaded (never trained on our labels), tested on {String(n)} pairs it never saw.
        The trained models are on the Experiments page.
        {below && ' Always saying No Fit gets more right answers because No Fit is the most common label, so Score is the fairer number.'}
      </p>
      <details>
        <summary>What do these numbers mean?</summary>
        <DataTable rows={GUIDE} label="Metric guide" />
      </details>
    </Section>
  )
}

function Comparison({ primary }: { primary: PrimaryRow[] }) {
  const [metric, setMetric] = useState<MetricKey>('macro_f1')
  const rows = primary.map((r) => ({ ...r, model: SCORER_NAMES[r.scorer] ?? r.scorer }))
  const chance = CHANCE[metric]
  return (
    <Section title="Which step helps the most?">
      <p className="muted">Each step of our checker scored on its own, on the same test pairs. Grey bars are guessing; the dashed line is what guessing gets.</p>
      <fieldset className="segmented">
        <legend>Number</legend>
        {(Object.keys(METRICS) as MetricKey[]).map((m) => (
          <label key={m}>
            <input type="radio" name="metric" checked={metric === m} onChange={() => setMetric(m)} />
            {METRICS[m][0]}
          </label>
        ))}
      </fieldset>
      <p className="muted">{METRICS[metric][1]}</p>
      <div className="chart">
        <ResponsiveContainer width="100%" height={36 * rows.length + 40}>
          <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }}>
            <CartesianGrid horizontal={false} strokeDasharray="3 3" strokeOpacity={0.3} />
            <XAxis type="number" domain={[0, 'auto']} {...axis} />
            <YAxis type="category" dataKey="model" width={150} interval={0} {...axis} />
            <Tooltip formatter={(v) => num(v, 3)} cursor={{ fill: 'rgba(255, 255, 255, 0.05)' }} />
            <Bar dataKey={metric} name={METRICS[metric][0]}>
              {rows.map((r) => (
                <Cell key={r.scorer} fill={BASELINES.includes(r.scorer) ? COLORS.baseline : COLORS.model} />
              ))}
            </Bar>
            {chance !== null && <ReferenceLine x={chance} stroke={COLORS.chance} strokeDasharray="4 4" />}
          </BarChart>
        </ResponsiveContainer>
      </div>
      <DataTable
        label="Scores by model"
        rows={rows.map((r) => ({
          model: r.model,
          ...Object.fromEntries((Object.keys(METRICS) as MetricKey[]).map((m) => [METRICS[m][0], num(r[m], 3)])),
        }))}
      />
    </Section>
  )
}

function Confusion({ confusion }: { confusion: Row[] }) {
  const labels = Object.keys(confusion[0]).filter((k) => k !== 'actual')
  const value = (r: Row, l: string) => Number(r[l] ?? 0)
  const max = Math.max(...confusion.flatMap((r) => labels.map((l) => value(r, l))), 1)
  const recall = confusion
    .map((r) => {
      const total = labels.reduce((s, l) => s + value(r, l), 0)
      return total ? `${r.actual}: ${pct(value(r, String(r.actual)) / total)}` : null
    })
    .filter(Boolean)
  return (
    <Section title="Where does it go wrong?">
      <p className="muted">Rows are the real labels, columns are what our checker said. The diagonal is where it was right.</p>
      <div className="table-wrap">
        <table className="heatmap" aria-label="Confusion matrix">
          <thead>
            <tr>
              <th scope="col">Real label \ Checker said</th>
              {labels.map((l) => (
                <th key={l} scope="col">
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {confusion.map((r) => (
              <tr key={String(r.actual)}>
                <th scope="row">{r.actual}</th>
                {labels.map((l) => {
                  const share = value(r, l) / max
                  return (
                    <td key={l} style={{ background: `rgba(76, 195, 138, ${share.toFixed(2)})`, color: share > 0.55 ? '#07150e' : undefined }}>
                      {value(r, l)}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>Share of each answer it got right: {recall.join(', ')}.</p>
    </Section>
  )
}

function Synthetic({ pairs, reqs, summary }: { pairs: Row[]; reqs?: Row[] | null; summary: Record<string, number> }) {
  const expected = STATUSES.filter((s) => reqs?.some((r) => r.expected_status === s))
  const predicted = STATUSES.filter((s) => reqs?.some((r) => r.predicted_status === s))
  return (
    <Section title="Hand-written resumes with known answers">
      <p className="muted">Five jobs, each with a good, a potential and a no-fit resume. Try them on the Analyze page.</p>
      <div className="metrics">
        <Metric label="Pairs labeled right" value={`${Math.round((summary.pair_accuracy ?? 0) * pairs.length)} of ${pairs.length}`} />
        {isNum(summary.requirement_accuracy) && <Metric label="Requirement status right" value={pct(summary.requirement_accuracy)} />}
        {isNum(summary.covered_detection_accuracy) && (
          <Metric label="Covered vs not covered right" value={pct(summary.covered_detection_accuracy)} />
        )}
      </div>
      <DataTable
        label="Synthetic pairs"
        rows={pairs.map((p) => ({
          Resume: p.resume,
          'Real label': p.expected_label,
          'Checker said': p.predicted_label,
          Score: p.score,
          Result: p.correct ? 'right' : 'wrong',
        }))}
      />
      {reqs && (
        <>
          <h3>Requirement status: real (rows) vs what the checker said (columns)</h3>
          <DataTable
            label="Requirement status: expected vs predicted"
            rows={expected.map((e) => ({
              real: e,
              ...Object.fromEntries(
                predicted.map((p) => [p, reqs.filter((r) => r.expected_status === e && r.predicted_status === p).length]),
              ),
            }))}
          />
          <details>
            <summary>Every requirement with its evidence</summary>
            <DataTable
              label="Synthetic requirements"
              rows={reqs}
              columns={Object.keys(reqs[0] ?? {}).filter((k) => k !== 'correct')}
            />
          </details>
        </>
      )}
    </Section>
  )
}

function AllModels({ experiments }: { experiments: Experiment[] }) {
  const sorted = [...experiments].sort(
    (a, b) => (a.round ?? 1) - (b.round ?? 1) || (b.macro_f1 ?? -1) - (a.macro_f1 ?? -1),
  )
  return (
    <Section title="All models we tried">
      <div className="table-wrap">
        <table aria-label="All models we tried">
          <thead>
            <tr>
              {['Model', 'Round', 'Score', 'Good beats bad', 'Hand-written resumes right', 'Hand-written requirements right'].map(
                (h) => (
                  <th key={h} scope="col">
                    {h}
                  </th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {sorted.map((e) => (
              <tr key={e.name}>
                <td title={e.why}>{e.title}</td>
                <td className="nowrap">Experiment {e.round === 2 ? 2 : 1}</td>
                <td className="num">{num(e.macro_f1, 3)}</td>
                <td className="num">{num(e.roc_auc, 3)}</td>
                <td className="num">{pct(e.synthetic_pair_accuracy)}</td>
                <td className="num">{pct(e.synthetic_requirement_accuracy)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

export default function Results() {
  const [models, setModels] = useState<Experiment[]>([])
  const [data, setData] = useState<ResultsData | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    request<ResultsData>('/api/results').then(setData, (e: Error) => setError(e.message))
    request<ExperimentsData>('/api/experiments').then((d) => setModels(d.experiments), () => setModels([]))
  }, [])

  const meta = (data?.metadata ?? {}) as Record<string, unknown>
  return (
    <>
      <h1>Model results</h1>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {!data && !error && <Loading>Loading results...</Loading>}
      {data && (!data.available || !data.primary) && (
        <p className="info">
          No evaluation results yet. Run <code>uv run ats evaluate</code> first, then reload this page.
        </p>
      )}
      {data?.available && data.primary && (
        <>
          <p className="muted">
            Run {String(meta.date ?? '?')} on {String(meta.sample_size ?? '?')} test pairs from
            cnamuangtoun/resume-job-description-fit, seed {String(meta.seed ?? '?')}.
          </p>
          <Headline primary={data.primary} meta={meta} />
          {models.length > 0 && <AllModels experiments={models} />}
          <Comparison primary={data.primary} />
          {data.confusion?.length ? <Confusion confusion={data.confusion} /> : null}
          {data.synthetic_pairs?.length ? (
            <Synthetic
              pairs={data.synthetic_pairs}
              reqs={data.synthetic_requirements}
              summary={(meta.synthetic ?? {}) as Record<string, number>}
            />
          ) : null}
          <Section title="Other checks">
            {OTHER.map(([key, title, note]) => {
              const rows = data[key] as Row[] | null | undefined
              return rows?.length ? (
                <details key={key}>
                  <summary>{title}</summary>
                  {note && <p className="muted">{note}</p>}
                  <DataTable rows={rows} label={title} />
                </details>
              ) : null
            })}
          </Section>
          {data.metadata && (
            <details>
              <summary>Run details</summary>
              <pre>{JSON.stringify(data.metadata, null, 2)}</pre>
            </details>
          )}
        </>
      )}
    </>
  )
}
