import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { BASELINES, SCORER_NAMES, isNum, num, pct, request, signed, type Experiment, type ExperimentsData, type PrimaryRow, type ResultsData, type Row } from '../api'
import { axis, COLORS } from '../chart'
import { DataTable, Loading, Metric, Section } from '../components'

type MetricKey = 'accuracy' | 'macro_f1' | 'roc_auc' | 'spearman'

const METRICS: Record<MetricKey, [string, string]> = {
  accuracy: ['Accuracy', 'Share of test pairs given the right answer.'],
  macro_f1: [
    'Overall (macro-F1)',
    'How often each answer is right, with No, Potential, and Good Fit counted equally, so guessing the common answer scores low.',
  ],
  roc_auc: ['Good above bad (ROC-AUC)', 'Given one Good Fit and one No Fit pair, how often the Good Fit gets the higher score.'],
  spearman: ['Order (Spearman)', 'Whether scores rise from No Fit to Potential to Good Fit.'],
}

const GUIDE: Row[] = [
  {
    Metric: 'Accuracy',
    Measures: 'Right answer out of three',
    'Chance level': 'about 33% random; the share of the most common label if it always guesses that',
    Perfect: '100%',
  },
  { Metric: 'Overall (macro-F1)', Measures: 'Right answers, each answer counted equally', 'Chance level': 'about 0.33', Perfect: '1.0' },
  { Metric: 'Good above bad (ROC-AUC)', Measures: 'Ranks a Good Fit above a No Fit', 'Chance level': '0.5 (coin flip)', Perfect: '1.0' },
  { Metric: 'Order (Spearman)', Measures: 'Scores rise from No Fit to Good Fit', 'Chance level': '0', Perfect: '1.0' },
]

const CHANCE: Record<MetricKey, number | null> = { accuracy: null, macro_f1: 1 / 3, roc_auc: 0.5, spearman: 0 }

const OTHER: [keyof ResultsData, string, string | null][] = [
  ['hypothesis_forms', 'Evidence checker: how the requirement is worded', 'The requirement as written vs. turned into a sentence.'],
  ['secondary', 'Ranking candidates per job (NDCG@10)', "Partly circular: this dataset's scores were built from embeddings and skill overlap."],
  ['extraction', 'Skill extraction vs. job.csv skills', 'Silver labels: the reference skills were machine-extracted.'],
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
      <div className="metrics four">
        <Metric
          label="Accuracy"
          value={pct(final.accuracy)}
          delta={delta(final.accuracy, majority?.accuracy, (d) => `${signed(d * 100, 0)} pts vs always guessing`)}
        />
        <Metric label="Overall (macro-F1)" value={num(final.macro_f1)} delta={delta(final.macro_f1, random?.macro_f1, (d) => `${signed(d)} vs random`)} />
        <Metric label="Good above bad (ROC-AUC)" value={num(final.roc_auc)} delta={delta(final.roc_auc, 0.5, (d) => `${signed(d)} vs coin flip`)} />
        <Metric label="Order (Spearman)" value={num(final.spearman)} delta={delta(final.spearman, 0, (d) => `${signed(d)} vs no relation`)} />
      </div>
      <p className="muted">
        Untrained pipeline on {String(n)} held-out test pairs. The trained AI model is scored on the Experiments page.
        {below && ' That baseline never predicts Potential or Good Fit, so macro-F1 is the fairer number.'}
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
    <Section title="Which model adds the most?">
      <p className="muted">Each tool in our pipeline scored on its own, on the same test pairs. Grey bars are the guessing baselines.</p>
      <fieldset className="segmented">
        <legend>Metric</legend>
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
            <XAxis type="number" domain={metric === 'spearman' ? ['auto', 'auto'] : [0, 'auto']} {...axis} />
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
      <p className="muted">Rows are the right answers, columns are what the pipeline said. The diagonal is where it was right.</p>
      <div className="table-wrap">
        <table className="heatmap" aria-label="Confusion matrix">
          <thead>
            <tr>
              <th scope="col">Actual \ Predicted</th>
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
        columns={['resume', 'expected_label', 'predicted_label', 'score', 'result']}
        rows={pairs.map((p) => ({ ...p, result: p.correct ? 'right' : 'wrong' }))}
      />
      {reqs && (
        <>
          <h3>Requirement status: expected (rows) vs predicted (columns)</h3>
          <DataTable
            label="Requirement status: expected vs predicted"
            rows={expected.map((e) => ({
              expected: e,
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
              {['Model', 'Round', 'Overall (macro-F1)', 'Good above bad (ROC-AUC)', 'Hand-written pairs', 'Hand-written requirements'].map(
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
