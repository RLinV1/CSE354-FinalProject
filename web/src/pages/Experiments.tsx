import { useEffect, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { BASELINES, isNum, num, pct, request, signed, type Experiment, type ExperimentsData, type HistoryRow } from '../api'
import { axis, COLORS } from '../chart'
import { Loading, Section } from '../components'

type TableRow = Experiment & { short: string; kind: 'experiment' | 'zero-shot' | 'baseline' }

const REFERENCE: Record<string, [string, string, string]> = {
  combined: [
    'Our pipeline, untrained (zero-shot)',
    'Our pipeline, untrained',
    'Checks each job requirement against the resume and adds the results with fixed weights. Never shown the right answers.',
  ],
  random_baseline: ['Baseline: random guessing', 'Random guessing', 'Picks at random. Anything close to this learned nothing.'],
  majority_class: [
    'Baseline: always guess the most common answer',
    'Always most common',
    'Always answers No Fit, the most common answer.',
  ],
}

const isScreen = (e: Experiment) => e.name.startsWith('screen_')

function tableRows(data: ExperimentsData): TableRow[] {
  const experiments: TableRow[] = data.experiments.filter((e) => !isScreen(e)).map((e) => ({
    ...e,
    short: e.title.replace(/\s*\([^)]*\)$/, ''),
    kind: 'experiment',
  }))
  const reference: TableRow[] = data.reference.map((r) => {
    const [title, short, why] = REFERENCE[r.scorer] ?? [r.scorer, r.scorer, '']
    return {
      ...r,
      name: r.scorer,
      title,
      short,
      why,
      synthetic_pair_accuracy: null,
      synthetic_requirement_accuracy: null,
      date: null,
      kind: BASELINES.includes(r.scorer) ? 'baseline' : 'zero-shot',
    }
  })
  return [...experiments, ...reference].sort((a, b) => (b.macro_f1 ?? -Infinity) - (a.macro_f1 ?? -Infinity))
}

const top = (rows: Experiment[], value: (e: Experiment) => number | null | undefined) =>
  rows.reduce<Experiment | undefined>((a, e) => {
    const v = value(e)
    return isNum(v) && (!a || v > value(a)!) ? e : a
  }, undefined)

const drop = (e: Experiment) =>
  isNum(e.macro_f1) && isNum(e.shuffled_macro_f1) ? e.macro_f1 - e.shuffled_macro_f1 : null

function Learned({ experiments, zero }: { experiments: Experiment[]; zero?: TableRow }) {
  const best = top(
    experiments.filter((e) => !e.job_blind),
    (e) => e.macro_f1,
  )
  const blind = top(
    experiments.filter((e) => e.job_blind),
    (e) => e.macro_f1,
  )
  const reliant = top(experiments, drop)
  const synthetic = top(experiments, (e) => e.synthetic_pair_accuracy)
  if (!best || !zero || !isNum(zero.macro_f1)) return null
  return (
    <Section title="What we learned" className="callout">
      <ul className="plain">
        <li>
          The best model that reads the job is <strong>{best.title}</strong>. Its overall score (macro-F1) is{' '}
          {num(best.macro_f1)}, {signed(best.macro_f1! - zero.macro_f1)} over our untrained pipeline ({num(zero.macro_f1)}).
          {isNum(best.roc_auc) &&
            isNum(zero.roc_auc) &&
            ` It ranks a good match above a bad one ${pct(best.roc_auc)} of the time, against ${pct(zero.roc_auc)} (a coin flip is 50%).`}
        </li>
        {blind && (
          <li>
            A shortcut that never reads the job ({blind.title}) scores {num(blind.macro_f1)}. So in this dataset the answer
            mostly depends on the resume, not the job: the same resumes appear in training and testing.
          </li>
        )}
        {reliant && (
          <li>
            <strong>{reliant.title}</strong> relies on the job the most: given the wrong job, its overall score falls by{' '}
            {num(drop(reliant))} ({num(reliant.macro_f1)} to {num(reliant.shuffled_macro_f1)}). A model that really reads
            the job should drop like this; a drop near zero means it ignores the job.
          </li>
        )}
        {synthetic && (
          <li>
            On our hand-written resumes with known answers, <strong>{synthetic.title}</strong> gets the most pairs right (
            {pct(synthetic.synthetic_pair_accuracy)}).
          </li>
        )}
      </ul>
    </Section>
  )
}

const SKILL_METHODS: Record<string, string> = { skill_list: 'Our skill list (spaCy)' }

const VERSUS: [string, string, string][] = [
  [
    'Goal',
    'Get the whole pipeline working with small, fast models, and see whether training on the answers helps.',
    'Experiment 1 scored low, so use the strongest models an 8 GB GPU can run, and test several for each step.',
  ],
  ['Step 1: find skills', 'spaCy and our skill list', 'spaCy and our skill list, compared with two job-ad skill models'],
  [
    'Step 2: find candidate lines',
    'MiniLM (all-MiniLM-L6-v2, 22M parameters)',
    'BGE-large (335M); also tried MiniLM, MPNet and mxbai-embed-large',
  ],
  [
    'Step 3: re-rank the lines',
    'MiniLM re-ranker (22M)',
    'BGE-reranker-v2-m3 (568M); also tried the MiniLM and mxbai re-rankers',
  ],
  [
    'Step 4: check the evidence',
    'MiniLM NLI, then DeBERTa-v3-base NLI (184M)',
    'DeBERTa-v3-large NLI (435M); also tried MiniLM and DeBERTa-v3-base NLI',
  ],
  [
    'Trained classifier',
    'DeBERTa-v3-base, every weight trained, 85/15 train/practice split',
    'DeBERTa-v3-large trained with LoRA, 80/20 split; also MiniLM, JobBERT and BGE-reranker',
  ],
  [
    'How it was tested',
    'Each model run once on all test pairs and the 15 hand-written pairs.',
    'One model swapped at a time on the same 400 test pairs and 15 hand-written pairs; the winners then run on all test pairs.',
  ],
]

function Table({ label, head, rows }: { label: string; head: string[]; rows: (string | number)[][] }) {
  return (
    <div className="table-wrap">
      <table aria-label={label}>
        <thead>
          <tr>
            {head.map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([first, ...rest]) => (
            <tr key={first}>
              <td>{first}</td>
              {rest.map((v, i) => (
                <td key={i} className="num">
                  {v}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Versus() {
  return (
    <Section title="Experiment 1 vs Experiment 2">
      <div className="table-wrap">
        <table aria-label="Experiment 1 vs Experiment 2">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Experiment 1: small starting models</th>
              <th scope="col">Experiment 2: stronger models</th>
            </tr>
          </thead>
          <tbody>
            {VERSUS.map(([part, first, second]) => (
              <tr key={part}>
                <th scope="row">{part}</th>
                <td>{first}</td>
                <td>{second}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

function FirstRound({ experiments }: { experiments: Experiment[] }) {
  const rows = experiments.filter((e) => (e.round ?? 1) === 1)
  if (!rows.length) return null
  return (
    <Section title="Experiment 1: small starting models">
      <p className="muted">
        The first round. The pipeline used small MiniLM models, and the trained classifier was DeBERTa-v3-base. The
        word-count models and the resume-only shortcut were also run here to test the dataset. The scores were low, which
        is why Experiment 2 was run.
      </p>
      <Table
        label="Experiment 1 results"
        head={['Experiment', 'Overall (macro-F1)', 'Good above bad (ROC-AUC)', 'Hand-written pairs right']}
        rows={rows.map((e) => [e.title, num(e.macro_f1, 3), num(e.roc_auc, 3), pct(e.synthetic_pair_accuracy)])}
      />
    </Section>
  )
}

function SecondRound({ experiments, skills }: { experiments: Experiment[]; skills: ExperimentsData['skills'] }) {
  const screens = experiments.filter((e) => isScreen(e) && e.round !== 3)
  const tuned = experiments.filter((e) => e.round === 2 && e.name.startsWith('finetune_'))
  const missing = [
    !screens.length && 'pipeline model swaps',
    !tuned.length && 'fine-tuned classifiers',
    !skills?.length && 'skill finding',
  ].filter(Boolean)
  return (
    <Section title="Experiment 2: stronger models, compared one step at a time">
      <p className="muted">
        Each step of the pipeline can use a different AI model, so we tried several. A model swap changes one model at a
        time and keeps the other two, then scores the same 400 test pairs and the 15 hand-written pairs, so any change in
        score comes from that one model. Each classifier is fine-tuned on the same 80/20 split by job and scored on all
        test pairs. Differences under about 0.03 are within noise. The winner of each step is then run on all test pairs.
      </p>
      {screens.length > 0 && (
        <>
          <h3>Pipeline model swaps</h3>
          <Table
            label="Pipeline model swaps"
            head={[
              'Models used',
              'Overall (macro-F1)',
              'Good above bad (ROC-AUC)',
              'Hand-written requirements right',
              'Hand-written pairs right',
            ]}
            rows={screens.map((e) => [
              e.title.replace(/^Pipeline sample: /, ''),
              num(e.macro_f1, 3),
              num(e.roc_auc, 3),
              pct(e.synthetic_requirement_accuracy),
              pct(e.synthetic_pair_accuracy),
            ])}
          />
        </>
      )}
      {tuned.length > 0 && (
        <>
          <h3>Fine-tuned classifiers</h3>
          <Table
            label="Fine-tuned classifiers"
            head={['Starting model', 'What was trained', 'Overall (macro-F1)', 'Good above bad (ROC-AUC)', 'Drop with wrong job']}
            rows={tuned.map((e) => [
              e.base_model ?? e.title,
              e.lora_rank ? `LoRA add-on layers (rank ${e.lora_rank})` : 'Every weight',
              num(e.macro_f1, 3),
              num(e.roc_auc, 3),
              isNum(drop(e)) ? signed(drop(e)!) : '-',
            ])}
          />
        </>
      )}
      {!!skills?.length && (
        <>
          <h3>Skill finding</h3>
          <p className="muted">
            Skills found in job ads compared with each ad's listed skills. Precision: share of found phrases that are real
            skills. Recall: share of listed skills found.
          </p>
          <Table
            label="Skill finding"
            head={['Method', 'Precision', 'Recall', 'F1', 'Phrases per job']}
            rows={skills.map((r) => [
              SKILL_METHODS[String(r.method)] ?? String(r.method),
              num(r.precision, 3),
              num(r.recall, 3),
              num(r.f1, 3),
              num(r.phrases_per_job, 1),
            ])}
          />
        </>
      )}
      {missing.length > 0 && <p className="info">Not run yet: {missing.join(', ')}.</p>}
    </Section>
  )
}

function ThirdRound({ experiments }: { experiments: Experiment[] }) {
  const rows = experiments.filter((e) => e.round === 3)
  if (!rows.length) return null
  return (
    <Section title="Experiment 3: 8 GB GPU upgrade">
      <p className="muted">
        The third round. The pipeline gets the query prefixes its embedding models expect, a Qwen3 finder and re-ranker and
        a zero-shot evidence checker are compared with the BGE baseline on the same 400 test pairs, and the classifier is
        ModernBERT-large reading up to 2,048 tokens. Differences under about 0.03 are within noise.
      </p>
      <Table
        label="Experiment 3 results"
        head={[
          'Experiment',
          'Overall (macro-F1)',
          'Good above bad (ROC-AUC)',
          'Hand-written requirements right',
          'Hand-written pairs right',
        ]}
        rows={rows.map((e) => [
          e.title.replace(/^Pipeline sample: /, ''),
          num(e.macro_f1, 3),
          num(e.roc_auc, 3),
          pct(e.synthetic_requirement_accuracy),
          pct(e.synthetic_pair_accuracy),
        ])}
      />
    </Section>
  )
}

function Curve({ title, history }: { title: string; history: HistoryRow[] }) {
  const best = history.reduce((a, h) => ((h.macro_f1 ?? -Infinity) > (a.macro_f1 ?? -Infinity) ? h : a))
  return (
    <div className="curve">
      <h3>{title}</h3>
      <div className="chart">
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={history} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.3} />
            <XAxis dataKey="epoch" allowDecimals={false} tickFormatter={(e) => `Pass ${e}`} {...axis} />
            <YAxis domain={['auto', 'auto']} width={44} {...axis} />
            <Tooltip formatter={(v) => num(v, 3)} contentStyle={{ color: '#222' }} />
            <Legend />
            <Line type="monotone" dataKey="macro_f1" name="Practice overall (macro-F1)" stroke={COLORS.model} strokeWidth={2} />
            <Line type="monotone" dataKey="roc_auc" name="Practice good above bad (ROC-AUC)" stroke={COLORS.second} strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="muted">
        Best practice score after pass {best.epoch} ({num(best.macro_f1, 3)}); that version is the one tested.
      </p>
    </div>
  )
}

export default function Experiments() {
  const [data, setData] = useState<ExperimentsData | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    request<ExperimentsData>('/api/experiments').then(setData, (e: Error) => setError(e.message))
  }, [])

  const rows = data ? tableRows(data) : []
  const bestName = rows.find((r) => r.kind === 'experiment' && !r.job_blind && isNum(r.macro_f1))?.name
  const swapped = rows.filter((r) => drop(r) !== null)
  const charted = rows.filter((r) => isNum(r.macro_f1) || isNum(r.roc_auc))
  const curves = [...new Set(data?.histories.map((h) => h.name))]
  const titleOf = (name: string) => data?.experiments.find((e) => e.name === name)?.title ?? name

  return (
    <>
      <h1>Experiments</h1>
      <Section title="How the model was built and checked">
        <ol className="steps">
          <li>
            <strong>Start without training.</strong> Our pipeline checks each job requirement against the resume with four
            tools (keyword matching, two text-similarity models, and an evidence checker) and adds the results with fixed
            weights. It is never shown the right answers; only the cut-offs between No, Potential, and Good Fit are set from
            training data. This is called zero-shot.
          </li>
          <li>
            <strong>Then train models on the answers.</strong> Simple word-count models, a version of our pipeline that
            learns its own weights, and AI language models taught to read a resume and a job together and pick the answer.
          </li>
          <li>
            <strong>Practice test before the real test.</strong> Some training data is held back as a practice set, using
            jobs the model never trains on. After each pass through the training data, the model takes the practice test,
            and the version with the best practice score is kept.
          </li>
          <li>
            <strong>Wrong-job test.</strong> Each resume is scored again against the wrong job. A model that really reads
            the job should get worse.
          </li>
          <li>
            <strong>Final test taken once.</strong> Every number below is from test pairs no model learned from or was tuned
            on. Hand-written resumes with known answers give a second check you can read yourself.
          </li>
        </ol>
      </Section>
      <Section title="How to read the scores">
        <ul className="plain">
          <li>
            <strong>Overall score (macro-F1)</strong>, 0 to 1: how often each answer (No, Potential, Good Fit) is right,
            with all three counted equally, so always guessing the common answer scores low. Random guessing gets about
            0.33.
          </li>
          <li>
            <strong>Good above bad (ROC-AUC)</strong>, 0 to 1: shown one Good Fit pair and one No Fit pair, how often the
            model scores the Good Fit higher. 0.5 is a coin flip.
          </li>
          <li>
            <strong>Accuracy</strong>: share of pairs given the right answer. Always answering No Fit already gets 49%, so
            this one is easy to inflate.
          </li>
          <li>
            <strong>Order (Spearman)</strong>, -1 to 1: whether scores rise from No Fit to Potential to Good Fit. 0 means no
            link.
          </li>
        </ul>
      </Section>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {!data && !error && <Loading>Loading experiments...</Loading>}
      {data && data.experiments.length === 0 && (
        <p className="info">
          No experiments yet. Run <code>uv run ats experiment &lt;name&gt;</code> to record one, then reload this page.
        </p>
      )}
      {data && data.experiments.length > 0 && (
        <>
          <Learned experiments={data.experiments.filter((e) => !isScreen(e))} zero={rows.find((r) => r.kind === 'zero-shot')} />
          <Section title="All experiments">
            <p className="muted">
              Scores on the test pairs, best overall score first. The "reference" rows are our untrained pipeline and two
              guessing baselines. A dash means that experiment was only checked on the hand-written resumes. "Drop with
              wrong job" is how much the overall score falls when each resume gets the wrong job; near zero means the model
              ignores the job. Rows marked "ignores job" are shortcuts used to test the dataset, not real candidates.
            </p>
            <div className="table-wrap">
              <table aria-label="Experiments" className="experiments">
                <thead>
                  <tr>
                    {[
                      'Experiment',
                      'Overall (macro-F1)',
                      'Good above bad (ROC-AUC)',
                      'Accuracy',
                      'Order (Spearman)',
                      'Hand-written pairs right',
                    ].map((h) => (
                      <th key={h} scope="col">
                        {h}
                      </th>
                    ))}
                    <th scope="col" title="Overall score on the real pairs minus the overall score with each job swapped for a random other test job">
                      Drop with wrong job
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={`${r.kind}-${r.name}`} className={[r.kind, r.name === bestName ? 'best' : ''].join(' ')}>
                      <td>
                        <div className="exp-title">
                          {r.title}
                          {r.name === bestName && <span className="badge covered">Best</span>}
                          {r.job_blind && <span className="badge partial">ignores job</span>}
                          {r.kind !== 'experiment' && <span className="badge ref">reference</span>}
                          {r.kind === 'experiment' && (
                            <span className="badge ref">Experiment {r.round ?? 1}</span>
                          )}
                        </div>
                        <div className="muted small">{r.why}</div>
                      </td>
                      <td className="num">{num(r.macro_f1, 3)}</td>
                      <td className="num">{num(r.roc_auc, 3)}</td>
                      <td className="num">{num(r.accuracy, 3)}</td>
                      <td className="num">{num(r.spearman, 3)}</td>
                      <td className="num">{pct(r.synthetic_pair_accuracy)}</td>
                      <td className="num">{isNum(drop(r)) ? signed(drop(r)!) : '-'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>
          <Versus />
          <FirstRound experiments={data.experiments} />
          <SecondRound experiments={data.experiments} skills={data.skills} />
          <ThirdRound experiments={data.experiments} />
          <Section title="Scores by experiment">
            <p className="muted">Grey bars are the guessing baselines. Higher is better.</p>
            <div className="chart">
              <ResponsiveContainer width="100%" height={56 * charted.length + 60}>
                <BarChart data={charted} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }}>
                  <CartesianGrid horizontal={false} strokeDasharray="3 3" strokeOpacity={0.3} />
                  <XAxis type="number" domain={[0, 'auto']} {...axis} />
                  <YAxis type="category" dataKey="short" width={160} interval={0} {...axis} />
                  <Tooltip formatter={(v) => num(v, 3)} contentStyle={{ color: '#222' }} />
                  <Legend />
                  <Bar dataKey="macro_f1" name="Overall (macro-F1)" fill={COLORS.model}>
                    {charted.map((r) => (
                      <Cell key={r.name} fill={r.kind === 'baseline' ? COLORS.baseline : COLORS.model} />
                    ))}
                  </Bar>
                  <Bar dataKey="roc_auc" name="Good above bad (ROC-AUC)" fill={COLORS.second}>
                    {charted.map((r) => (
                      <Cell key={r.name} fill={r.kind === 'baseline' ? COLORS.baselineSecond : COLORS.second} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Section>
          {swapped.length > 0 && (
            <Section title="Wrong-job test">
              <p className="muted">
                Almost every test resume also appears in the training data, so a model can score well just by remembering
                resumes. To check, the same pairs are scored again, but we give each resume a different, random job
                description from the test set and keep the original answer. A model that really judges fit should fall
                toward random guessing (the dashed line). A model whose score barely moves is not using the job.
              </p>
              <div className="chart">
                <ResponsiveContainer width="100%" height={56 * swapped.length + 60}>
                  <BarChart data={swapped} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }}>
                    <CartesianGrid horizontal={false} strokeDasharray="3 3" strokeOpacity={0.3} />
                    <XAxis type="number" domain={[0, 'auto']} {...axis} />
                    <YAxis type="category" dataKey="short" width={160} interval={0} {...axis} />
                    <Tooltip formatter={(v) => num(v, 3)} contentStyle={{ color: '#222' }} />
                    <Legend />
                    <Bar dataKey="macro_f1" name="Overall score, right job" fill={COLORS.model} />
                    <Bar dataKey="shuffled_macro_f1" name="Overall score, wrong job" fill={COLORS.baseline} />
                    <ReferenceLine x={1 / 3} stroke={COLORS.chance} strokeDasharray="4 4" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Section>
          )}
          {curves.length > 0 && (
            <Section title="Training curves">
              <p className="muted">
                Practice-set scores after each pass through the training data (an epoch). The practice jobs never appear in
                training, so a rising line means the model is learning something that carries over to new jobs.
              </p>
              <div className="curves">
                {curves.map((name) => (
                  <Curve key={name} title={titleOf(name)} history={data.histories.filter((h) => h.name === name)} />
                ))}
              </div>
            </Section>
          )}
        </>
      )}
    </>
  )
}
