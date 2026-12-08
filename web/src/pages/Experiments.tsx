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
import { isNum, num, request, signed, type Experiment, type ExperimentsData, type HistoryRow } from '../api'
import { axis, COLORS } from '../chart'
import { Loading, Section } from '../components'

type TableRow = Experiment & { short: string; kind: 'experiment' | 'baseline' }

const REFERENCE: Record<string, [string, string, string]> = {
  random_baseline: ['Baseline: random guessing', 'Random guessing', 'Picks a label at random. A model near this learned nothing.'],
  majority_class: [
    'Baseline: always guess the most common answer',
    'Always most common',
    'Always answers No Fit, the most common answer.',
  ],
}

const COLUMNS: [string, string, string][] = [
  ['Score', 'share of right labels, each label counted equally; guessing gets 0.33, perfect is 1', 'macro-F1'],
  ['Good beats bad', 'how often a Good Fit pair gets a higher score than a No Fit pair; 0.5 is a coin flip', 'ROC-AUC'],
  ['Precision', 'when it gives a label, how often that label is right; averaged over the 3 labels', 'macro precision'],
  ['Recall', 'of the pairs with a label, how many it finds; averaged over the 3 labels', 'macro recall'],
  [
    'Drop with wrong job',
    'Score with the right job ad minus Score with a random wrong job ad. Big = the model uses the job ad; near 0 = it ignores the job ad',
    'We keep each resume and its real label but give it a random other job ad. A model that reads the job ad should then score much worse',
  ],
]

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
      date: null,
      kind: 'baseline',
    }
  })
  return [...experiments, ...reference].sort((a, b) => (b.macro_f1 ?? -Infinity) - (a.macro_f1 ?? -Infinity))
}

const drop = (e: Experiment) =>
  isNum(e.macro_f1) && isNum(e.shuffled_macro_f1) ? e.macro_f1 - e.shuffled_macro_f1 : null

const SKILL_METHODS: Record<string, string> = {
  skill_list: 'Our skill list (spaCy)',
  'jjzha/jobbert_skill_extraction': 'JobBERT skill model',
  'jjzha/escoxlmr_skill_extraction': 'ESCOXLM-R skill model',
}

const VERSUS: [string, string, string, string][] = [
  [
    'Goal',
    'Get the whole pipeline working with small, fast models, and see whether training on the answers helps.',
    'Experiment 1 scored low, so use the strongest models a 6 GB laptop GPU can run, and test several for each step.',
    'Fit the best models on an 8 GB GPU, and let the trained model read whole resumes.',
  ],
  [
    'Step 1: find skills',
    'spaCy and our skill list',
    'spaCy and our skill list, compared with two job-ad skill models',
    'spaCy and our skill list',
  ],
  [
    'Step 2: find candidate lines',
    'MiniLM (all-MiniLM-L6-v2, 22M parameters)',
    'BGE-large (335M)',
    'BGE-large (335M) with its query prefix; also tried Qwen3-Embedding (0.6B)',
  ],
  [
    'Step 3: re-rank the lines',
    'MiniLM re-ranker (22M)',
    'BGE-reranker-v2-m3 (568M)',
    'Qwen3 re-ranker (0.6B), which beat BGE-reranker-v2-m3',
  ],
  [
    'Step 4: decide strong, partial or missing',
    'Re-ranker score and two cut-offs (was MiniLM NLI, then DeBERTa-v3-base NLI, 184M)',
    'Re-ranker score and two cut-offs (was DeBERTa-v3-large NLI, 435M)',
    'DeBERTa-v3-large NLI (435M); also tried a zero-shot DeBERTa-v3-large',
  ],
  [
    'Trained classifier',
    'DeBERTa-v3-base, every weight trained; retrained on the fair split',
    'DeBERTa-v3-large with LoRA, then MiniLM, JobBERT and BGE-reranker-v2-m3 (568M) trained the same way on the fair split; BGE-reranker scored best, so the app uses it',
    'ModernBERT-large NLI (395M) trained with LoRA, reading 2,048 tokens instead of 512; also blended with the simpler models',
  ],
  [
    'How it was tested',
    'Fair split: 426 test pairs with resumes and jobs never seen in training. The app runs this pipeline.',
    'Fair split: 426 test pairs with resumes and jobs never seen in training.',
    'Old split only: one model swapped at a time on the same 400 test pairs.',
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
                <td key={i} className={/^[-+]?[\d.]+%?$|^-$/.test(String(v)) ? 'num' : undefined}>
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
    <Section title="Experiment 1 vs 2 vs 3">
      <div className="table-wrap">
        <table aria-label="Experiment 1 vs 2 vs 3">
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Experiment 1: small starting models</th>
              <th scope="col">Experiment 2: stronger models</th>
              <th scope="col">Experiment 3: models for an 8 GB GPU</th>
            </tr>
          </thead>
          <tbody>
            {VERSUS.map(([part, first, second, third]) => (
              <tr key={part}>
                <th scope="row">{part}</th>
                <td>{first}</td>
                <td>{second}</td>
                <td>{third}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">
        Step 4 used to run an NLI model that read each requirement with its best resume line and decided whether the line
        proves it. On the fair split it scored the same as a cut-off on the re-ranker's score (0.358 vs 0.366 for
        Experiment 1), so we dropped it and use one model fewer.
      </p>
    </Section>
  )
}

function FirstRound({ experiments }: { experiments: Experiment[] }) {
  const rows = experiments.filter((e) => (e.round ?? 1) === 1)
  if (!rows.length) return null
  return (
    <Section title="Experiment 1: small starting models">
      <p className="muted">Small MiniLM pipeline and a DeBERTa-v3-base classifier. Scores were low, so we ran Experiment 2.</p>
      <Table
        label="Experiment 1 results"
        head={['Experiment', 'Overall (macro-F1)', 'Good above bad (ROC-AUC)']}
        rows={rows.map((e) => [e.title, num(e.macro_f1, 3), num(e.roc_auc, 3)])}
      />
    </Section>
  )
}

function SecondRound({ experiments, skills }: { experiments: Experiment[]; skills: ExperimentsData['skills'] }) {
  const tuned = experiments.filter((e) => e.round === 2 && e.name.startsWith('finetune_'))
  const missing = [
    !tuned.length && 'fine-tuned classifiers',
    !skills?.length && 'skill finding',
  ].filter(Boolean)
  return (
    <Section title="Experiment 2: stronger models">
      <p className="muted">Larger models in every step, each run on all test pairs. Differences under 0.03 are noise.</p>
      {tuned.length > 0 && (
        <>
          <h3>Fine-tuned classifiers</h3>
          <Table
            label="Fine-tuned classifiers"
            head={[
              'Attempt',
              'Starting model',
              'What was trained',
              'Overall (macro-F1)',
              'Good above bad (ROC-AUC)',
              'Drop with wrong job',
            ]}
            rows={tuned.map((e) => [
              e.title,
              e.base_model ?? '-',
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
          <p className="muted">
            Our skill list beats both skill-finding models. It was collected from the same dataset's resumes, so it names
            skills the way the answers do, while the models tag phrases such as "building data pipelines". The job ads are
            all in capitals, which the models were not trained on, so they read lowercased text. The list only finds skills
            it already knows: about half the listed skills are not in it, so recall stays low.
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
    <Section title="Experiment 3: models for an 8 GB GPU">
      <p className="muted">
        Run on the <code>model-upgrade-8gb-v2</code> branch: the pipeline with Qwen3 models, and ModernBERT-large trained
        on our pairs, reading up to 2,048 tokens instead of 512. Rows marked "Pipeline sample" use 400 test pairs; the
        rest use all 1,759 pairs of the old split.
      </p>
      <Table
        label="Experiment 3 results"
        head={['Experiment', 'Score', 'Good beats bad', 'Drop with wrong job']}
        rows={rows.map((e) => [
          e.title,
          num(e.macro_f1, 3),
          num(e.roc_auc, 3),
          isNum(drop(e)) ? signed(drop(e)!) : '-',
        ])}
      />
    </Section>
  )
}

function OldSplit({ experiments }: { experiments: Experiment[] }) {
  if (!experiments.length) return null
  const rows = experiments
    .filter((e) => (e.round ?? 1) < 3 && !isScreen(e) && isNum(e.macro_f1))
    .sort((a, b) => (b.macro_f1 ?? -Infinity) - (a.macro_f1 ?? -Infinity))
  return (
    <Section title="Earlier results: old split">
      <p className="muted">
        Experiments 1 and 2 before we fixed the split: 99.9% of test resumes also appeared in training, so models could
        memorise them. Compare with the fair-split table above.
      </p>
      <Table
        label="Old split results"
        head={['Model', 'Experiment', 'Score', 'Good beats bad']}
        rows={rows.map((e) => [e.title, `Experiment ${e.round ?? 1}`, num(e.macro_f1, 3), num(e.roc_auc, 3)])}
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
            <Tooltip formatter={(v) => num(v, 3)} cursor={{ fill: 'rgba(255, 255, 255, 0.05)' }} />
            <Legend />
            <Line type="monotone" dataKey="macro_f1" name="Validation overall (macro-F1)" stroke={COLORS.model} strokeWidth={2} />
            <Line type="monotone" dataKey="roc_auc" name="Validation good above bad (ROC-AUC)" stroke={COLORS.second} strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="muted">
        Best validation score after pass {best.epoch} ({num(best.macro_f1, 3)}); that version is the one tested.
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
          <Section title="All experiments">
            <p className="muted">
              Each model was given 426 test pairs (one resume plus one job) whose resumes and jobs it never saw while
              learning, and picked a label for each: No Fit, Potential Fit or Good Fit. We compare its labels with the
              real ones. With this few pairs, differences under about 0.05 are noise. Best first; a dash means not measured. Rows marked In the app are what the Analyze page runs.
            </p>
            <div className="table-wrap">
              <table aria-label="Experiments" className="experiments">
                <thead>
                  <tr>
                    <th scope="col">Model</th>
                    {COLUMNS.map(([label, hint, detail]) => (
                      <th key={label} scope="col" title={detail}>
                        {label}
                        <span className="th-hint">{hint}</span>
                      </th>
                    ))}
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
                          {data.in_app?.includes(r.name) && (
                            <span className="badge covered">In the app</span>
                          )}
                          {r.kind !== 'experiment' && <span className="badge ref">reference</span>}
                          {r.kind === 'experiment' && (
                            <span className="badge ref">Experiment {r.round ?? 1}</span>
                          )}
                        </div>
                        {r.why && <p className="exp-why">{r.why}</p>}
                      </td>
                      <td className="num">{num(r.macro_f1, 3)}</td>
                      <td className="num">{num(r.roc_auc, 3)}</td>
                      <td className="num">{num(r.precision, 3)}</td>
                      <td className="num">{num(r.recall, 3)}</td>
                      <td className="num">{isNum(drop(r)) ? signed(drop(r)!) : '-'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>
          <OldSplit experiments={data.old_split ?? []} />
          <Versus />
          <FirstRound experiments={data.experiments} />
          <SecondRound experiments={data.experiments} skills={data.skills} />
          <ThirdRound experiments={[...data.experiments, ...(data.old_split ?? [])]} />
          <Section title="Scores by experiment">
            <p className="muted">Grey bars are the guessing baselines. Higher is better.</p>
            <div className="chart">
              <ResponsiveContainer width="100%" height={56 * charted.length + 60}>
                <BarChart data={charted} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }}>
                  <CartesianGrid horizontal={false} strokeDasharray="3 3" strokeOpacity={0.3} />
                  <XAxis type="number" domain={[0, 'auto']} {...axis} />
                  <YAxis type="category" dataKey="short" width={160} interval={0} {...axis} />
                  <Tooltip formatter={(v) => num(v, 3)} cursor={{ fill: 'rgba(255, 255, 255, 0.05)' }} />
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
                Does the model actually read the job ad? We keep each resume and its real label, but swap in a random other job ad.
                If the model uses the job ad, its Score falls toward guessing (dashed line). If its Score barely moves, it was
                judging the resume alone.
              </p>
              <div className="chart">
                <ResponsiveContainer width="100%" height={56 * swapped.length + 60}>
                  <BarChart data={swapped} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 4 }}>
                    <CartesianGrid horizontal={false} strokeDasharray="3 3" strokeOpacity={0.3} />
                    <XAxis type="number" domain={[0, 'auto']} {...axis} />
                    <YAxis type="category" dataKey="short" width={160} interval={0} {...axis} />
                    <Tooltip formatter={(v) => num(v, 3)} cursor={{ fill: 'rgba(255, 255, 255, 0.05)' }} />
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
              <p className="muted">Validation-set score after each pass. Rising means it learns something that carries over to new jobs.</p>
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
