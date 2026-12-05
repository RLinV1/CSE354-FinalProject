export type Row = Record<string, string | number | boolean | null>

export type Status = 'covered' | 'partial' | 'missing'

export type Requirement = {
  text: string
  status: Status
  nli: string
  evidence: string | null
  evidence_section: string | null
  skills: string[]
  scores: Partial<Record<'bi' | 'cross' | 'cross_prob' | 'entailment' | 'neutral' | 'contradiction', number | null>>
}

export type Report = {
  overall_score: number
  label: string
  counts: Record<Status, number>
  requirements: Requirement[]
  missing_qualifications: string[]
  stage_scores: Record<string, number | null>
  job_entities?: Record<string, string[]>
  resume_entities?: Record<string, string[]>
  trained_fit?: { label: string; probabilities: Record<string, number>; model: string } | null
}

export type Preset = { id: string; title: string; text: string }

export type ResumePreset = Preset & { job: string; label: string }

export type Presets = { jobs: Preset[]; resumes: ResumePreset[] }

export type PrimaryRow = {
  scorer: string
  accuracy: number | null
  spearman: number | null
  roc_auc: number | null
  macro_f1: number | null
}

export type ResultsData = {
  available: boolean
  metadata: Record<string, unknown> | null
  primary: PrimaryRow[] | null
  confusion?: Row[] | null
  synthetic_pairs?: Row[] | null
  synthetic_requirements?: Row[] | null
  hypothesis_forms?: Row[] | null
  secondary?: Row[] | null
  extraction?: Row[] | null
  gold?: Row[] | null
}

export type Experiment = {
  name: string
  title: string
  why: string
  accuracy: number | null
  macro_f1: number | null
  roc_auc: number | null
  spearman: number | null
  synthetic_pair_accuracy: number | null
  synthetic_requirement_accuracy: number | null
  job_blind?: boolean
  shuffled_macro_f1?: number | null
  shuffled_roc_auc?: number | null
  base_model?: string
  lora_rank?: number
  round?: number
  date: string | null
}

export type HistoryRow = {
  name: string
  epoch: number
  seconds: number
  accuracy: number | null
  macro_f1: number | null
  roc_auc: number | null
  spearman: number | null
}

export type ExperimentsData = {
  experiments: Experiment[]
  histories: HistoryRow[]
  reference: PrimaryRow[]
  skills?: Row[]
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Request failed (${res.status})`)
  }
  return body as T
}

export const SCORER_NAMES: Record<string, string> = {
  keyword_overlap: 'Matching skill words',
  sbert_document: 'Whole resume vs whole job (meaning)',
  sbert_requirements: 'Each requirement vs its closest line',
  cross_requirements: 'Re-ranking the closest lines',
  nli_coverage: 'Checking a line proves the requirement',
  combined: 'All steps combined (our checker)',
  random_baseline: 'Baseline: random guessing',
  majority_class: 'Baseline: always guess the most common answer',
}

export const BASELINES = ['random_baseline', 'majority_class']

export const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

export const pct = (v: unknown) => (isNum(v) ? `${Math.round(v * 100)}%` : '-')

export const num = (v: unknown, digits = 2) => (isNum(v) ? v.toFixed(digits) : '-')

export const signed = (v: number, digits = 2) => `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`
