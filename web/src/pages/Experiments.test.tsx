import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import data from '../../e2e/fixtures/experiments.json'
import { mockFetch } from '../test/mockFetch'
import Experiments from './Experiments'

describe('Experiments page', () => {
  it('lists experiments with the baselines as reference rows', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    for (const name of [
      'Baseline: random guessing',
      'Baseline: always guess the most common answer',
      'Word-count model, resume only',
    ]) {
      expect(within(table).getByText(name)).toBeInTheDocument()
    }
    expect(within(table).queryByText('Our pipeline in the app (MiniLM)')).not.toBeInTheDocument()
    const best = within(table).getByText('Best').closest('tr')!
    expect(best).toHaveTextContent('Large AI model trained on our data')
    expect(best).toHaveTextContent('0.487')
  })

  it('shows the old split as a separate table of earlier results', async () => {
    const unscored = { name: 'skill_extractors', title: 'Skill finding', why: '', macro_f1: null, roc_auc: null, round: 2, date: null }
    mockFetch({ '/api/experiments': { body: { ...data, old_split: [...data.old_split, unscored] } } })
    render(<Experiments />)
    const main = await screen.findByRole('table', { name: 'Experiments' })
    expect(within(main).queryByText('ModernBERT-large NLI trained on our data')).not.toBeInTheDocument()
    expect(within(main).queryByRole('columnheader', { name: /new resumes/ })).not.toBeInTheDocument()
    const section = screen.getByRole('region', { name: 'Earlier results: old split' })
    expect(section).toHaveTextContent('also appeared in training')
    const old = within(section).getByRole('table', { name: 'Old split results' })
    expect(within(old).queryByText('ModernBERT-large NLI trained on our data')).not.toBeInTheDocument()
    expect(within(old).queryByText('Skill finding')).not.toBeInTheDocument()
    const rows = within(old).getAllByRole('row').slice(1)
    expect(rows[0]).toHaveTextContent('Pipeline, MiniLM, NLI decides')
    expect(rows[0]).toHaveTextContent('Experiment 1')
  })

  it('has no lessons or score guide sections', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    await screen.findByRole('table', { name: 'Experiments' })
    expect(screen.queryByRole('region', { name: 'What we learned' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'How to read the scores' })).not.toBeInTheDocument()
  })

  it('never calls a job-blind experiment the best, even when it scores highest', async () => {
    const experiments = data.experiments.filter((e) => ['tfidf_resume', 'tfidf_both', 'stacked_scores'].includes(e.name))
    mockFetch({ '/api/experiments': { body: { ...data, experiments, histories: [] } } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    expect(within(table).getByText('Best').closest('tr')).toHaveTextContent('Word-count model, resume and job')
    expect(within(table).getByText('ignores job').closest('tr')).toHaveTextContent('Word-count model, resume only')
    expect(screen.queryByRole('region', { name: 'Training curves' })).not.toBeInTheDocument()
  })

  it('shows the job-swap drop and the job-swap test', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    expect(within(table).getByRole('columnheader', { name: /Drop with wrong job/ })).toHaveAttribute('title')
    const row = (title: string) => within(table).getByText(title).closest('tr')!
    expect(row('Word-count model, resume only')).toHaveTextContent('+0.00')
    expect(row('Small AI model trained on our data (MiniLM, 22M parameters)')).toHaveTextContent('+0.05')
    expect(row('Our pipeline with learned weights').lastElementChild).toHaveTextContent(/^-$/)
    const swap = screen.getByRole('region', { name: 'Wrong-job test' })
    expect(swap).toHaveTextContent('swap in a random other job ad')
  })

  it('marks the classifier and pipeline the Analyze page runs', async () => {
    mockFetch({ '/api/experiments': { body: { ...data, in_app: ['finetune_minilm', 'stacked_scores'] } } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    const row = (title: string) => within(table).getByText(title).closest('tr')!
    expect(within(row('Small AI model trained on our data (MiniLM, 22M parameters)')).getByText('In the app')).toBeInTheDocument()
    expect(within(row('Our pipeline with learned weights')).getByText('In the app')).toBeInTheDocument()
    expect(within(table).getAllByText('In the app')).toHaveLength(2)
  })

  it('shows precision and recall, with a dash where not measured', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    expect(within(table).getByRole('columnheader', { name: /Precision/ })).toBeInTheDocument()
    expect(within(table).getByRole('columnheader', { name: /Recall/ })).toBeInTheDocument()
    const row = within(table).getByText('Word-count model, resume and job').closest('tr')!
    expect(row).toHaveTextContent('0.531')
    expect(row).toHaveTextContent('0.443')
    const lookup = within(table).getByText('Shortcut: guess from the resume alone').closest('tr')!
    expect(within(lookup).getAllByText('-').length).toBeGreaterThanOrEqual(2)
  })

  it('shows a training curve per fine-tuned experiment', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const curves = await screen.findByRole('region', { name: 'Training curves' })
    expect(within(curves).getByRole('heading', { name: 'Small AI model trained on our data (MiniLM, 22M parameters)' })).toBeInTheDocument()
    expect(within(curves).getByRole('heading', { name: /Large AI model/ })).toBeInTheDocument()
    expect(within(curves).getByText(/Validation-set score after each pass/)).toBeInTheDocument()
    expect(within(curves).getAllByText(/Best validation score after pass/).length).toBeGreaterThan(0)
    expect(within(curves).queryByText(/practice/i)).not.toBeInTheDocument()
  })

  it('explains how the numbers are made, each column, and each row in plain words', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    const all = screen.getByRole('region', { name: 'All experiments' })
    expect(all).toHaveTextContent('never saw while learning')
    expect(within(table).getByRole('columnheader', { name: /Score.*guessing/ })).toBeInTheDocument()
    expect(within(table).getByRole('columnheader', { name: /Good beats bad.*coin flip/ })).toBeInTheDocument()
    expect(within(table).queryByRole('columnheader', { name: /Hand-written/ })).not.toBeInTheDocument()
    expect(within(table).getByRole('columnheader', { name: /Drop with wrong job.*random wrong job ad.*uses the job ad.*ignores the job ad/ })).toBeInTheDocument()
    expect(within(table).queryByRole('columnheader', { name: /Spearman|Accuracy|macro-F1|ROC-AUC/ })).not.toBeInTheDocument()
    const row = within(table).getByText('Word-count model, resume only').closest('tr')!
    expect(row).toHaveTextContent('Learns which resume words go with each answer. Never sees the job.')
  })

  it('shows clearly what experiments 1, 2 and 3 were, side by side', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const versus = await screen.findByRole('table', { name: 'Experiment 1 vs 2 vs 3' })
    expect(within(versus).getByRole('columnheader', { name: /Experiment 3/ })).toBeInTheDocument()
    const row = (label: string) => within(versus).getByRole('rowheader', { name: label }).closest('tr')!
    expect(row('Step 2: find candidate lines')).toHaveTextContent('all-MiniLM-L6-v2')
    expect(row('Step 2: find candidate lines')).toHaveTextContent('BGE-large')
    expect(row('Step 2: find candidate lines')).not.toHaveTextContent('MPNet')
    expect(row('Step 3: re-rank the lines')).toHaveTextContent('Qwen3 re-ranker')
    expect(row('Step 3: re-rank the lines')).not.toHaveTextContent('mxbai')
    expect(row('How it was tested')).toHaveTextContent('The app runs this pipeline.')
    expect(row('How it was tested')).toHaveTextContent('Old split only: one model swapped at a time')
    expect(row('Step 4: decide strong, partial or missing')).toHaveTextContent('Re-ranker score and two cut-offs')
    expect(row('Trained classifier')).toHaveTextContent('BGE-reranker scored best, so the app uses it')
    expect(screen.getByText(/Step 4 used to run an NLI model/)).toBeInTheDocument()
    expect(row('Trained classifier')).toHaveTextContent('ModernBERT-large NLI')
    const first = screen.getByRole('region', { name: 'Experiment 1: small starting models' })
    const firstTable = within(first).getByRole('table', { name: 'Experiment 1 results' })
    expect(within(firstTable).getByText(/Large AI model trained on our data/).closest('tr')).toHaveTextContent('0.487')
    expect(within(firstTable).queryByText(/Pipeline sample/)).not.toBeInTheDocument()
    const main = screen.getByRole('table', { name: 'Experiments' })
    expect(within(main).getByText('Word-count model, resume only').closest('tr')).toHaveTextContent('Experiment 1')
    expect(within(main).getByText(/Small AI model trained/).closest('tr')).toHaveTextContent('Experiment 2')
  })

  it('shows experiment 2 trained models and skill finding, with no model swaps', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const section = await screen.findByRole('region', { name: 'Experiment 2: stronger models' })
    expect(section).not.toHaveTextContent(/swap/i)
    expect(within(section).queryByRole('table', { name: 'Pipeline model swaps' })).not.toBeInTheDocument()
    const tuned = within(section).getByRole('table', { name: 'Fine-tuned classifiers' })
    const minilm = within(tuned).getByText('cross-encoder/ms-marco-MiniLM-L6-v2').closest('tr')!
    expect(minilm).toHaveTextContent('Every weight')
    expect(minilm).toHaveTextContent('Small AI model trained on our data')
    expect(minilm).toHaveTextContent('0.452')
    expect(within(tuned).queryByText('cross-encoder/nli-deberta-v3-base')).not.toBeInTheDocument()
    const skills = within(section).getByRole('table', { name: 'Skill finding' })
    expect(within(skills).getByText('Our skill list (spaCy)').closest('tr')).toHaveTextContent('0.561')
    expect(within(skills).getByText('JobBERT skill model')).toBeInTheDocument()
    expect(section).toHaveTextContent('Our skill list beats both skill-finding models')
    expect(section).toHaveTextContent('all in capitals')
    expect(section).toHaveTextContent('only finds skills it already knows')
    const main = screen.getByRole('table', { name: 'Experiments' })
    expect(within(main).queryByText(/Pipeline sample/)).not.toBeInTheDocument()
  })

  it('says which parts of experiment 2 have not run yet', async () => {
    mockFetch({ '/api/experiments': { body: { ...data, skills: [] } } })
    render(<Experiments />)
    const section = await screen.findByRole('region', { name: /^Experiment 2/ })
    expect(section).toHaveTextContent('Not run yet: skill finding.')
  })

  it('shows experiment 3 on its own, kept out of experiments 1 and 2', async () => {
    const third = [
      { name: 'pipeline_8gb', title: 'Our pipeline with the 8 GB model set', why: '', job_blind: false, macro_f1: 0.3611, roc_auc: 0.5393, round: 3 },
      { name: 'screen_cross_qwen3', title: 'Pipeline sample: step 3 with the Qwen3 re-ranker', why: '', job_blind: false, macro_f1: 0.3662, roc_auc: 0.5028, round: 3 },
    ]
    mockFetch({ '/api/experiments': { body: { ...data, experiments: [...data.experiments, ...third] } } })
    render(<Experiments />)
    const section = await screen.findByRole('region', { name: /^Experiment 3/ })
    expect(section).toHaveTextContent('model-upgrade-8gb-v2')
    const table = within(section).getByRole('table', { name: 'Experiment 3 results' })
    expect(within(table).getByText('Our pipeline with the 8 GB model set').closest('tr')).toHaveTextContent('0.361')
    expect(within(table).getByText(/step 3 with the Qwen3 re-ranker/).closest('tr')).toHaveTextContent('0.366')
    const first = screen.getByRole('table', { name: 'Experiment 1 results' })
    expect(within(first).queryByText(/8 GB/)).not.toBeInTheDocument()
    expect(screen.queryByRole('table', { name: 'Pipeline model swaps' })).not.toBeInTheDocument()
    const main = screen.getByRole('table', { name: 'Experiments' })
    expect(within(main).getByText('Our pipeline with the 8 GB model set').closest('tr')).toHaveTextContent('Experiment 3')
  })

  it('explains how to produce experiments when there are none', async () => {
    mockFetch({ '/api/experiments': { body: { experiments: [], histories: [], reference: [] } } })
    render(<Experiments />)
    expect(await screen.findByText(/uv run ats experiment/)).toBeInTheDocument()
  })
})
