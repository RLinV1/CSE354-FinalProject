import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import data from '../../e2e/fixtures/experiments.json'
import { mockFetch } from '../test/mockFetch'
import Experiments from './Experiments'

describe('Experiments page', () => {
  it('lists experiments with the zero-shot scorer and baselines as reference rows', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    for (const name of [
      'Our pipeline, untrained (zero-shot)',
      'Baseline: random guessing',
      'Baseline: always guess the most common answer',
      'Word-count model, resume only',
      'Our pipeline with a bigger evidence checker (DeBERTa-v3)',
    ]) {
      expect(within(table).getByText(name)).toBeInTheDocument()
    }
    const nli = within(table).getByText('Our pipeline with a bigger evidence checker (DeBERTa-v3)').closest('tr')!
    expect(within(nli).getByText('80%')).toBeInTheDocument()
    expect(within(nli).getAllByText('-').length).toBeGreaterThanOrEqual(5)
    const best = within(table).getByText('Best').closest('tr')!
    expect(best).toHaveTextContent('Large AI model trained on our data')
    expect(best).toHaveTextContent('0.487')
  })

  it('writes what we learned from the data', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const learned = await screen.findByRole('region', { name: 'What we learned' })
    expect(learned).toHaveTextContent(
      'The best model that reads the job is Large AI model trained on our data (DeBERTa-v3, 184M parameters). Its overall score (macro-F1) is 0.49, +0.10 over our untrained pipeline (0.39).',
    )
    expect(learned).toHaveTextContent(
      'A shortcut that never reads the job (Word-count model, resume only) scores 0.44. So in this dataset the answer mostly depends on the resume, not the job',
    )
    expect(learned).toHaveTextContent(
      'Large AI model trained on our data (DeBERTa-v3, 184M parameters) relies on the job the most: given the wrong job, its overall score falls by 0.12 (0.49 to 0.37).',
    )
    expect(learned).toHaveTextContent('a drop near zero means it ignores the job.')
    expect(learned).toHaveTextContent('gets the most pairs right (87%)')
  })

  it('never calls a job-blind experiment the best, even when it scores highest', async () => {
    const experiments = data.experiments.filter((e) => ['tfidf_resume', 'tfidf_both', 'stacked_scores'].includes(e.name))
    mockFetch({ '/api/experiments': { body: { ...data, experiments, histories: [] } } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    expect(within(table).getByText('Best').closest('tr')).toHaveTextContent('Word-count model, resume and job')
    expect(within(table).getByText('ignores job').closest('tr')).toHaveTextContent('Word-count model, resume only')
    const learned = screen.getByRole('region', { name: 'What we learned' })
    expect(learned).toHaveTextContent('The best model that reads the job is Word-count model, resume and job')
    expect(learned).toHaveTextContent('+0.05 over our untrained pipeline')
    expect(learned).toHaveTextContent('scores 0.44. So in this dataset')
    expect(learned).toHaveTextContent(
      'Word-count model, resume and job relies on the job the most: given the wrong job, its overall score falls by 0.04 (0.44 to 0.39).',
    )
    expect(screen.queryByRole('region', { name: 'Training curves' })).not.toBeInTheDocument()
  })

  it('shows the job-swap drop and the job-swap test', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const table = await screen.findByRole('table', { name: 'Experiments' })
    expect(within(table).getByRole('columnheader', { name: 'Drop with wrong job' })).toHaveAttribute('title')
    const row = (title: string) => within(table).getByText(title).closest('tr')!
    expect(row('Word-count model, resume only')).toHaveTextContent('+0.00')
    expect(row('Small AI model trained on our data (MiniLM, 22M parameters)')).toHaveTextContent('+0.05')
    expect(within(row('Our pipeline with learned weights')).getAllByText('-')).toHaveLength(2)
    const swap = screen.getByRole('region', { name: 'Wrong-job test' })
    expect(swap).toHaveTextContent('give each resume a different, random job description')
  })

  it('shows a training curve per fine-tuned experiment', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const curves = await screen.findByRole('region', { name: 'Training curves' })
    expect(within(curves).getByRole('heading', { name: 'Small AI model trained on our data (MiniLM, 22M parameters)' })).toBeInTheDocument()
    expect(within(curves).getByRole('heading', { name: /Large AI model/ })).toBeInTheDocument()
  })

  it('explains every score in plain words', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const guide = await screen.findByRole('region', { name: 'How to read the scores' })
    expect(guide).toHaveTextContent('Overall score (macro-F1)')
    expect(guide).toHaveTextContent('0.5 is a coin flip')
    const table = await screen.findByRole('table', { name: 'Experiments' })
    expect(within(table).getByRole('columnheader', { name: 'Good above bad (ROC-AUC)' })).toBeInTheDocument()
  })

  it('shows clearly what experiment 1 and experiment 2 were', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const versus = await screen.findByRole('table', { name: 'Experiment 1 vs Experiment 2' })
    const row = (label: string) => within(versus).getByRole('rowheader', { name: label }).closest('tr')!
    expect(row('Step 2: find candidate lines')).toHaveTextContent('all-MiniLM-L6-v2')
    expect(row('Step 2: find candidate lines')).toHaveTextContent('BGE-large')
    expect(row('Step 4: check the evidence')).toHaveTextContent('DeBERTa-v3-large NLI')
    expect(row('Trained classifier')).toHaveTextContent('LoRA')
    const first = screen.getByRole('region', { name: 'Experiment 1: small starting models' })
    const firstTable = within(first).getByRole('table', { name: 'Experiment 1 results' })
    expect(within(firstTable).getByText(/Large AI model trained on our data/).closest('tr')).toHaveTextContent('0.487')
    expect(within(firstTable).queryByText(/Pipeline sample/)).not.toBeInTheDocument()
    const main = screen.getByRole('table', { name: 'Experiments' })
    expect(within(main).getByText('Word-count model, resume only').closest('tr')).toHaveTextContent('Experiment 1')
    expect(within(main).getByText(/Small AI model trained/).closest('tr')).toHaveTextContent('Experiment 2')
  })

  it('shows experiment 2 model by model, one step at a time', async () => {
    mockFetch({ '/api/experiments': { body: data } })
    render(<Experiments />)
    const section = await screen.findByRole('region', { name: 'Experiment 2: stronger models, compared one step at a time' })
    expect(section).toHaveTextContent('changes one model at a time')
    const swaps = within(section).getByRole('table', { name: 'Pipeline model swaps' })
    const nli = within(swaps).getByText(/step 4 with MiniLM NLI/).closest('tr')!
    expect(nli).toHaveTextContent('0.380')
    expect(nli).toHaveTextContent('60%')
    expect(within(swaps).getByText(/current models/).closest('tr')).toHaveTextContent('70%')
    const tuned = within(section).getByRole('table', { name: 'Fine-tuned classifiers' })
    const minilm = within(tuned).getByText('cross-encoder/ms-marco-MiniLM-L6-v2').closest('tr')!
    expect(minilm).toHaveTextContent('Every weight')
    expect(minilm).toHaveTextContent('0.452')
    expect(within(tuned).queryByText('cross-encoder/nli-deberta-v3-base')).not.toBeInTheDocument()
    const skills = within(section).getByRole('table', { name: 'Skill finding' })
    expect(within(skills).getByText('Our skill list (spaCy)').closest('tr')).toHaveTextContent('0.561')
    expect(within(skills).getByText('jjzha/jobbert_skill_extraction')).toBeInTheDocument()
    const main = screen.getByRole('table', { name: 'Experiments' })
    expect(within(main).queryByText(/Pipeline sample/)).not.toBeInTheDocument()
  })

  it('says which parts of experiment 2 have not run yet', async () => {
    const experiments = data.experiments.filter((e) => !e.name.startsWith('screen_'))
    mockFetch({ '/api/experiments': { body: { ...data, skills: [], experiments } } })
    render(<Experiments />)
    const section = await screen.findByRole('region', { name: /^Experiment 2/ })
    expect(within(section).queryByRole('table', { name: 'Pipeline model swaps' })).not.toBeInTheDocument()
    expect(section).toHaveTextContent('Not run yet: pipeline model swaps, skill finding.')
  })

  it('shows experiment 3 apart from the earlier rounds', async () => {
    const base = data.experiments[0]
    const third = [
      {
        ...base,
        name: 'screen_bi_qwen3',
        title: 'Pipeline sample: step 2 with Qwen3-Embedding-0.6B instead of BGE-large',
        macro_f1: 0.41,
        round: 3,
      },
      { ...base, name: 'finetune_modernbert_nli', title: 'ModernBERT-large NLI model', macro_f1: 0.5, round: 3 },
    ]
    mockFetch({ '/api/experiments': { body: { ...data, experiments: [...data.experiments, ...third] } } })
    render(<Experiments />)
    const section = await screen.findByRole('region', { name: 'Experiment 3: 8 GB GPU upgrade' })
    const table = within(section).getByRole('table', { name: 'Experiment 3 results' })
    expect(within(table).getByText(/step 2 with Qwen3-Embedding/).closest('tr')).toHaveTextContent('0.410')
    expect(within(table).getByText('ModernBERT-large NLI model').closest('tr')).toHaveTextContent('0.500')
    const main = screen.getByRole('table', { name: 'Experiments' })
    expect(within(main).getByText('ModernBERT-large NLI model').closest('tr')).toHaveTextContent('Experiment 3')
    const first = screen.getByRole('table', { name: 'Experiment 1 results' })
    expect(within(first).queryByText('ModernBERT-large NLI model')).not.toBeInTheDocument()
  })

  it('explains how to produce experiments when there are none', async () => {
    mockFetch({ '/api/experiments': { body: { experiments: [], histories: [], reference: [] } } })
    render(<Experiments />)
    expect(await screen.findByText(/uv run ats experiment/)).toBeInTheDocument()
  })
})
