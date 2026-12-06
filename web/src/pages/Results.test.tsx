import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import experiments from '../../e2e/fixtures/experiments.json'
import results from '../../e2e/fixtures/results.json'
import { mockFetch } from '../test/mockFetch'
import Results from './Results'

describe('Results page', () => {

  it('lists every model we tried with its scores', async () => {
    const third = { name: 'pipeline_8gb', title: 'Our pipeline with the 8 GB model set', why: '', job_blind: false, macro_f1: 0.3611, roc_auc: 0.5393, round: 3 }
    mockFetch({ '/api/results': { body: results }, '/api/experiments': { body: { ...experiments, experiments: [...experiments.experiments, third] } } })
    render(<Results />)
    const all = await screen.findByRole('table', { name: 'All models we tried' })
    const row = (title: RegExp) => within(all).getByText(title).closest('tr')!
    expect(row(/Small AI model trained on our data/)).toHaveTextContent('Experiment 2')
    expect(row(/Small AI model trained on our data/)).toHaveTextContent('0.452')
    expect(row(/Word-count model, resume only/)).toHaveTextContent('Experiment 1')
    expect(row(/8 GB model set/)).toHaveTextContent('Experiment 3')
    expect(within(all).getByRole('columnheader', { name: 'Score' })).toBeInTheDocument()
    expect(within(all).getByRole('columnheader', { name: 'Good beats bad' })).toBeInTheDocument()
    expect(within(all).queryByRole('columnheader', { name: /Hand-written/ })).not.toBeInTheDocument()
  })
  it('tells the user to run the evaluation when no results exist', async () => {
    mockFetch({ '/api/results': { body: Object.fromEntries(Object.keys(results).map((k) => [k, k === 'available' ? false : null])) } })
    render(<Results />)
    expect(await screen.findByText(/uv run ats evaluate/)).toBeInTheDocument()
  })

  it('shows headline metrics with deltas against the baselines', async () => {
    mockFetch({ '/api/results': { body: results } })
    render(<Results />)
    const headline = await screen.findByRole('region', { name: 'How good is the final model?' })
    const card = (name: string) => within(headline).getByRole('group', { name })
    expect(within(card('Right answers')).getByText('43%')).toBeInTheDocument()
    expect(within(card('Right answers')).getByText('-6 pts vs always saying No Fit')).toBeInTheDocument()
    expect(within(card('Score')).getByText('0.39')).toBeInTheDocument()
    expect(within(card('Score')).getByText('+0.09 vs random')).toBeInTheDocument()
    expect(within(card('Good beats bad')).getByText('+0.09 vs coin flip')).toBeInTheDocument()
    expect(headline).not.toHaveTextContent(/Spearman|macro-F1|ROC-AUC/)
    expect(headline).toHaveTextContent('tested on 1759 pairs it never saw')
    expect(headline).toHaveTextContent('The trained models are on the Experiments page')
    expect(headline).toHaveTextContent('so Score is the fairer number')
    expect(screen.getByText('What do these numbers mean?')).toBeInTheDocument()
  })

  it('drops the baseline note when accuracy beats always guessing', async () => {
    const primary = results.primary.map((r) => (r.scorer === 'combined' ? { ...r, accuracy: 0.6 } : r))
    mockFetch({ '/api/results': { body: { ...results, primary } } })
    render(<Results />)
    const headline = await screen.findByRole('region', { name: 'How good is the final model?' })
    expect(within(headline).getByText('+11 pts vs always saying No Fit')).toBeInTheDocument()
    expect(headline).not.toHaveTextContent('so Score is the fairer number')
  })

  it('renders the comparison, confusion matrix and run details, with no hand-written section', async () => {
    mockFetch({ '/api/results': { body: results } })
    render(<Results />)
    const comparison = await screen.findByRole('region', { name: 'Which step helps the most?' })
    expect(within(comparison).getByText('Baseline: always guess the most common answer')).toBeInTheDocument()
    expect(within(comparison).getByText('Share of requirements with a strong match')).toBeInTheDocument()
    await userEvent.setup().click(within(comparison).getByRole('radio', { name: 'Good beats bad' }))
    expect(comparison).toHaveTextContent('how often the Good Fit gets the higher score')
    const confusion = screen.getByRole('region', { name: 'Where does it go wrong?' })
    expect(within(confusion).getByText('462')).toBeInTheDocument()
    expect(within(confusion).getByRole('columnheader', { name: /^Real label . Pipeline said$/ })).toBeInTheDocument()
    expect(confusion).toHaveTextContent('No Fit: 54%, Potential Fit: 21%, Good Fit: 42%')
    expect(screen.queryByRole('region', { name: /Hand-written/ })).not.toBeInTheDocument()
    const other = screen.getByRole('region', { name: 'Other checks' })
    expect(within(other).queryByText('How the requirement is worded for the pipeline')).not.toBeInTheDocument()
    expect(within(other).queryByText('Ranking resumes for each job')).not.toBeInTheDocument()
    expect(within(other).getByText("Finding skills vs the dataset's skill list")).toBeInTheDocument()
    expect(within(other).queryByText('Hand-labeled requirement pairs')).not.toBeInTheDocument()
    expect(screen.getByText('Run details')).toBeInTheDocument()
  })
})
