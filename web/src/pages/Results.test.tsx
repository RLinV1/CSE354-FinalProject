import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import experiments from '../../e2e/fixtures/experiments.json'
import results from '../../e2e/fixtures/results.json'
import { mockFetch } from '../test/mockFetch'
import Results from './Results'

describe('Results page', () => {

  it('lists every model we tried with its scores', async () => {
    mockFetch({ '/api/results': { body: results }, '/api/experiments': { body: experiments } })
    render(<Results />)
    const all = await screen.findByRole('table', { name: 'All models we tried' })
    const row = (title: RegExp) => within(all).getByText(title).closest('tr')!
    expect(row(/Small AI model trained on our data/)).toHaveTextContent('Experiment 2')
    expect(row(/Small AI model trained on our data/)).toHaveTextContent('0.452')
    expect(row(/Word-count model, resume only/)).toHaveTextContent('Experiment 1')
    expect(within(all).getByText(/current models/)).toBeInTheDocument()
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
    expect(within(card('Accuracy')).getByText('43%')).toBeInTheDocument()
    expect(within(card('Accuracy')).getByText('-6 pts vs always guessing')).toBeInTheDocument()
    expect(within(card('Overall (macro-F1)')).getByText('0.39')).toBeInTheDocument()
    expect(within(card('Overall (macro-F1)')).getByText('+0.09 vs random')).toBeInTheDocument()
    expect(within(card('Good above bad (ROC-AUC)')).getByText('+0.09 vs coin flip')).toBeInTheDocument()
    expect(within(card('Order (Spearman)')).getByText('+0.14 vs no relation')).toBeInTheDocument()
    expect(headline).toHaveTextContent('1759 held-out test pairs')
    expect(headline).toHaveTextContent('The trained AI model is scored on the Experiments page')
    expect(headline).toHaveTextContent('That baseline never predicts Potential or Good Fit')
    expect(screen.getByText('What do these numbers mean?')).toBeInTheDocument()
  })

  it('drops the baseline note when accuracy beats always guessing', async () => {
    const primary = results.primary.map((r) => (r.scorer === 'combined' ? { ...r, accuracy: 0.6 } : r))
    mockFetch({ '/api/results': { body: { ...results, primary } } })
    render(<Results />)
    const headline = await screen.findByRole('region', { name: 'How good is the final model?' })
    expect(within(headline).getByText('+11 pts vs always guessing')).toBeInTheDocument()
    expect(headline).not.toHaveTextContent('That baseline never predicts')
  })

  it('renders the comparison, confusion matrix, synthetic checks and run details', async () => {
    mockFetch({ '/api/results': { body: results } })
    render(<Results />)
    const comparison = await screen.findByRole('region', { name: 'Which model adds the most?' })
    expect(within(comparison).getByText('Baseline: always guess the most common answer')).toBeInTheDocument()
    await userEvent.setup().click(within(comparison).getByRole('radio', { name: 'Good above bad (ROC-AUC)' }))
    expect(comparison).toHaveTextContent('how often the Good Fit gets the higher score')
    const confusion = screen.getByRole('region', { name: 'Where does it go wrong?' })
    expect(within(confusion).getByText('462')).toBeInTheDocument()
    expect(confusion).toHaveTextContent('No Fit: 54%, Potential Fit: 21%, Good Fit: 42%')
    const synthetic = screen.getByRole('region', { name: 'Hand-written resumes with known answers' })
    expect(within(synthetic).getByText('11 of 15')).toBeInTheDocument()
    expect(within(synthetic).getByText('62%')).toBeInTheDocument()
    expect(within(synthetic).getByText('70%')).toBeInTheDocument()
    expect(within(synthetic).getAllByText('registered_nurse_potential.txt').length).toBeGreaterThan(0)
    expect(within(synthetic).getByRole('table', { name: 'Requirement status: expected vs predicted' })).toBeInTheDocument()
    expect(screen.getByText('Every requirement with its evidence')).toBeInTheDocument()
    const other = screen.getByRole('region', { name: 'Other checks' })
    expect(within(other).getByText('Evidence checker: how the requirement is worded')).toBeInTheDocument()
    expect(within(other).getByText('Ranking candidates per job (NDCG@10)')).toBeInTheDocument()
    expect(within(other).queryByText('Hand-labeled requirement pairs')).not.toBeInTheDocument()
    expect(screen.getByText('Run details')).toBeInTheDocument()
  })
})
