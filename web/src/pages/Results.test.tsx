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
    expect(within(all).getByRole('columnheader', { name: 'Score' })).toBeInTheDocument()
    expect(within(all).getByRole('columnheader', { name: 'Good beats bad' })).toBeInTheDocument()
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

  it('renders the comparison, confusion matrix, synthetic checks and run details', async () => {
    mockFetch({ '/api/results': { body: results } })
    render(<Results />)
    const comparison = await screen.findByRole('region', { name: 'Which step helps the most?' })
    expect(within(comparison).getByText('Baseline: always guess the most common answer')).toBeInTheDocument()
    expect(within(comparison).getByText('Checking a line proves the requirement')).toBeInTheDocument()
    await userEvent.setup().click(within(comparison).getByRole('radio', { name: 'Good beats bad' }))
    expect(comparison).toHaveTextContent('how often the Good Fit gets the higher score')
    const confusion = screen.getByRole('region', { name: 'Where does it go wrong?' })
    expect(within(confusion).getByText('462')).toBeInTheDocument()
    expect(within(confusion).getByRole('columnheader', { name: /^Real label . Checker said$/ })).toBeInTheDocument()
    expect(confusion).toHaveTextContent('No Fit: 54%, Potential Fit: 21%, Good Fit: 42%')
    const synthetic = screen.getByRole('region', { name: 'Hand-written resumes with known answers' })
    expect(within(synthetic).getByText('11 of 15')).toBeInTheDocument()
    expect(within(synthetic).getByText('62%')).toBeInTheDocument()
    expect(within(synthetic).getByText('70%')).toBeInTheDocument()
    expect(within(synthetic).getAllByText('registered_nurse_potential.txt').length).toBeGreaterThan(0)
    const pairs = within(synthetic).getByRole('table', { name: 'Synthetic pairs' })
    expect(within(pairs).getByRole('columnheader', { name: 'Checker said' })).toBeInTheDocument()
    expect(within(synthetic).getByRole('table', { name: 'Requirement status: expected vs predicted' })).toBeInTheDocument()
    expect(screen.getByText('Every requirement with its evidence')).toBeInTheDocument()
    const other = screen.getByRole('region', { name: 'Other checks' })
    expect(within(other).getByText('How the requirement is worded for the checker')).toBeInTheDocument()
    expect(within(other).getByText('Ranking resumes for each job')).toBeInTheDocument()
    expect(within(other).queryByText('Hand-labeled requirement pairs')).not.toBeInTheDocument()
    expect(screen.getByText('Run details')).toBeInTheDocument()
  })
})
