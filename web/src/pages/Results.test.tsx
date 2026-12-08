import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import results from '../../e2e/fixtures/results.json'
import { mockFetch } from '../test/mockFetch'
import Results from './Results'

describe('Results page', () => {

  it('tells the user to run the evaluation when no results exist', async () => {
    mockFetch({ '/api/results': { body: Object.fromEntries(Object.keys(results).map((k) => [k, k === 'available' ? false : null])) } })
    render(<Results />)
    expect(await screen.findByText('uv run ats evaluate --no-overlap')).toBeInTheDocument()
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
    const pipeline = within(confusion).getByRole('table', { name: 'Pipeline confusion matrix' })
    expect(within(pipeline).getByText('462')).toBeInTheDocument()
    expect(within(pipeline).getByRole('columnheader', { name: /^Real label . Pipeline said$/ })).toBeInTheDocument()
    expect(within(confusion).queryByRole('table', { name: 'Classifier confusion matrix' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Does the cut-off choice matter?' })).not.toBeInTheDocument()
    expect(confusion).toHaveTextContent('No Fit: 54%, Potential Fit: 21%, Good Fit: 42%')
    expect(screen.queryByRole('region', { name: /Hand-written/ })).not.toBeInTheDocument()
    const other = screen.getByRole('region', { name: 'Other checks' })
    expect(within(other).queryByText('How the requirement is worded for the pipeline')).not.toBeInTheDocument()
    expect(within(other).queryByText('Ranking resumes for each job')).not.toBeInTheDocument()
    expect(within(other).getByText("Finding skills vs the dataset's skill list")).toBeInTheDocument()
    expect(screen.getByText('Run details')).toBeInTheDocument()
  })

  it('shows the classifier confusion matrix and the cut-off grid with the chosen setting', async () => {
    const classifier_confusion = [
      { actual: 'No Fit', 'No Fit': 120, 'Potential Fit': 50, 'Good Fit': 28 },
      { actual: 'Potential Fit', 'No Fit': 40, 'Potential Fit': 41, 'Good Fit': 28 },
      { actual: 'Good Fit', 'No Fit': 35, 'Potential Fit': 30, 'Good Fit': 54 },
    ]
    const tuning_grid = [
      { cover: 0.5, partial: 0.3, train_macro_f1: 0.46, test_macro_f1: 0.4048 },
      { cover: 0.5, partial: 0.05, train_macro_f1: 0.44, test_macro_f1: 0.4015 },
      { cover: 0.6, partial: 0.5, train_macro_f1: 0.45, test_macro_f1: 0.406 },
    ]
    const metadata = { ...results.metadata, config: { cover_threshold: 0.5, partial_threshold: 0.3 } }
    mockFetch({ '/api/results': { body: { ...results, metadata, classifier_confusion, tuning_grid } } })
    render(<Results />)
    const confusion = await screen.findByRole('region', { name: 'Where does it go wrong?' })
    const classifier = within(confusion).getByRole('table', { name: 'Classifier confusion matrix' })
    expect(within(classifier).getByRole('columnheader', { name: /^Real label . Classifier said$/ })).toBeInTheDocument()
    expect(within(classifier).getByText('120')).toBeInTheDocument()
    expect(confusion).toHaveTextContent('No Fit: 61%, Potential Fit: 38%, Good Fit: 45%')
    const grid = screen.getByRole('table', { name: 'Cut-off grid' })
    expect(within(grid).getByRole('columnheader', { name: '0.05' })).toBeInTheDocument()
    expect(within(grid).getByRole('rowheader', { name: '0.6' })).toBeInTheDocument()
    expect(within(grid).getByText('0.405').tagName).toBe('STRONG')
    expect(within(grid).getByText('0.402').tagName).toBe('TD')
    expect(within(grid).getAllByText('-')).toHaveLength(3)
  })
})
