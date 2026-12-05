import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import report from '../../e2e/fixtures/report.json'
import { mockFetch } from '../test/mockFetch'
import Analyze from './Analyze'

async function fillAndAnalyze(resume: string, job: string) {
  const user = userEvent.setup()
  if (resume) await user.type(screen.getByLabelText('Resume text'), resume)
  if (job) await user.type(screen.getByLabelText('Job description text'), job)
  await user.click(screen.getByRole('button', { name: 'Analyze' }))
  return user
}

describe('Analyze page', () => {
  it('names both empty inputs and does not call the API', async () => {
    const fetch = mockFetch({})
    render(<Analyze />)
    await fillAndAnalyze('', '')
    expect(screen.getByText('Resume is empty. Paste text or upload a file.')).toBeInTheDocument()
    expect(screen.getByText('Job description is empty. Paste text or upload a file.')).toBeInTheDocument()
    expect(fetch).not.toHaveBeenCalled()
  })

  it('names only the empty input', async () => {
    const fetch = mockFetch({})
    render(<Analyze />)
    await fillAndAnalyze('Python developer', '   ')
    expect(screen.queryByText(/Resume is empty/)).not.toBeInTheDocument()
    expect(screen.getByText('Job description is empty. Paste text or upload a file.')).toBeInTheDocument()
    expect(fetch).not.toHaveBeenCalled()
  })

  it('shows an upload error inline', async () => {
    mockFetch({ '/api/document': { status: 400, body: { detail: 'Could not read text from this PDF.' } } })
    render(<Analyze />)
    const user = userEvent.setup()
    await user.upload(
      screen.getByLabelText('Upload resume (.txt or .pdf)'),
      new File(['%PDF'], 'resume.pdf', { type: 'application/pdf' }),
    )
    expect(await screen.findByText('Could not read text from this PDF.')).toBeInTheDocument()
  })

  it('puts uploaded text into the editable textarea', async () => {
    const fetch = mockFetch({ '/api/document': { body: { text: 'Senior engineer with Python' } } })
    render(<Analyze />)
    const user = userEvent.setup()
    await user.upload(
      screen.getByLabelText('Upload job description (.txt or .pdf)'),
      new File(['job'], 'job.txt', { type: 'text/plain' }),
    )
    expect(await screen.findByDisplayValue('Senior engineer with Python')).toBe(
      screen.getByLabelText('Job description text'),
    )
    const body = fetch.mock.calls[0][1]?.body as FormData
    expect((body.get('file') as File).name).toBe('job.txt')
  })

  it('renders the report with the trained classifier', async () => {
    const fetch = mockFetch({ '/api/analyze': { body: report } })
    render(<Analyze />)
    await fillAndAnalyze('Python developer', 'Need Python')
    expect(await screen.findByText('68.3')).toBeInTheDocument()
    expect(JSON.parse(fetch.mock.calls[0][1]?.body as string)).toEqual({
      resume: 'Python developer',
      job: 'Need Python',
    })
    expect(screen.getByText('out of 100')).toBeInTheDocument()
    expect(screen.getByText('Requirement-based score')).toBeInTheDocument()
    expect(screen.getByText('3 of 6')).toBeInTheDocument()
    const trained = screen.getByRole('region', { name: 'Trained DeBERTa classifier' })
    expect(within(trained).getByRole('group', { name: 'Prediction' })).toHaveTextContent('Potential Fit')
    expect(within(trained).getByText('52%')).toBeInTheDocument()
    const cards = screen.getByRole('list', { name: 'Requirements' })
    expect(within(cards).getAllByRole('listitem')).toHaveLength(6)
    expect(within(cards).getAllByText('covered')).toHaveLength(3)
    expect(within(cards).getByText('missing')).toBeInTheDocument()
    expect(within(cards).getByText('Designed PostgreSQL schemas and tuned slow SQL queries')).toBeInTheDocument()
    expect(within(screen.getByRole('table', { name: 'Requirement scores' })).getByText('0.96')).toBeInTheDocument()
    const missing = screen.getByRole('list', { name: 'Missing qualifications' })
    expect(within(missing).getByText('terraform')).toBeInTheDocument()
    const download = screen.getByRole('link', { name: 'Download JSON report' })
    expect(download).toHaveAttribute('download', 'ats_report.json')
    expect(decodeURIComponent(download.getAttribute('href') ?? '')).toContain('"overall_score": 68.33')
  })

  it('omits the trained classifier when trained_fit is null', async () => {
    mockFetch({ '/api/analyze': { body: { ...report, trained_fit: null } } })
    render(<Analyze />)
    await fillAndAnalyze('Python developer', 'Need Python')
    expect(await screen.findByText('68.3')).toBeInTheDocument()
    expect(screen.queryByText('Trained DeBERTa classifier')).not.toBeInTheDocument()
  })

  it('shows the API error detail', async () => {
    mockFetch({ '/api/analyze': { status: 400, body: { detail: 'Resume is empty. Paste text or upload a file.' } } })
    render(<Analyze />)
    await fillAndAnalyze('x', 'y')
    expect(await screen.findByRole('alert')).toHaveTextContent('Resume is empty. Paste text or upload a file.')
  })
})

describe('Inputs', () => {
  it('offers paste and upload but no sample library', () => {
    render(<Analyze />)
    expect(screen.queryByRole('button', { name: /Browse sample/ })).not.toBeInTheDocument()
    expect(screen.getByLabelText('Upload resume (.txt or .pdf)')).toBeInTheDocument()
  })
})
