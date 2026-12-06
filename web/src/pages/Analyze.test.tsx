import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import presets from '../../e2e/fixtures/presets.json'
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
    expect(within(cards).getAllByText('strong match')).toHaveLength(3)
    expect(within(cards).getAllByText('relevance 0.96')).toHaveLength(1)
    expect(screen.getByRole('group', { name: 'Strong matches' })).toHaveTextContent('3 of 6')
    expect(screen.queryByText(/backs it up/)).not.toBeInTheDocument()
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

const [priya, marcus, , grace] = presets.resumes
const [dataJob, nurseJob] = presets.jobs

async function openLibrary(name: 'resumes' | 'job descriptions') {
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: `Browse sample ${name}` }))
  const dialog = await screen.findByRole('dialog', { name: `Sample ${name}` })
  return { user, dialog }
}

describe('Sample library', () => {
  it('previews a sample resume in a readable layout before using it', async () => {
    const fetch = mockFetch({ '/api/presets': { body: presets } })
    render(<Analyze />)
    const { user, dialog } = await openLibrary('resumes')
    const preview = await within(dialog).findByRole('article', { name: priya.title })
    expect(within(preview).getByRole('heading', { name: 'Experience' })).toBeInTheDocument()
    expect(within(preview).getByText('Mentored two junior engineers through weekly code reviews').tagName).toBe('LI')
    expect(within(dialog).getByRole('radio', { name: /Priya Raman/ })).toBeChecked()
    expect(within(dialog).getByRole('radio', { name: /Marcus Bell/ })).toHaveAccessibleName(/Potential Fit/)

    await user.click(within(dialog).getByRole('radio', { name: /Grace Okafor/ }))
    expect(within(dialog).getByRole('article', { name: grace.title })).toHaveTextContent('Registered Nurse')
    await user.click(within(dialog).getByRole('button', { name: 'Use this resume' }))

    expect(screen.getByLabelText('Resume text')).toHaveValue(grace.text)
    expect(screen.getByLabelText('Job description text')).toHaveValue('')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(fetch).toHaveBeenCalledTimes(1)
  })

  it('fills both inputs with a resume and its job, ready to analyze', async () => {
    const fetch = mockFetch({ '/api/presets': { body: presets }, '/api/analyze': { body: report } })
    render(<Analyze />)
    const { user, dialog } = await openLibrary('resumes')
    await user.click(await within(dialog).findByRole('radio', { name: /Marcus Bell/ }))
    await user.click(within(dialog).getByRole('button', { name: 'Use resume and its job' }))
    expect(screen.getByLabelText('Resume text')).toHaveValue(marcus.text)
    expect(screen.getByLabelText('Job description text')).toHaveValue(dataJob.text)

    await user.click(screen.getByRole('button', { name: 'Analyze' }))
    expect(await screen.findByText('68.3')).toBeInTheDocument()
    expect(JSON.parse(fetch.mock.calls[1][1]?.body as string)).toEqual({ resume: marcus.text, job: dataJob.text })
  })

  it('previews and picks a sample job description, loading the library once', async () => {
    const fetch = mockFetch({ '/api/presets': { body: presets } })
    render(<Analyze />)
    const { user, dialog } = await openLibrary('job descriptions')
    await user.click(await within(dialog).findByRole('radio', { name: /Registered Nurse/ }))
    const preview = within(dialog).getByRole('article', { name: nurseJob.title })
    expect(within(preview).getByRole('heading', { name: 'Requirements' })).toBeInTheDocument()
    expect(within(preview).getAllByRole('listitem').length).toBeGreaterThan(3)
    await user.click(within(dialog).getByRole('button', { name: 'Use this job description' }))
    expect(screen.getByLabelText('Job description text')).toHaveValue(nurseJob.text)

    const again = await openLibrary('resumes')
    await again.user.click(within(again.dialog).getByRole('button', { name: 'Close' }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Resume text')).toHaveValue('')
    expect(fetch).toHaveBeenCalledTimes(1)
  })

  it('shows why the library could not load', async () => {
    mockFetch({ '/api/presets': { status: 500, body: { detail: 'Samples folder is missing.' } } })
    render(<Analyze />)
    const { dialog } = await openLibrary('resumes')
    expect(await within(dialog).findByRole('alert')).toHaveTextContent('Samples folder is missing.')
    expect(within(dialog).queryByRole('button', { name: 'Use this resume' })).not.toBeInTheDocument()
  })
})
