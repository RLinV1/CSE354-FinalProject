import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import results from '../e2e/fixtures/results.json'
import App from './App'
import { mockFetch } from './test/mockFetch'

describe('App shell', () => {
  it('has the title and navigation, with no footer or logo mark', () => {
    mockFetch({})
    render(
      <MemoryRouter>
        <App />
      </MemoryRouter>,
    )
    expect(screen.getByRole('link', { name: 'Resume ATS Analyzer' })).toBeInTheDocument()
    const nav = screen.getByRole('navigation')
    expect(nav).toHaveTextContent('Analyze')
    expect(nav).toHaveTextContent('Results')
    expect(nav).toHaveTextContent('Experiments')
    expect(screen.queryByRole('contentinfo')).not.toBeInTheDocument()
    expect(document.querySelector('.brand-mark')).toBeNull()
    expect(screen.getByRole('button', { name: 'Analyze' })).toBeInTheDocument()
  })

  it('routes to the results page', async () => {
    mockFetch({ '/api/results': { body: results } })
    render(
      <MemoryRouter initialEntries={['/results']}>
        <App />
      </MemoryRouter>,
    )
    expect(await screen.findByRole('heading', { name: 'Model results' })).toBeInTheDocument()
  })
})
