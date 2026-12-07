import { expect, test, type Page } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const fixture = (name: string) => readFileSync(join(import.meta.dirname, 'fixtures', `${name}.json`), 'utf8')

const ROUTES: Record<string, string> = {
  '/api/health': fixture('health'),
  '/api/analyze': fixture('report'),
  '/api/results': fixture('results'),
  '/api/experiments': fixture('experiments'),
  '/api/presets': fixture('presets'),
  '/api/document': JSON.stringify({ text: 'Jordan Lee\nPython, SQL, Docker' }),
}

test.beforeEach(async ({ page }) => {
  await page.route('**/api/**', (route) => {
    const body = ROUTES[new URL(route.request().url()).pathname]
    return body
      ? route.fulfill({ contentType: 'application/json', body })
      : route.fulfill({ status: 404, contentType: 'application/json', body: '{"detail":"Not Found"}' })
  })
})

async function analyze(page: Page) {
  await page.goto('/')
  await page.getByLabel('Resume text').fill('Backend engineer with six years of Python and SQL.')
  await page.getByLabel('Job description text').fill('Requirements:\n- 5+ years of Python development')
  await page.getByRole('button', { name: 'Analyze' }).click()
  await expect(page.getByText('out of 100')).toBeVisible()
}

test('navigates between all three pages', async ({ page }) => {
  await page.goto('/')
  await expect(page).toHaveTitle('Resume ATS Analyzer')
  const nav = page.getByRole('navigation', { name: 'Pages' })
  await nav.getByRole('link', { name: 'Results' }).click()
  await expect(page.getByRole('heading', { name: 'Model results' })).toBeVisible()
  await nav.getByRole('link', { name: 'Experiments' }).click()
  await expect(page.getByRole('heading', { name: 'Experiments', level: 1 })).toBeVisible()
  await nav.getByRole('link', { name: 'Analyze' }).click()
  await expect(page.getByRole('heading', { name: 'Analyze a resume' })).toBeVisible()
  await expect(page.getByRole('contentinfo')).toHaveCount(0)
})

test('analyzes a pasted resume and job', async ({ page }) => {
  await analyze(page)
  await expect(page.getByText('68.3')).toBeVisible()
  await expect(page.getByRole('region', { name: 'Trained DeBERTa classifier' })).toContainText('Potential Fit')
  const cards = page.getByRole('list', { name: 'Requirements' })
  await expect(cards.getByRole('listitem')).toHaveCount(6)
  await expect(cards).toContainText('Designed PostgreSQL schemas and tuned slow SQL queries')
  await expect(page.getByRole('list', { name: 'Missing qualifications' })).toContainText('terraform')
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Download JSON report' }).click()
  expect((await download).suggestedFilename()).toBe('ats_report.json')
})

test('picks a sample resume and its job from the library, then analyzes them', async ({ page }) => {
  const presets = JSON.parse(fixture('presets'))
  let sent: unknown = null
  page.on('request', (r) => {
    if (r.url().includes('/api/analyze')) sent = r.postDataJSON()
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Browse sample resumes' }).click()
  const dialog = page.getByRole('dialog', { name: 'Sample resumes' })
  await expect(dialog.getByRole('article', { name: 'Priya Raman' })).toBeVisible()
  await dialog.getByRole('radio', { name: /Marcus Bell/ }).check()
  await expect(dialog.getByRole('radio', { name: /Marcus Bell/ })).toBeChecked()
  const preview = dialog.getByRole('article', { name: 'Marcus Bell' })
  await expect(preview.getByRole('heading', { name: 'Experience' })).toBeVisible()
  await expect(preview.getByRole('listitem').first()).toBeVisible()
  await dialog.getByRole('button', { name: 'Use resume and its job' }).click()
  await expect(dialog).toBeHidden()
  await expect(page.getByLabel('Resume text')).toHaveValue(presets.resumes[1].text)
  await expect(page.getByLabel('Job description text')).toHaveValue(presets.jobs[0].text)
  await expect(page.getByRole('button', { name: 'Browse sample resumes' })).toBeFocused()
  await page.getByRole('button', { name: 'Analyze' }).click()
  await expect(page.getByText('out of 100')).toBeVisible()
  expect(sent).toEqual({ resume: presets.resumes[1].text, job: presets.jobs[0].text })
})

test('previews and picks a sample job, and Escape closes the library', async ({ page }) => {
  const presets = JSON.parse(fixture('presets'))
  await page.goto('/')
  await page.getByRole('button', { name: 'Browse sample job descriptions' }).click()
  const dialog = page.getByRole('dialog', { name: 'Sample job descriptions' })
  await dialog.getByRole('radio', { name: /Registered Nurse/ }).check()
  await expect(dialog.getByRole('article', { name: presets.jobs[1].title })).toContainText('Requirements')
  await dialog.getByRole('button', { name: 'Use this job description' }).click()
  await expect(page.getByLabel('Job description text')).toHaveValue(presets.jobs[1].text)
  await page.getByRole('button', { name: 'Browse sample resumes' }).click()
  await expect(page.getByRole('dialog', { name: 'Sample resumes' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page.getByLabel('Resume text')).toHaveValue('')
})

test('has no hand-written section on the results page', async ({ page }) => {
  await page.goto('/results')
  await expect(page.getByRole('region', { name: 'Other checks' })).toBeVisible()
  await expect(page.getByRole('region', { name: /Hand-written/ })).toHaveCount(0)
})

test('uploads a file into the editable textarea', async ({ page }) => {
  await page.goto('/')
  await page.getByLabel('Upload resume (.txt or .pdf)').setInputFiles({
    name: 'resume.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('Jordan Lee'),
  })
  await expect(page.getByLabel('Resume text')).toHaveValue('Jordan Lee\nPython, SQL, Docker')
})

test('names the empty input and does not call the API', async ({ page }) => {
  let called = false
  page.on('request', (r) => {
    if (r.url().includes('/api/analyze')) called = true
  })
  await page.goto('/')
  await page.getByLabel('Resume text').fill('Backend engineer')
  await page.getByRole('button', { name: 'Analyze' }).click()
  await expect(page.getByText('Job description is empty. Paste text or upload a file.')).toBeVisible()
  await expect(page.getByText('Resume is empty.')).toHaveCount(0)
  expect(called).toBe(false)
})

test('shows every results section', async ({ page }) => {
  await page.goto('/results')
  for (const name of [
    'How good is the final model?',
    'Which step helps the most?',
    'Where does it go wrong?',
    'Other checks',
  ]) {
    await expect(page.getByRole('region', { name })).toBeVisible()
  }
  const comparison = page.getByRole('region', { name: 'Which step helps the most?' })
  await expect(comparison.locator('.recharts-bar-rectangle')).toHaveCount(8)
  await comparison.getByRole('radio', { name: 'Good beats bad' }).check()
  await expect(comparison).toContainText('how often the Good Fit gets the higher score')
  await expect(page.getByRole('table', { name: 'Confusion matrix' })).toContainText('462')
  await page.getByText('Run details').click()
  await expect(page.getByText('"sample_size": 1759')).toBeVisible()
})

test('shows the experiments table, and charts', async ({ page }) => {
  await page.goto('/experiments')
  const table = page.getByRole('table', { name: 'Experiments' })
  await expect(table).toContainText('Word-count model, resume and job')
  await expect(table.getByRole('columnheader', { name: /Precision/ })).toBeVisible()
  await expect(table.locator('tr.best')).toContainText('Large AI model trained on our data')
  await expect(table.getByText('ignores job')).toHaveCount(2)
  const swap = page.getByRole('region', { name: 'Wrong-job test' })
  await expect(swap.locator('.recharts-bar-rectangle')).toHaveCount(10)
  const chart = page.getByRole('region', { name: 'Scores by experiment' })
  await expect(chart.locator('.recharts-bar-rectangle').first()).toBeVisible()
  await expect(page.getByRole('region', { name: 'Training curves' }).locator('.recharts-line')).toHaveCount(4)
  await expect(page.getByRole('region', { name: 'What we learned' })).toHaveCount(0)
})

test.describe('phone width', () => {
  test.use({ viewport: { width: 390, height: 844 } })

  for (const path of ['/', '/results', '/experiments']) {
    test(`no horizontal scroll on ${path}`, async ({ page }) => {
      if (path === '/') await analyze(page)
      else {
        await page.goto(path)
        await expect(page.locator('.recharts-surface').first()).toBeVisible()
      }
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      )
      expect(overflow).toBeLessThanOrEqual(0)
    })
  }
})
