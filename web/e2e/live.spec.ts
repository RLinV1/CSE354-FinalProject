import { expect, test } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const sample = (name: string) => readFileSync(join(import.meta.dirname, '..', '..', 'samples', name), 'utf8')

test.skip(!process.env.LIVE, 'set LIVE=1 to run against the real backend')

test('health reports ok', async ({ request }) => {
  const res = await request.get('/api/health')
  expect(res.ok()).toBe(true)
  expect((await res.json()).status).toBe('ok')
})

test('analyzes the sample resume and job', async ({ page, request }) => {
  test.setTimeout(300_000)
  const { classifier } = await (await request.get('/api/health')).json()
  await page.goto('/')
  await page.getByLabel('Resume text').fill(sample('resume.txt'))
  await page.getByLabel('Job description text').fill(sample('job.txt'))
  await page.getByRole('button', { name: 'Analyze' }).click()
  await expect(page.getByText('out of 100')).toBeVisible({ timeout: 280_000 })
  await expect(page.getByRole('list', { name: 'Requirements' })).toBeVisible()
  await expect(page.getByText('Trained classifier')).toHaveCount(classifier ? 1 : 0)
})

test('extracts text from an uploaded file', async ({ page }) => {
  await page.goto('/')
  await page.getByLabel('Upload resume (.txt or .pdf)').setInputFiles(join(import.meta.dirname, '..', '..', 'samples', 'resume.txt'))
  await expect(page.getByLabel('Resume text')).toHaveValue(/Jordan Lee/)
})

test('results and experiments pages load', async ({ page }) => {
  await page.goto('/results')
  await expect(
    page.getByRole('region', { name: 'How good is the final model?' }).or(page.getByText('uv run ats evaluate --no-overlap')),
  ).toBeVisible()
  await page.goto('/experiments')
  await expect(page.getByRole('table', { name: 'Experiments' }).or(page.getByText('uv run ats experiment'))).toBeVisible()
})
