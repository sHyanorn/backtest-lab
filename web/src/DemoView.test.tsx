import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { clearCache } from './data.ts'
import { DemoView } from './DemoView.tsx'

const report = readFileSync(
  resolve(process.cwd(), '../results/demo/momentum.json'),
  'utf8',
)

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  clearCache()
})

describe('demo view', () => {
  it('says so when the post hoc results fail to load', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) =>
        url.includes('/results/posthoc/')
          ? new Response('', { status: 500 })
          : new Response(report),
      ),
    )
    render(<DemoView demo="momentum" />)
    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toContain('Could not load the results')
    expect(screen.getByRole('heading', { level: 1 })).toBeTruthy()
  })
})
