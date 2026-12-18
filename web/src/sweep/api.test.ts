import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, type SweepRequest } from './api.ts'

const request: SweepRequest = {
  strategy: 'ma_crossover',
  axes: { fast: [10, 20] },
  fixed: { ticker: 'SPY' },
  categorical: [],
  costs: { fee_bps: 1, slippage_bps: 1, borrow_bps: 25 },
}

function respond(body: BodyInit | null, init?: ResponseInit) {
  return vi.fn(async () => new Response(body, init))
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('api calls', () => {
  it('returns the parsed body of a successful response', async () => {
    vi.stubGlobal('fetch', respond('{"id":"abc"}', { status: 202 }))
    await expect(api.createSweep(request)).resolves.toEqual({ id: 'abc' })
  })

  it('rejects a successful response whose body is not JSON', async () => {
    vi.stubGlobal('fetch', respond('<!doctype html>', { status: 200 }))
    await expect(api.strategies()).rejects.toThrow()
  })

  it('reports the detail of an error response', async () => {
    vi.stubGlobal(
      'fetch',
      respond('{"detail":"unknown strategy"}', { status: 422 }),
    )
    const error = await api.strategies().catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({ message: 'unknown strategy', status: 422 })
  })

  it('falls back to the status line when an error body is not JSON', async () => {
    vi.stubGlobal(
      'fetch',
      respond('', { status: 502, statusText: 'Bad Gateway' }),
    )
    await expect(api.strategies()).rejects.toThrow('502 Bad Gateway')
  })
})
