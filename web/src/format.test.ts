import { describe, expect, it } from 'vitest'
import { costText } from './format.ts'

describe('costText', () => {
  it('shows integer costs without decimals', () => {
    expect(costText({ fee_bps: 1, slippage_bps: 5 })).toBe(
      '1 bp fees + 5 bps slippage per side',
    )
  })

  it('shows a fractional fee as entered', () => {
    expect(costText({ fee_bps: 0.04, slippage_bps: 5 })).toBe(
      '0.04 bp fees + 5 bps slippage per side',
    )
  })

  it('shows a fractional slippage as entered', () => {
    expect(costText({ fee_bps: 1, slippage_bps: 0.25 })).toBe(
      '1 bp fees + 0.25 bps slippage per side',
    )
  })

  it('trims trailing zeros from a one-decimal cost', () => {
    expect(costText({ fee_bps: 1.5, slippage_bps: 2.5 })).toBe(
      '1.5 bp fees + 2.5 bps slippage per side',
    )
  })

  it('keeps up to four decimals', () => {
    expect(costText({ fee_bps: 0.1234, slippage_bps: 0.5 })).toBe(
      '0.1234 bp fees + 0.5 bps slippage per side',
    )
  })

  it('groups thousands in a large cost', () => {
    expect(costText({ fee_bps: 1000, slippage_bps: 1234.5 })).toBe(
      '1,000 bp fees + 1,234.5 bps slippage per side',
    )
  })
})
