import { describe, expect, it } from 'vitest'
import { borrowText, cashText, costText } from './format.ts'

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

describe('cashText', () => {
  it('reads a report without a cash rate as no interest', () => {
    expect(cashText(undefined)).toBe('Cash earns nothing')
    expect(cashText(0)).toBe('Cash earns nothing')
  })

  it('states a daily rate as recorded', () => {
    expect(cashText(0.0002)).toBe('Cash earns 0.0002 a day')
  })

  it('names the series of rates', () => {
    expect(cashText('DGS3MO')).toBe('Cash earns the DGS3MO rate of each day')
  })
})

describe('borrowText', () => {
  it('reads a report without a borrow rate as no fee', () => {
    expect(borrowText(undefined)).toBe('Shorts pay no borrow fee')
    expect(borrowText(0)).toBe('Shorts pay no borrow fee')
  })

  it('states one rate or the rate of each ticker', () => {
    expect(borrowText(25)).toBe('Shorts pay 25 bps a year to borrow')
    expect(borrowText({ SPY: 25, GME: 3000.5 })).toBe(
      'Shorts pay SPY 25, GME 3,000.5 bps a year to borrow',
    )
  })
})
