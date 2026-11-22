import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { Columns, type Column } from './Columns.tsx'

afterEach(cleanup)

const format = (v: number) => v.toFixed(1)

function draw(columns: Column[]) {
  return render(
    <Columns columns={columns} label="Sharpe by window" format={format} />,
  )
}

const bars = (column: Element) => column.querySelectorAll('rect:not(.hit)')

describe('columns', () => {
  it('draws no bar for a column whose value is undefined', () => {
    const { container } = draw([
      { label: '2000', value: 1.2, tone: 'accent' },
      { label: '2001', value: null, tone: 'accent' },
      { label: '2002', value: -0.4, tone: 'accent' },
    ])
    const columns = container.querySelectorAll('.column')
    expect(columns).toHaveLength(3)
    expect(bars(columns[0]!)).toHaveLength(1)
    expect(bars(columns[1]!)).toHaveLength(0)
    expect(bars(columns[2]!)).toHaveLength(1)
  })

  it('draws no value mark or dot for a column whose value is undefined', () => {
    const { container } = draw([
      { label: '2000', value: null, mark: 'value' },
      { label: '2001', value: null, mark: 'dot' },
      { label: '2002', value: 0.5, mark: 'dot' },
    ])
    expect(container.querySelectorAll('.column-value')).toHaveLength(0)
    expect(container.querySelectorAll('.mark-dot')).toHaveLength(1)
  })

  it('keeps the hit area and the n/a readout of an undefined column', () => {
    const { container } = draw([
      { label: '2000', value: 1.2, detail: 'first' },
      { label: '2001', value: null, detail: 'second' },
    ])
    expect(container.querySelectorAll('.column .hit')).toHaveLength(2)
    const chart = screen.getByRole('group', { name: /Sharpe by window/ })
    fireEvent.keyDown(chart, { key: 'ArrowRight' })
    fireEvent.keyDown(chart, { key: 'ArrowRight' })
    const tooltip = container.querySelector('.tooltip')
    expect(tooltip?.textContent).toContain('second')
    expect(tooltip?.textContent).toContain('n/a')
  })

  it('draws one bar per column when every value is defined', () => {
    const { container } = draw([
      { label: 'a', value: 0 },
      { label: 'b', value: 2.5 },
      { label: 'c', value: -1 },
      { label: 'd', value: 0.3 },
    ])
    expect(container.querySelectorAll('.column')).toHaveLength(4)
    expect(container.querySelectorAll('.column rect:not(.hit)')).toHaveLength(4)
  })
})
