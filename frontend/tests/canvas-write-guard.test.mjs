import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const card = readFileSync(new URL('../src/components/editor/GoalConfirmCard.tsx', import.meta.url), 'utf8')
const copy = readFileSync(new URL('../src/lib/goal.ts', import.meta.url), 'utf8')

test('reconfirmation distinguishes unused requests from already generated results', () => {
  assert.match(copy, /canvas_conflict === 'before_execution'/)
  assert.match(copy, /当前画布和选区/)
  assert.match(copy, /canvas_conflict === 'before_apply'/)
  assert.match(copy, /无需重新生成/)
  assert.match(card, /hasResult = pending.canvas_conflict === 'before_apply'/)
  assert.match(card, /hasResult \? '采用结果并继续'/)
  assert.match(card, /hasResult \? '保留当前画布并结束'/)
})
