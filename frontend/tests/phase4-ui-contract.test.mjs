import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = join(dirname(fileURLToPath(import.meta.url)), '..')
const src = join(root, 'src')
const repo = join(root, '..')
const read = (path) => readFileSync(join(src, path), 'utf8')

const REMOVED_FILES = [
  'components/editor/LayerPanel.tsx',
  'components/editor/GenerateEdits.tsx',
  'lib/adjustPreview.ts',
  'lib/layers.ts',
  'hooks/useAgentMode.ts',
  'hooks/useMountTransition.ts',
]

const MANUAL_TOOLS = [
  'crop_canvas',
  'flip_layer',
  'remove_background',
  'replace_background',
  'expand_canvas',
  'upscale_image',
  'adjust_image',
  'split_layers',
  'erase_region',
  'replace_region',
  'promote_object_to_layer',
  'set_layer_visible',
  'set_layer_opacity',
  'set_layer_text',
  'reorder_layer',
  'scale_layer',
  'rotate_layer',
  'move_layer',
]

test('manual-editing-only frontend modules are removed', () => {
  for (const path of REMOVED_FILES) {
    assert.equal(existsSync(join(src, path)), false, `${path} should be deleted`)
  }
})

test('toolbar exposes only the agent-native entries', () => {
  const toolbar = read('components/editor/EditorToolbar.tsx')
  for (const label of ['选区', '撤销', '重做', '对比', '下载', '适应']) {
    assert.ok(toolbar.includes(label), `toolbar missing ${label}`)
  }
  for (const label of [
    '裁剪',
    '水平翻转',
    '垂直翻转',
    '去背景',
    '换背景',
    '扩图',
    '超分',
    '调色',
    '拆层',
    '图层',
    '消除',
    '替换',
    '成层',
  ]) {
    assert.equal(toolbar.includes(label), false, `toolbar still contains ${label}`)
  }
  for (const tool of MANUAL_TOOLS) {
    assert.equal(toolbar.includes(`'${tool}'`), false, `toolbar should not invoke ${tool}`)
  }
  for (const label of ['点选', '笔刷', '清除选区', '退出选区']) {
    assert.ok(toolbar.includes(label), `selection menu missing ${label}`)
  }
})

test('editor page keeps selection/canvas/agent shell and drops manual callbacks', () => {
  const page = read('pages/EditorPage.tsx')
  assert.ok(page.includes('<EditorToolbar'))
  assert.ok(page.includes('<CanvasStage'))
  assert.ok(page.includes('<SessionSidebar'))
  assert.ok(page.includes('<ImageWall'))
  assert.ok(page.includes('<CanvasHint'))
  assert.ok(page.includes('useSelection'))
  assert.equal(page.includes('LayerPanel'), false)
  assert.equal(page.includes('useMountTransition'), false)
  for (const removed of ['cropOpen', 'closeCrop', 'setPanel', 'onMove', 'onScale', 'onEditText']) {
    assert.equal(page.includes(removed), false, `EditorPage still references ${removed}`)
  }
})

test('editor UI store keeps selection and compare state only', () => {
  const store = read('stores/editorUi.ts')
  for (const kept of ['selectMode', 'selection', 'compareOpen', 'setSelectMode', 'setSelection']) {
    assert.ok(store.includes(kept), `editorUi missing ${kept}`)
  }
  for (const removed of [
    'CropRatio',
    'CropRect',
    'LayerPreview',
    'selectedLayerId',
    'splitIncludeText',
    'adjustPreview',
    'openCrop',
  ]) {
    assert.equal(store.includes(removed), false, `editorUi still references ${removed}`)
  }
})

test('canvas keeps multi-layer rendering, selection overlay and compare without direct edits', () => {
  const canvas = read('components/editor/CanvasStage.tsx')
  for (const kept of [
    'DocumentLayer',
    'TextLayer',
    'ImageLayer',
    'SelectionOverlay',
    'CompareDivider',
    'useHeldCanvas',
    'layers.filter((layer) => layer.visible)',
  ]) {
    assert.ok(canvas.includes(kept), `CanvasStage missing ${kept}`)
  }
  for (const removed of [
    'CropLayer',
    'Transformer',
    'TextEditor',
    'makeAdjustFilter',
    'adjustPreview',
  ]) {
    assert.equal(canvas.includes(removed), false, `CanvasStage still contains ${removed}`)
  }
  for (const prop of ['onMove={', 'onScale={', 'onEditText']) {
    assert.equal(canvas.includes(prop), false, `CanvasStage still accepts ${prop}`)
  }
})

test('new requests always use smart-editing mode and history turns still render', () => {
  const sidebar = read('components/editor/SessionSidebar.tsx')
  const agent = read('hooks/useAgent.ts')
  const conversation = read('components/editor/AgentConversation.tsx')
  assert.equal(sidebar.includes('ModeSwitch'), false)
  assert.equal(sidebar.includes('useAgentMode'), false)
  assert.equal(sidebar.includes('指令编辑'), false)
  assert.ok(agent.includes("'multimodal'"), 'send should hardcode multimodal mode')
  assert.ok(conversation.includes('isGoalTurn'), 'historical turn branching should remain')
  assert.ok(conversation.includes('TurnBlock'), 'historical turns should still render')
  assert.ok(existsSync(join(src, 'components/editor/GoalTurn.tsx')))
  assert.ok(existsSync(join(src, 'components/editor/GoalConfirmCard.tsx')))
  assert.ok(existsSync(join(src, 'components/editor/GoalDeliverables.tsx')))
  assert.ok(existsSync(join(src, 'components/editor/ImageWall.tsx')))
  assert.ok(existsSync(join(src, 'components/editor/SelectionOverlay.tsx')))
})

test('backend agent tools and selection handoff remain intact', () => {
  const toolsDir = join(repo, 'backend', 'app', 'tools')
  const toolSources = readdirSync(toolsDir)
    .filter((name) => name.endsWith('.py'))
    .map((name) => readFileSync(join(toolsDir, name), 'utf8'))
    .join('\n')
  for (const tool of MANUAL_TOOLS) {
    assert.ok(toolSources.includes(`"${tool}"`), `backend tool ${tool} missing from tool modules`)
  }
  const registry = readFileSync(join(toolsDir, '__init__.py'), 'utf8')
  assert.ok(registry.includes('SPECS: tuple[ToolSpec, ...]'))
  const goalAgent = readFileSync(
    join(repo, 'backend', 'app', 'services', 'goal_agent.py'),
    'utf8',
  )
  assert.ok(goalAgent.includes('stored_sel = await selections.get'))
  assert.ok(goalAgent.includes('_apply_mask(steps, selection_snapshot.mask_asset_id)'))
})
