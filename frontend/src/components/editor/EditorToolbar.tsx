import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'

import type { SessionDetail } from '@/api/sessions'
import Button from '@/components/ui/Button'
import { buttonClass } from '@/components/ui/buttonStyles'
import type { SessionSelection } from '@/hooks/useSelection'
import type { SessionTools } from '@/hooks/useSessions'
import { ZOOM_STEP, useCanvasView } from '@/stores/canvasView'
import { useEditorUi } from '@/stores/editorUi'

export default function EditorToolbar({
  session,
  tools,
  picking,
  onRename,
}: {
  session: SessionDetail
  tools: SessionTools
  picking: SessionSelection
  onRename: (title: string) => void
}) {
  const scale = useCanvasView((state) => state.scale)
  const fit = useCanvasView((state) => state.fit)
  const stepZoom = useCanvasView((state) => state.stepZoom)
  const zoomTo = useCanvasView((state) => state.zoomTo)
  const compareOpen = useEditorUi((state) => state.compareOpen)
  const selectMode = useEditorUi((state) => state.selectMode)
  const setCompareOpen = useEditorUi((state) => state.setCompareOpen)
  const setSelectMode = useEditorUi((state) => state.setSelectMode)

  return (
    <header className="border-line bg-paper flex h-14 shrink-0 items-center gap-2 border-b px-3">
      <TitleField value={session.title} onCommit={onRename} />

      <span className="text-faint hidden shrink-0 text-xs tabular-nums sm:block">
        {session.document.width} × {session.document.height}
      </span>

      <SelectionMenu
        busy={tools.busy}
        picking={picking}
        selectMode={selectMode}
        onMode={setSelectMode}
      />

      <div className="ml-auto flex shrink-0 items-center gap-1">
        <Button
          disabled={tools.busy || picking.busy || !(picking.canUndo || session.can_undo)}
          title={
            picking.canUndo
              ? '撤销选区 ⌘Z'
              : session.can_undo
                ? '撤销上一步 ⌘Z'
                : '没有可撤销的操作'
          }
          onClick={() => (picking.canUndo ? picking.undo() : tools.undo())}
        >
          撤销
        </Button>
        <Button
          disabled={tools.busy || picking.busy || !(picking.canRedo || session.can_redo)}
          title={
            picking.canRedo
              ? '重做选区 ⌘⇧Z'
              : session.can_redo
                ? '重做 ⌘⇧Z'
                : '没有可重做的操作'
          }
          onClick={() => (picking.canRedo ? picking.redo() : tools.redo())}
        >
          重做
        </Button>
        <Button
          active={compareOpen}
          disabled={!session.previous_document}
          title={session.previous_document ? '与上一版对比' : '还没有上一版'}
          onClick={() => setCompareOpen(!compareOpen)}
        >
          对比
        </Button>

        <div className="border-line rounded-control ml-1 flex items-center gap-0.5 border p-0.5">
          <Button
            variant="icon"
            size="sm"
            title="缩小 -"
            onClick={() => stepZoom(1 / ZOOM_STEP)}
          >
            －
          </Button>
          <Button
            size="sm"
            title="实际像素 · 按 1"
            className="w-12 tabular-nums"
            onClick={() => zoomTo(1)}
          >
            {Math.round(scale * 100)}%
          </Button>
          <Button variant="icon" size="sm" title="放大 +" onClick={() => stepZoom(ZOOM_STEP)}>
            ＋
          </Button>
          <Button
            size="sm"
            title="适应窗口 · 按 0，画布内双击同样生效"
            onClick={() => fit(session.document)}
          >
            适应
          </Button>
        </div>

        <Link
          to={`/marketing/${session.id}`}
          title="导出与下载物料"
          className={`${buttonClass()} ml-1`}
        >
          下载
        </Link>
      </div>
    </header>
  )
}

function SelectionMenu({
  busy,
  picking,
  selectMode,
  onMode,
}: {
  busy: boolean
  picking: SessionSelection
  selectMode: 'point' | 'brush' | null
  onMode: (mode: 'point' | 'brush' | null) => void
}) {
  const [open, setOpen] = useState(false)
  const root = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false)
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('pointerdown', onPointerDown)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [open])

  const choose = (mode: 'point' | 'brush') => {
    onMode(selectMode === mode ? null : mode)
    setOpen(false)
  }

  return (
    <div ref={root} className="relative shrink-0">
      <Button
        active={open || Boolean(selectMode)}
        disabled={busy && !selectMode}
        title={selectMode ? '选区工具' : '点选或涂抹出要修改的区域'}
        onClick={() => setOpen((value) => !value)}
      >
        选区
        <span className="ml-1 text-[10px] opacity-70" aria-hidden>
          ▾
        </span>
      </Button>
      {open && (
        <div
          role="menu"
          aria-label="选区工具"
          className="border-line bg-paper shadow-panel absolute top-full left-0 z-30 mt-1 w-44 rounded-[12px] border p-1"
        >
          <MenuItem
            active={selectMode === 'point'}
            disabled={picking.busy || (busy && selectMode !== 'point')}
            title="点击物体生成选区"
            onClick={() => choose('point')}
          >
            点选
          </MenuItem>
          <MenuItem
            active={selectMode === 'brush'}
            disabled={picking.busy || (busy && selectMode !== 'brush')}
            title="涂抹出选区"
            onClick={() => choose('brush')}
          >
            笔刷
          </MenuItem>
          <MenuItem
            disabled={!picking.selection || picking.busy || busy}
            title={picking.selection ? '清除当前选区' : '还没有选区'}
            onClick={() => {
              picking.clear()
              setOpen(false)
            }}
          >
            清除选区
          </MenuItem>
          <MenuItem
            disabled={!selectMode}
            title="退出选区 Esc"
            onClick={() => {
              onMode(null)
              setOpen(false)
            }}
          >
            退出选区
          </MenuItem>
        </div>
      )}
    </div>
  )
}

function MenuItem({
  active,
  disabled,
  title,
  onClick,
  children,
}: {
  active?: boolean
  disabled?: boolean
  title: string
  onClick: () => void
  children: React.ReactNode
}) {
  return (
    <button
      type="button"
      role="menuitem"
      disabled={disabled}
      title={title}
      aria-pressed={active}
      onClick={onClick}
      className={`block w-full rounded-[8px] px-2.5 py-1.5 text-left text-xs transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
        active ? 'bg-brand-soft text-brand-strong font-medium' : 'text-muted hover:bg-soft hover:text-ink'
      }`}
    >
      {children}
    </button>
  )
}

function TitleField({ value, onCommit }: { value: string; onCommit: (title: string) => void }) {
  const [draft, setDraft] = useState<string | null>(null)

  const commit = () => {
    const next = draft?.trim()
    setDraft(null)
    if (next && next !== value) onCommit(next)
  }

  return (
    <input
      value={draft ?? value}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === 'Enter') event.currentTarget.blur()
        if (event.key === 'Escape') setDraft(null)
      }}
      aria-label="会话标题"
      className="text-ink hover:bg-soft focus:bg-soft rounded-chip w-28 min-w-0 shrink px-2 py-1 text-sm font-medium transition-colors duration-150 outline-none sm:w-40 sm:shrink-0"
    />
  )
}
