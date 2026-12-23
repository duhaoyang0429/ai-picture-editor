import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

import type { Asset } from '@/api/assets'
import type { GoalDeliverable, Turn } from '@/api/agent'
import Button from '@/components/ui/Button'
import { useGoalDeliverables } from '@/hooks/useGoalDeliverables'
import { useSession } from '@/hooks/useSessions'
import { formatBytes } from '@/lib/format'

type DeliverableKind = 'verified' | 'review' | 'intermediate'

type SnapshotItem = {
  deliverable_id: string
  resolved_asset_id: string
  description: string
  ratio: string | null
}

type ComparePair = {
  id: string
  description: string
  ratio: string | null
  before: Asset
  after: Asset
}

const KIND_COPY: Record<
  DeliverableKind,
  { title: string; badge: string; note: string; frame: string; pill: string }
> = {
  verified: {
    title: '正式成品',
    badge: '已验收',
    note: '以下为验收时固定的成品文件，之后继续编辑画布不会改变这里的交付物。',
    frame: 'border-success/30 bg-success/5',
    pill: 'bg-success/10 text-success',
  },
  review: {
    title: '待人工复核的交付物',
    badge: '未确认通过',
    note: '尚未确认通过，请人工核对后再决定是否采用；下载文件保持当前快照。',
    frame: 'border-line bg-soft/70',
    pill: 'border-line bg-paper text-muted border',
  },
  intermediate: {
    title: '未验收中间产物',
    badge: '未验收',
    note: '流程尚未完成最终验收，以下图片仅为中间结果，不代表正式成品。',
    frame: 'border-line bg-soft/50',
    pill: 'border-line bg-paper text-faint border',
  },
}

function classify(turn: Turn): DeliverableKind {
  if (turn.goal_phase === 'completed' && turn.goal_achieved === true) return 'verified'
  if (turn.goal_phase === 'needs_human_review') return 'review'
  return 'intermediate'
}

function activeDeliverables(list: GoalDeliverable[] | null | undefined): GoalDeliverable[] {
  return (list ?? []).filter((item) => item.status !== 'superseded')
}

function parseSnapshot(raw: Record<string, unknown>[] | null | undefined): SnapshotItem[] {
  if (!Array.isArray(raw)) return []
  const items: SnapshotItem[] = []
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') continue
    const id = typeof entry.deliverable_id === 'string' ? entry.deliverable_id : ''
    const assetId = typeof entry.resolved_asset_id === 'string' ? entry.resolved_asset_id : ''
    if (!id || !assetId || entry.status === 'superseded') continue
    items.push({
      deliverable_id: id,
      resolved_asset_id: assetId,
      description: typeof entry.description === 'string' ? entry.description : '',
      ratio: typeof entry.ratio === 'string' ? entry.ratio : null,
    })
  }
  return items
}

function historyDeliverables(round: Record<string, unknown>): Record<string, unknown>[] {
  const raw = round.deliverables
  if (!Array.isArray(raw)) return []
  return raw.filter(
    (item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object',
  )
}

function comparePairs(turn: Turn, assetById: Map<string, Asset>): ComparePair[] {
  const verification = turn.verification
  if (!verification || (verification.repair_rounds_used ?? 0) < 1) return []
  const history = Array.isArray(verification.history) ? verification.history : []

  let initial = parseSnapshot(verification.initial_deliverables_snapshot)
  if (initial.length === 0) {
    const first = history.find((entry) => entry.round === 1)
    if (first) initial = parseSnapshot(historyDeliverables(first))
  }

  let repaired = parseSnapshot(verification.repaired_deliverables_snapshot)
  if (repaired.length === 0) {
    const last = [...history]
      .reverse()
      .find((entry) => parseSnapshot(historyDeliverables(entry)).length > 0)
    if (last) repaired = parseSnapshot(historyDeliverables(last))
  }
  if (repaired.length === 0) {
    repaired = activeDeliverables(turn.deliverables).flatMap((item) =>
      item.resolved_asset_id
        ? [
            {
              deliverable_id: item.deliverable_id,
              resolved_asset_id: item.resolved_asset_id,
              description: item.description,
              ratio: item.ratio,
            },
          ]
        : [],
    )
  }

  const afterById = new Map(repaired.map((item) => [item.deliverable_id, item]))
  const pairs: ComparePair[] = []
  for (const before of initial) {
    const after = afterById.get(before.deliverable_id)
    if (!after || before.resolved_asset_id === after.resolved_asset_id) continue
    const beforeAsset = assetById.get(before.resolved_asset_id)
    const afterAsset = assetById.get(after.resolved_asset_id)
    if (!beforeAsset || !afterAsset) continue
    pairs.push({
      id: before.deliverable_id,
      description: after.description || before.description,
      ratio: after.ratio ?? before.ratio,
      before: beforeAsset,
      after: afterAsset,
    })
  }
  return pairs
}

export default function GoalDeliverables({
  turn,
  sessionId,
}: {
  turn: Turn
  sessionId: string
}) {
  const kind = classify(turn)
  const meta = KIND_COPY[kind]
  const deliverables = activeDeliverables(turn.deliverables)
  const { data: session, isLoading: sessionLoading } = useSession(sessionId)
  const assetById = useMemo(
    () => new Map((session?.assets ?? []).map((asset) => [asset.id, asset])),
    [session?.assets],
  )
  const pairs = useMemo(() => comparePairs(turn, assetById), [turn, assetById])
  const actions = useGoalDeliverables(sessionId)
  const [previewId, setPreviewId] = useState<string | null>(null)
  const [compareId, setCompareId] = useState<string | null>(null)

  const allowActions = kind !== 'intermediate'
  const selectedVersion = kind === 'verified' ? turn.verification?.selected_version : null
  const recommendedVersion = kind === 'review' ? turn.verification?.recommended_version : null
  const hasResolved = deliverables.some((item) => Boolean(item.resolved_asset_id))
  const showDeliverables = deliverables.length > 0 && (allowActions || hasResolved)
  const previewItem = deliverables.find((item) => item.deliverable_id === previewId) ?? null
  const previewAsset = previewItem?.resolved_asset_id
    ? assetById.get(previewItem.resolved_asset_id)
    : undefined
  const comparePair = kind !== 'intermediate' ? pairs.find((pair) => pair.id === compareId) : null

  if (!showDeliverables && !(kind !== 'intermediate' && pairs.length > 0)) return null

  return (
    <div className="mr-6 space-y-2">
      {showDeliverables && (
        <section
          className={`space-y-2 rounded-[12px] border px-3 py-2.5 ${meta.frame}`}
          aria-label={meta.title}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <p className="text-ink text-xs font-medium">{meta.title}</p>
              <p className="text-faint mt-0.5 text-[10px]">{deliverables.length} 张交付物</p>
            </div>
            <span
              className={`rounded-chip shrink-0 px-1.5 py-0.5 text-[10px] font-medium ${meta.pill}`}
            >
              {meta.badge}
            </span>
          </div>
          <p className="text-muted text-[10px] leading-relaxed">{meta.note}</p>
          {selectedVersion && (
            <p className="text-ink text-[11px] leading-relaxed">
              {selectedVersion === 'initial'
                ? '初稿通过复验，预览与下载已切回初稿。画布保持原状。'
                : '修复版通过复验，预览与下载使用修复版。'}
            </p>
          )}
          {recommendedVersion && (
            <p className="text-ink text-[11px] leading-relaxed">
              建议优先复核{recommendedVersion === 'initial' ? '初稿' : '修复版'}。两版均未确认通过，当前下载仍为修复版。
              {turn.verification?.selection_reason}
            </p>
          )}

          {allowActions && (
            <Button
              variant="solid"
              size="sm"
              block
              disabled={actions.zippingTurnId === turn.id || deliverables.length === 0}
              onClick={() => actions.downloadZip(turn.id, deliverables.length)}
            >
              {actions.zippingTurnId === turn.id
                ? '正在打包…'
                : `下载全部（ZIP · ${deliverables.length} 张）`}
            </Button>
          )}

          <div className="space-y-2">
            {deliverables.map((item) => (
              <DeliverableCard
                key={item.deliverable_id}
                item={item}
                asset={item.resolved_asset_id ? assetById.get(item.resolved_asset_id) : undefined}
                sessionLoading={sessionLoading}
                currentAssetId={session?.current_asset_id}
                kind={kind}
                allowActions={allowActions}
                applying={Boolean(item.resolved_asset_id) && actions.applyingAssetId === item.resolved_asset_id}
                downloading={actions.downloadingId === item.deliverable_id}
                onPreview={() => setPreviewId(item.deliverable_id)}
                onApply={() => {
                  if (item.resolved_asset_id) actions.applyToCanvas(item.resolved_asset_id)
                }}
                onDownload={() => actions.downloadDeliverable(turn.id, item.deliverable_id)}
              />
            ))}
          </div>
        </section>
      )}

      {kind !== 'intermediate' && pairs.length > 0 && (
        <CompareSection pairs={pairs} onOpen={setCompareId} />
      )}

      {previewItem &&
        createPortal(
          <PreviewModal
            item={previewItem}
            asset={previewAsset}
            kind={kind}
            allowActions={allowActions}
            currentAssetId={session?.current_asset_id}
            applying={
              Boolean(previewItem.resolved_asset_id) &&
              actions.applyingAssetId === previewItem.resolved_asset_id
            }
            downloading={actions.downloadingId === previewItem.deliverable_id}
            onApply={() => {
              if (previewItem.resolved_asset_id) {
                actions.applyToCanvas(previewItem.resolved_asset_id)
              }
            }}
            onDownload={() => actions.downloadDeliverable(turn.id, previewItem.deliverable_id)}
            onClose={() => setPreviewId(null)}
          />,
          document.body,
        )}

      {comparePair &&
        createPortal(
          <CompareModal pair={comparePair} onClose={() => setCompareId(null)} />,
          document.body,
        )}
    </div>
  )
}

function DeliverableCard({
  item,
  asset,
  sessionLoading,
  currentAssetId,
  kind,
  allowActions,
  applying,
  downloading,
  onPreview,
  onApply,
  onDownload,
}: {
  item: GoalDeliverable
  asset?: Asset
  sessionLoading: boolean
  currentAssetId?: string
  kind: DeliverableKind
  allowActions: boolean
  applying: boolean
  downloading: boolean
  onPreview: () => void
  onApply: () => void
  onDownload: () => void
}) {
  const assetId = item.resolved_asset_id
  const isCurrent = Boolean(assetId && currentAssetId === assetId)
  const missing = Boolean(assetId) && !asset && !sessionLoading
  const stateLabel = asset
    ? kind === 'verified'
      ? '已验收'
      : kind === 'review'
        ? '待复核'
        : '未验收'
    : !assetId
      ? '尚未生成'
      : sessionLoading
        ? '加载中'
        : '文件不可用'
  const dims = asset
    ? `${asset.width} × ${asset.height}`
    : item.expected_width && item.expected_height
      ? `预计 ${item.expected_width} × ${item.expected_height}`
      : ''

  return (
    <article
      data-deliverable-card={item.deliverable_id}
      data-resolved-asset-id={assetId ?? ''}
      className="border-line bg-paper overflow-hidden rounded-[12px] border"
    >
      <button
        type="button"
        onClick={onPreview}
        disabled={!asset}
        title={asset ? `查看 ${item.deliverable_id} 大图` : '暂无可预览文件'}
        className="bg-canvas relative block h-32 w-full disabled:cursor-default"
      >
        {asset ? (
          <img
            src={asset.url}
            alt={`${item.deliverable_id} 交付物预览`}
            loading="lazy"
            className="size-full object-contain"
          />
        ) : (
          <span className="text-faint flex size-full flex-col items-center justify-center gap-1 px-3 text-center text-[10px] leading-relaxed">
            {sessionLoading
              ? '正在加载预览…'
              : !assetId
                ? '尚未生成可预览文件'
                : '交付物文件不可用'}
          </span>
        )}
        <span className="bg-ink/75 rounded-chip absolute top-2 left-2 px-1.5 py-0.5 text-[10px] font-medium text-white">
          {item.deliverable_id}
        </span>
        {item.ratio && (
          <span className="bg-paper/90 text-muted border-line rounded-chip absolute top-2 right-2 border px-1.5 py-0.5 text-[10px] tabular-nums">
            {item.ratio}
          </span>
        )}
      </button>

      <div className="space-y-1.5 px-2.5 py-2">
        <p className="text-ink text-[11px] leading-relaxed">{item.description}</p>
        <div className="text-faint flex flex-wrap items-center justify-between gap-1 text-[10px]">
          <span className="tabular-nums">{[dims, item.ratio].filter(Boolean).join(' · ')}</span>
          <span
            className={`rounded-chip px-1.5 py-0.5 text-[10px] font-medium ${
              missing || !assetId
                ? 'border-line bg-soft text-faint border'
                : kind === 'verified'
                  ? 'bg-success/10 text-success'
                  : kind === 'review'
                    ? 'border-line bg-paper text-muted border'
                    : 'border-line bg-paper text-faint border'
            }`}
          >
            {stateLabel}
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {asset && (
            <Button variant="outline" size="sm" onClick={onPreview}>
              查看大图
            </Button>
          )}
          {allowActions && (
            <Button
              variant={isCurrent ? 'ghost' : 'outline'}
              size="sm"
              disabled={!asset || applying || isCurrent}
              title={!asset ? '交付物文件不可用，无法应用到画布' : undefined}
              onClick={onApply}
            >
              {applying ? '应用中…' : isCurrent ? '已在画布' : '应用到画布'}
            </Button>
          )}
          {allowActions && (
            <Button
              variant="outline"
              size="sm"
              disabled={!assetId || downloading}
              title={!assetId ? '交付物文件尚未生成' : undefined}
              onClick={onDownload}
            >
              {downloading ? '下载中…' : '下载单图'}
            </Button>
          )}
        </div>
      </div>
    </article>
  )
}

function CompareSection({
  pairs,
  onOpen,
}: {
  pairs: ComparePair[]
  onOpen: (id: string) => void
}) {
  const [selectedId, setSelectedId] = useState(pairs[0].id)
  const selected = pairs.find((pair) => pair.id === selectedId) ?? pairs[0]

  return (
    <section
      className="border-line bg-paper space-y-2 rounded-[12px] border px-3 py-2.5"
      aria-label="初稿与修复版对比"
    >
      <div className="flex items-center justify-between gap-2">
        <p className="text-ink text-xs font-medium">初稿与修复版对比</p>
        <span className="bg-brand-soft text-brand-strong rounded-chip shrink-0 px-1.5 py-0.5 text-[10px] font-medium">
          {pairs.length > 1 ? `${pairs.length} 组` : '已修复'}
        </span>
      </div>

      {pairs.length > 1 && (
        <div className="flex flex-wrap gap-1">
          {pairs.map((pair) => (
            <button
              key={pair.id}
              type="button"
              aria-pressed={pair.id === selected.id}
              onClick={() => setSelectedId(pair.id)}
              className={`rounded-chip px-2 py-0.5 text-[10px] font-medium transition-colors ${
                pair.id === selected.id
                  ? 'bg-brand-soft text-brand-strong'
                  : 'text-muted hover:bg-soft hover:text-ink'
              }`}
            >
              {pair.id}
            </button>
          ))}
        </div>
      )}

      <p className="text-muted text-[11px] leading-relaxed">{selected.description}</p>
      <div className="grid grid-cols-2 gap-1.5">
        <CompareThumb label="初稿" asset={selected.before} onClick={() => onOpen(selected.id)} />
        <CompareThumb label="修复版" asset={selected.after} onClick={() => onOpen(selected.id)} />
      </div>
      <Button variant="outline" size="sm" block onClick={() => onOpen(selected.id)}>
        查看大图对比
      </Button>
    </section>
  )
}

function CompareThumb({
  label,
  asset,
  onClick,
}: {
  label: string
  asset: Asset
  onClick: () => void
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={`查看${label}大图对比`}
      className="text-left"
    >
      <span className="text-faint mb-1 block text-[10px]">{label}</span>
      <span className="bg-canvas border-line rounded-chip flex h-24 items-center justify-center overflow-hidden border">
        <img src={asset.url} alt={label} className="size-full object-contain" />
      </span>
    </button>
  )
}

function Modal({
  label,
  onClose,
  children,
}: {
  label: string
  onClose: () => void
  children: ReactNode
}) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return
      event.stopPropagation()
      onClose()
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose])

  return (
    <div
      className="bg-ink/75 fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-6"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={label}
        className="bg-paper shadow-panel flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-[18px]"
      >
        {children}
      </div>
    </div>
  )
}

function PreviewModal({
  item,
  asset,
  kind,
  allowActions,
  currentAssetId,
  applying,
  downloading,
  onApply,
  onDownload,
  onClose,
}: {
  item: GoalDeliverable
  asset?: Asset
  kind: DeliverableKind
  allowActions: boolean
  currentAssetId?: string
  applying: boolean
  downloading: boolean
  onApply: () => void
  onDownload: () => void
  onClose: () => void
}) {
  const isCurrent = Boolean(asset && currentAssetId === asset.id)
  const badge =
    kind === 'verified' ? '已验收' : kind === 'review' ? '待复核' : '未验收'

  return (
    <Modal label={`交付物预览 ${item.deliverable_id}`} onClose={onClose}>
      <header className="border-line flex items-center justify-between gap-3 border-b px-4 py-3">
        <div className="min-w-0">
          <p className="text-ink truncate text-sm font-medium">
            交付物预览 · {item.deliverable_id}
          </p>
          <p className="text-faint mt-0.5 text-[11px]">{item.description}</p>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <span className="bg-brand-soft text-brand-strong rounded-chip px-1.5 py-0.5 text-[10px] font-medium">
            {badge}
          </span>
          <Button variant="outline" size="sm" onClick={onClose}>
            关闭
          </Button>
        </div>
      </header>

      <div className="bg-canvas flex min-h-0 flex-1 items-center justify-center overflow-hidden p-3">
        {asset ? (
          <img
            src={asset.url}
            alt={`${item.deliverable_id} 大图预览`}
            className="max-h-[66vh] max-w-full object-contain"
          />
        ) : (
          <p className="text-faint px-4 py-16 text-xs">交付物文件不可用</p>
        )}
      </div>

      <footer className="border-line space-y-2 border-t px-4 py-3">
        <div className="text-faint flex flex-wrap gap-x-3 gap-y-1 text-[11px] tabular-nums">
          {item.ratio && <span>比例 {item.ratio}</span>}
          {asset && (
            <>
              <span>
                {asset.width} × {asset.height}
              </span>
              <span>
                {asset.image_format} · {formatBytes(asset.size_bytes)}
              </span>
            </>
          )}
          {item.resolved_asset_id && (
            <span className="break-all">文件 ID {item.resolved_asset_id}</span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {allowActions && (
            <Button
              variant="outline"
              size="sm"
              disabled={!asset || applying || isCurrent}
              onClick={onApply}
            >
              {applying ? '应用中…' : isCurrent ? '已在画布' : '应用到画布'}
            </Button>
          )}
          {allowActions && (
            <Button
              variant="outline"
              size="sm"
              disabled={!item.resolved_asset_id || downloading}
              onClick={onDownload}
            >
              {downloading ? '下载中…' : '下载单图'}
            </Button>
          )}
          <Button variant="outline" size="sm" onClick={onClose}>
            关闭预览
          </Button>
        </div>
      </footer>
    </Modal>
  )
}

function CompareModal({ pair, onClose }: { pair: ComparePair; onClose: () => void }) {
  return (
    <Modal label={`初稿与修复版对比 ${pair.id}`} onClose={onClose}>
      <header className="border-line flex items-center justify-between gap-3 border-b px-4 py-3">
        <div className="min-w-0">
          <p className="text-ink truncate text-sm font-medium">
            初稿与修复版对比 · {pair.id}
          </p>
          <p className="text-faint mt-0.5 text-[11px]">{pair.description}</p>
        </div>
        <Button variant="outline" size="sm" onClick={onClose}>
          关闭
        </Button>
      </header>

      <div className="scrollbar-slim bg-canvas grid min-h-0 flex-1 grid-cols-1 gap-3 overflow-y-auto p-3 sm:grid-cols-2">
        <figure className="min-w-0">
          <figcaption className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-muted text-xs font-medium">初稿</span>
            <span className="text-faint text-[10px] tabular-nums">
              {pair.before.width} × {pair.before.height}
            </span>
          </figcaption>
          <div className="bg-paper border-line flex max-h-[60vh] items-center justify-center overflow-hidden rounded-[12px] border p-1">
            <img
              src={pair.before.url}
              alt={`${pair.id} 初稿`}
              className="max-h-[58vh] w-full object-contain"
            />
          </div>
        </figure>
        <figure className="min-w-0">
          <figcaption className="mb-1.5 flex items-center justify-between gap-2">
            <span className="text-muted text-xs font-medium">修复版</span>
            <span className="text-faint text-[10px] tabular-nums">
              {pair.after.width} × {pair.after.height}
            </span>
          </figcaption>
          <div className="bg-paper border-line flex max-h-[60vh] items-center justify-center overflow-hidden rounded-[12px] border p-1">
            <img
              src={pair.after.url}
              alt={`${pair.id} 修复版`}
              className="max-h-[58vh] w-full object-contain"
            />
          </div>
        </figure>
      </div>

      <footer className="border-line flex flex-wrap items-center justify-between gap-2 border-t px-4 py-3">
        <span className="text-faint text-[11px]">
          {pair.ratio ? `比例 ${pair.ratio} · ` : ''}左侧为初稿，右侧为修复版
        </span>
        <Button variant="outline" size="sm" onClick={onClose}>
          关闭对比
        </Button>
      </footer>
    </Modal>
  )
}
