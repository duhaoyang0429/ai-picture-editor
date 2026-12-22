import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import type Konva from 'konva'
import {
  Circle,
  Group,
  Image as KonvaImage,
  Layer as KonvaLayer,
  Line,
  Rect,
  Stage,
  Text,
} from 'react-konva'

import type { Layer, LayerDocument } from '@/api/sessions'
import { SelectionOverlay } from '@/components/editor/SelectionOverlay'
import { canvasStamp, useHeldCanvas, type HeldCanvas } from '@/hooks/useHeldCanvas'
import { usePointPreview } from '@/hooks/usePointPreview'
import { useSelectStroke } from '@/hooks/useSelectStroke'
import { useCanvasImage } from '@/hooks/useCanvasImage'
import { useElementSize } from '@/hooks/useElementSize'
import { useCanvasView } from '@/stores/canvasView'
import { useEditorUi, type CanvasSelection } from '@/stores/editorUi'

const SWITCH_FADE_MS = 180

export default function CanvasStage({
  document,
  previous,
  urls,
  selection = null,
  onPoint,
  onStroke,
}: {
  document: LayerDocument
  previous: LayerDocument | null
  urls: Map<string, string>
  selection?: CanvasSelection | null
  onPoint?: (x: number, y: number) => void
  onStroke?: (points: { x: number; y: number }[]) => void
}) {
  const [containerRef, size] = useElementSize<HTMLDivElement>()
  const stageRef = useRef<Konva.Stage>(null)
  const scale = useCanvasView((state) => state.scale)
  const x = useCanvasView((state) => state.x)
  const y = useCanvasView((state) => state.y)
  const setViewport = useCanvasView((state) => state.setViewport)
  const fit = useCanvasView((state) => state.fit)
  const zoomByWheel = useCanvasView((state) => state.zoomByWheel)
  const panBy = useCanvasView((state) => state.panBy)
  const pan = useCanvasView((state) => state.pan)

  const compareOpen = useEditorUi((state) => state.compareOpen)
  const compareAt = useEditorUi((state) => state.compareAt)
  const setCompareAt = useEditorUi((state) => state.setCompareAt)
  const selectMode = useEditorUi((state) => state.selectMode)
  const shown = useHeldCanvas(document, urls)
  const canvas = shown.document
  const images = shown.urls
  const shownRef = useRef(shown)
  const [ghost, setGhost] = useState<GhostFrame | null>(null)
  const [ghostOpacity, setGhostOpacity] = useState(0)
  const stroke = useSelectStroke()
  const point = usePointPreview(canvas, images)
  const selecting = Boolean(selectMode)
  const stageDraggable = !selecting
  const stopBrush = useRef<(() => void) | null>(null)

  useEffect(() => () => stopBrush.current?.(), [])

  const settleOverlay = useCallback(() => {
    stroke.settle()
    point.settle()
  }, [stroke.settle, point.settle])

  useEffect(() => {
    if (!selection) settleOverlay()
  }, [selection, settleOverlay])

  useEffect(() => {
    if (selectMode !== 'point') point.settle()
  }, [selectMode, point.settle])

  const fitted = useRef('')

  const canvasPoint = (stage: Konva.Stage | null) => {
    const pointer = stage?.getRelativePointerPosition()
    if (!pointer) return null
    const x = pointer.x / canvas.width
    const y = pointer.y / canvas.height
    if (x < 0 || y < 0 || x > 1 || y > 1) return null
    return { x, y }
  }

  useEffect(() => {
    setViewport(size)
  }, [size, setViewport])

  useLayoutEffect(() => {
    const prev = shownRef.current
    shownRef.current = shown
    if (canvasStamp(prev.document) === canvasStamp(shown.document)) return
    const view = useCanvasView.getState()
    setGhost({
      document: prev.document,
      urls: prev.urls,
      scale: view.scale,
      x: view.x,
      y: view.y,
    })
    setGhostOpacity(1)
  }, [shown])

  useLayoutEffect(() => {
    if (!size.width || !size.height) return
    const shape = `${canvas.width}x${canvas.height}`
    if (fitted.current === shape) return
    // 切图改画幅时一次对齐，不走适应缓动，否则同尺寸硬切、不同尺寸又会缩放到位
    fit(canvas, { animate: false })
    fitted.current = shape
  }, [size.width, size.height, canvas, fit])

  useEffect(() => {
    if (!ghost || ghostOpacity === 0) return
    const frame = requestAnimationFrame(() => setGhostOpacity(0))
    return () => cancelAnimationFrame(frame)
  }, [ghost, ghostOpacity])

  const split = canvas.width * compareAt
  const compareWith = compareOpen ? previous : null

  return (
    <div
      ref={containerRef}
      className={`bg-canvas relative h-full w-full overflow-hidden ${selectMode === 'brush' ? 'touch-none' : ''} ${
        selecting ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'
      }`}
      onPointerDown={(event) => {
        const stage = stageRef.current
        if (selectMode !== 'brush' || !onStroke || !stage || !event.isPrimary || event.button !== 0) return
        stage.setPointersPositions(event.nativeEvent)
        const start = canvasPoint(stage)
        if (!start) return
        stopBrush.current?.()
        const onMove = (moveEvent: PointerEvent) => {
          const live = stageRef.current
          if (!live) return
          live.setPointersPositions(moveEvent)
          const next = canvasPoint(live)
          if (next) stroke.move(next)
        }
        const onUp = () => {
          stopBrush.current?.()
          const points = stroke.end()
          if (points.length) onStroke(points)
        }
        const onCancel = () => {
          stopBrush.current?.()
          stroke.settle()
        }
        const stop = () => {
          window.removeEventListener('pointermove', onMove)
          window.removeEventListener('pointerup', onUp)
          window.removeEventListener('pointercancel', onCancel)
          stopBrush.current = null
        }
        stopBrush.current = stop
        window.addEventListener('pointermove', onMove)
        window.addEventListener('pointerup', onUp)
        window.addEventListener('pointercancel', onCancel)
        stroke.start(start)
      }}
    >
      <Stage
        ref={stageRef}
        width={size.width}
        height={size.height}
        x={x}
        y={y}
        scaleX={scale}
        scaleY={scale}
        draggable={stageDraggable}
        onClick={(event) => {
          if (selectMode !== 'point' || !onPoint) return
          const picked = canvasPoint(event.target.getStage())
          if (!picked) return
          point.pick(picked, selection?.markers ?? [])
          onPoint(picked.x, picked.y)
        }}
        onDragMove={(event) => {
          if (event.target !== event.target.getStage()) return
          pan({ x: event.target.x(), y: event.target.y() })
        }}
        onDblClick={(event) => {
          if (selecting || event.target !== event.target.getStage()) return
          fit(canvas)
        }}
        onWheel={(event) => {
          event.evt.preventDefault()
          // 捏合与 ⌘ 滚动缩放，普通滚动平移，与主流画布一致
          if (event.evt.ctrlKey || event.evt.metaKey) {
            const pointer = event.target.getStage()?.getPointerPosition()
            zoomByWheel(event.evt.deltaY, pointer ?? undefined)
            return
          }
          panBy(-event.evt.deltaX, -event.evt.deltaY)
        }}
      >
        <CanvasBoard width={canvas.width} height={canvas.height} />

        {compareWith ? (
          <>
            <DocumentLayer
              document={compareWith}
              urls={images}
              clip={{ x: 0, y: 0, width: split, height: canvas.height }}
            />
            <DocumentLayer
              document={canvas}
              urls={images}
              clip={{
                x: split,
                y: 0,
                width: canvas.width - split,
                height: canvas.height,
              }}
            />
          </>
        ) : (
          <DocumentLayer document={canvas} urls={images} />
        )}

        {compareWith && (
          <CompareDivider canvas={canvas} split={split} scale={scale} onChange={setCompareAt} />
        )}

        {(selection || stroke.draft.length > 0 || point.active) && (
          <SelectionOverlay
            document={canvas}
            selection={selection}
            scale={scale}
            draft={stroke.draft}
            pending={stroke.pending}
            preview={point.preview}
            markers={point.markers.length ? point.markers : selection?.markers}
            onMaskReady={settleOverlay}
          />
        )}
      </Stage>
      {ghost && (
        <CanvasGhost
          key={canvasStamp(ghost.document)}
          frame={ghost}
          opacity={ghostOpacity}
          size={size}
          onFaded={() => {
            setGhost(null)
            setGhostOpacity(0)
          }}
        />
      )}
    </div>
  )
}

type GhostFrame = HeldCanvas & { scale: number; x: number; y: number }

function CanvasBoard({ width, height }: { width: number; height: number }) {
  return (
    <KonvaLayer listening={false}>
      <Rect
        width={width}
        height={height}
        fill="#ffffff"
        shadowColor="#141a14"
        shadowBlur={32}
        shadowOpacity={0.16}
      />
    </KonvaLayer>
  )
}

function CanvasGhost({
  frame,
  opacity,
  size,
  onFaded,
}: {
  frame: GhostFrame
  opacity: number
  size: { width: number; height: number }
  onFaded: () => void
}) {
  return (
    <div
      className="pointer-events-none absolute inset-0"
      style={{ opacity, transition: `opacity ${SWITCH_FADE_MS}ms ease-out` }}
      onTransitionEnd={(event) => {
        if (event.propertyName === 'opacity' && opacity === 0) onFaded()
      }}
    >
      <Stage
        width={size.width}
        height={size.height}
        x={frame.x}
        y={frame.y}
        scaleX={frame.scale}
        scaleY={frame.scale}
        listening={false}
      >
        <CanvasBoard width={frame.document.width} height={frame.document.height} />
        <DocumentLayer document={frame.document} urls={frame.urls} />
      </Stage>
    </div>
  )
}

function DocumentLayer({
  document,
  urls,
  clip,
}: {
  document: LayerDocument
  urls: Map<string, string>
  clip?: { x: number; y: number; width: number; height: number }
}) {
  const layers = document.layers.filter((layer) => layer.visible)

  return (
    <KonvaLayer
      listening={false}
      clipX={clip?.x ?? 0}
      clipY={clip?.y ?? 0}
      clipWidth={clip?.width ?? document.width}
      clipHeight={clip?.height ?? document.height}
    >
      {layers.map((layer) =>
        layer.kind === 'text' ? (
          <TextLayer key={layer.id} layer={layer} />
        ) : layer.kind === 'image' ? (
          <ImageLayer
            key={layer.id}
            layer={layer}
            url={layer.asset_id ? urls.get(layer.asset_id) : undefined}
          />
        ) : null,
      )}
    </KonvaLayer>
  )
}

function TextLayer({ layer }: { layer: Layer }) {
  const { transform } = layer
  return (
    <Text
      text={layer.text ?? layer.name}
      x={transform.x + layer.width / 2}
      y={transform.y + layer.height / 2}
      offsetX={layer.width / 2}
      offsetY={layer.height / 2}
      width={layer.width}
      height={layer.height}
      fontSize={layer.font_size ?? Math.max(12, layer.height * 0.72)}
      fill={layer.fill ?? '#141414'}
      align="center"
      verticalAlign="middle"
      scaleX={transform.scale_x}
      scaleY={transform.scale_y}
      rotation={transform.rotation}
      opacity={layer.opacity}
      listening={false}
    />
  )
}

function ImageLayer({ layer, url }: { layer: Layer; url: string | undefined }) {
  const image = useCanvasImage(url)
  if (!image) return null

  const { transform } = layer
  return (
    <KonvaImage
      image={image.element}
      x={transform.x + layer.width / 2}
      y={transform.y + layer.height / 2}
      offsetX={layer.width / 2}
      offsetY={layer.height / 2}
      width={layer.width}
      height={layer.height}
      scaleX={transform.scale_x}
      scaleY={transform.scale_y}
      rotation={transform.rotation}
      opacity={layer.opacity}
      listening={false}
    />
  )
}

/** 对比分割线随画布一起缩放平移，手柄与线宽保持屏幕尺寸不变。 */
function CompareDivider({
  canvas,
  split,
  scale,
  onChange,
}: {
  canvas: LayerDocument
  split: number
  scale: number
  onChange: (value: number) => void
}) {
  const cursor = (node: Konva.Node, shape: string) => {
    const container = node.getStage()?.container()
    if (container) container.style.cursor = shape
  }

  return (
    <KonvaLayer>
      <Line
        points={[split, 0, split, canvas.height]}
        stroke="#ffffff"
        strokeWidth={2}
        strokeScaleEnabled={false}
        shadowColor="#141a14"
        shadowBlur={8}
        shadowOpacity={0.45}
        listening={false}
      />
      <Group
        x={split}
        y={canvas.height / 2}
        scaleX={1 / scale}
        scaleY={1 / scale}
        draggable
        onMouseEnter={(event) => cursor(event.target, 'ew-resize')}
        onMouseLeave={(event) => cursor(event.target, '')}
        onDragMove={(event) => {
          const node = event.target
          // 直接用画布坐标系下的指针位置，手柄自身的反向缩放不参与换算
          const pointer = node.getStage()?.getRelativePointerPosition()
          if (!pointer) return
          const next = Math.min(canvas.width, Math.max(0, pointer.x))
          node.position({ x: next, y: canvas.height / 2 })
          onChange(next / canvas.width)
        }}
      >
        <Circle
          radius={15}
          fill="#ffffff"
          shadowColor="#141a14"
          shadowBlur={10}
          shadowOpacity={0.3}
        />
        <Line points={[-7, -4, -11, 0, -7, 4]} stroke="#6f746f" strokeWidth={1.6} lineCap="round" />
        <Line points={[7, -4, 11, 0, 7, 4]} stroke="#6f746f" strokeWidth={1.6} lineCap="round" />
      </Group>
    </KonvaLayer>
  )
}
