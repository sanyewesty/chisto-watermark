import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { Brush, Eraser } from 'lucide-react'
import type { EditableMask } from './cleaner'

type Point = { x: number; y: number }
type Props = {
  url: string
  initialMask?: EditableMask
  pending: boolean
  onChange: (mask: EditableMask) => void
  onApply: (mask: EditableMask) => void
  onClose: () => void
}

const INK = '#ffae42'
const cursorSteps: Record<string, Point> = {
  ArrowUp: { x: 0, y: -1 }, ArrowDown: { x: 0, y: 1 }, ArrowLeft: { x: -1, y: 0 }, ArrowRight: { x: 1, y: 0 },
}

export function MaskEditor({ url, initialMask, pending, onChange, onApply, onClose }: Props) {
  const overlay = useRef<HTMLCanvasElement>(null)
  const keyboardHelp = useId()
  const drawing = useRef<{ id: number; point: Point }>()
  const [canvasMask, setCanvasMask] = useState<EditableMask>()
  const [erase, setErase] = useState(false)
  const [brushSize, setBrushSize] = useState(24)
  const [displayWidth, setDisplayWidth] = useState(0)
  const [failed, setFailed] = useState(false)
  const [cursor, setCursor] = useState<Point>({ x: .5, y: .5 })
  const hasMarks = useMemo(() => canvasMask?.alpha.some(value => value > 0) ?? false, [canvasMask])

  useEffect(() => {
    const canvas = overlay.current
    return () => { if (canvas) canvas.width = canvas.height = 1 }
  }, [])

  function initialize(image: HTMLImageElement) {
    const canvas = overlay.current
    const context = canvas?.getContext('2d', { willReadFrequently: true })
    if (!canvas || !context) return
    const scale = Math.min(1, 960 / Math.max(image.naturalWidth, image.naturalHeight))
    const width = Math.max(1, Math.round(image.naturalWidth * scale))
    const height = Math.max(1, Math.round(image.naturalHeight * scale))
    canvas.width = width
    canvas.height = height
    const alpha = new Uint8Array(width * height)
    if (initialMask) {
      const pixels = context.createImageData(width, height)
      for (let y = 0; y < height; y++) {
        const sy = Math.floor(y * initialMask.height / height)
        for (let x = 0; x < width; x++) {
          const i = y * width + x
          const sx = Math.floor(x * initialMask.width / width)
          alpha[i] = initialMask.alpha[sy * initialMask.width + sx]
          const offset = i * 4
          pixels.data[offset] = 255
          pixels.data[offset + 1] = 174
          pixels.data[offset + 2] = 66
          pixels.data[offset + 3] = alpha[i]
        }
      }
      context.putImageData(pixels, 0, 0)
    }
    setDisplayWidth(Math.min(820, 500 * width / height))
    setCanvasMask({ width, height, alpha })
  }

  function commitStroke(canvas: HTMLCanvasElement) {
    const { width, height } = canvas
    const pixels = canvas.getContext('2d')?.getImageData(0, 0, width, height).data
    if (!pixels) return
    const alpha = new Uint8Array(width * height)
    for (let i = 0; i < alpha.length; i++) alpha[i] = pixels[i * 4 + 3]
    const mask = { width, height, alpha }
    setCanvasMask(mask)
    onChange(mask)
  }

  function draw(canvas: HTMLCanvasElement, point: Point, size: number, previous?: Point) {
    const context = canvas.getContext('2d')
    if (!context) return
    context.globalCompositeOperation = erase ? 'destination-out' : 'source-over'
    context.fillStyle = context.strokeStyle = INK
    context.lineWidth = size
    context.lineCap = 'round'
    context.beginPath()
    if (previous) {
      context.moveTo(previous.x, previous.y)
      context.lineTo(point.x, point.y)
      context.stroke()
    } else {
      context.arc(point.x, point.y, context.lineWidth / 2, 0, Math.PI * 2)
      context.fill()
    }
  }

  function paint(event: PointerEvent<HTMLCanvasElement>, previous?: Point) {
    const canvas = event.currentTarget
    const box = canvas.getBoundingClientRect()
    const scale = canvas.width / box.width
    const point = { x: (event.clientX - box.left) * scale, y: (event.clientY - box.top) * canvas.height / box.height }
    draw(canvas, point, brushSize * scale, previous)
    return point
  }

  function finish(event: PointerEvent<HTMLCanvasElement>) {
    if (drawing.current?.id !== event.pointerId) return
    drawing.current = undefined
    commitStroke(event.currentTarget)
  }

  function handleKeyboard(event: KeyboardEvent<HTMLCanvasElement>) {
    const canvas = event.currentTarget
    const box = canvas.getBoundingClientRect()
    const step = cursorSteps[event.key]
    if (step) {
      event.preventDefault()
      const speed = event.shiftKey ? 24 : 6
      setCursor(({ x, y }) => ({
        x: Math.max(0, Math.min(1, x + step.x * speed / box.width)),
        y: Math.max(0, Math.min(1, y + step.y * speed / box.height)),
      }))
    }
    if (event.key === ' ') {
      event.preventDefault()
      draw(canvas, { x: cursor.x * canvas.width, y: cursor.y * canvas.height }, brushSize * canvas.width / box.width)
      commitStroke(canvas)
    }
  }

  function clear() {
    const canvas = overlay.current
    if (!canvas) return
    canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
    commitStroke(canvas)
  }

  return <section className="mask-editor" aria-label="Редактор маски">
    <div className="mask-controls">
      <button type="button" className="secondary" aria-pressed={!erase} onClick={() => setErase(false)}><Brush size={16} /> Кисть</button>
      <button type="button" className="secondary" aria-pressed={erase} onClick={() => setErase(true)}><Eraser size={16} /> Ластик</button>
      <label className="mask-size">Размер {brushSize} px
        <input type="range" aria-label="Размер кисти" min="6" max="100" value={brushSize}
          onChange={event => setBrushSize(event.currentTarget.valueAsNumber)} />
      </label>
      <button type="button" className="secondary" disabled={!hasMarks} onClick={clear}>Очистить маску</button>
    </div>
    <p className="mask-hint">Закрасьте водяной знак. Восстановление затронет отмеченную область.</p>
    <p className="sr-only" id={keyboardHelp}>Стрелки перемещают курсор. Пробел наносит кисть или ластик.</p>
    <div className="mask-surface" style={displayWidth ? { maxWidth: displayWidth } : undefined}>
      <img src={url} alt="Изображение для разметки" draggable={false}
        onLoad={event => initialize(event.currentTarget)} onError={() => setFailed(true)} />
      <canvas ref={overlay} tabIndex={0} aria-label="Маска водяного знака" aria-describedby={keyboardHelp}
        className={erase ? 'is-erasing' : undefined} onKeyDown={handleKeyboard}
        hidden={!canvasMask} onPointerDown={event => {
          if (drawing.current || event.button !== 0) return
          event.currentTarget.setPointerCapture(event.pointerId)
          drawing.current = { id: event.pointerId, point: paint(event) }
        }} onPointerMove={event => {
          if (drawing.current?.id === event.pointerId) drawing.current.point = paint(event, drawing.current.point)
        }} onPointerUp={finish} onPointerCancel={finish} onLostPointerCapture={finish} />
      <span className="mask-keyboard-cursor" aria-hidden="true"
        style={{ left: `${cursor.x * 100}%`, top: `${cursor.y * 100}%`, width: brushSize, height: brushSize }} />
    </div>
    {failed && <p className="feedback" role="alert">Не удалось открыть оригинал.</p>}
    <div className="mask-controls">
      <button type="button" className="primary mask-apply" disabled={pending || !hasMarks}
        onClick={() => { if (canvasMask) onApply(canvasMask) }}>Применить маску</button>
      <button type="button" className="secondary" onClick={onClose}>К предпросмотру</button>
    </div>
  </section>
}
