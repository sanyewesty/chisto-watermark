import type { WorkerReply, WorkerRequest } from './cleaner.worker'
import type { EditableMask } from './editor-mask'

export type { EditableMask } from './editor-mask'

type Result = { output?: Blob; mask?: EditableMask; regions: number; uncertain: boolean; restricted: boolean; backend: 'webgpu' | 'wasm' }
type Done = Extract<WorkerReply, { kind: 'done' }>

export function createCleaner(threshold: number, download: (received: number, total: number) => void) {
  let worker: Worker | undefined
  const base = new URL(`${import.meta.env.BASE_URL}models/`, document.baseURI).href
  const forceWasm = new URLSearchParams(location.search).has('wasm')

  function dispose() {
    worker?.terminate()
    worker = undefined
  }

  function analyze(input: WorkerRequest, progress: (value: number) => void) {
    const current = worker ??= new Worker(new URL('./cleaner.worker.ts', import.meta.url), { type: 'module' })
    return new Promise<Done>((resolve, reject) => {
      let stop: number
      function timedOut() {
        finish()
        dispose()
        reject(new Error('Браузер не завершил восстановление вовремя'))
      }
      function keepAlive() {
        window.clearTimeout(stop)
        stop = window.setTimeout(timedOut, 240_000)
      }
      keepAlive()
      function finish() {
        window.clearTimeout(stop)
        current.onmessage = null
        current.onerror = null
        current.onmessageerror = null
      }
      current.onmessage = ({ data }: MessageEvent<WorkerReply>) => {
        if (data.kind === 'download') {
          keepAlive()
          download(data.received, data.total)
          return
        }
        if (data.kind === 'progress') {
          keepAlive()
          progress(data.progress)
          return
        }
        finish()
        if (data.kind === 'error') {
          dispose()
          console.error('Локальное восстановление:', data.message)
          reject(new Error('Локальное восстановление не запустилось или прервалось'))
        } else {
          resolve(data)
        }
      }
      current.onerror = current.onmessageerror = () => {
        finish()
        dispose()
        reject(new Error('Браузер прервал локальную обработку'))
      }
      try {
        const transfer = [input.rgba.buffer]
        if (input.edited) transfer.push(input.edited.alpha.buffer)
        current.postMessage(input, transfer)
      } catch (error) {
        finish()
        dispose()
        reject(error)
      }
    })
  }

  async function process(file: File, maxPixels: number, progress: (value: number) => void, edited?: EditableMask): Promise<Result> {
    const canvas = document.createElement('canvas')
    try {
      await drawOriginal(file, canvas, maxPixels)
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (!context) throw new Error('Canvas недоступен')
      const { width, height } = canvas
      const rgba = context.getImageData(0, 0, width, height).data
      // The worker owns the pixels while inference runs.
      canvas.width = canvas.height = 1
      const { rgba: restored, mask, regions, uncertain, restricted, backend } = await analyze(
        { rgba, width, height, base, threshold, forceWasm, edited }, progress,
      )
      const result = { mask, regions, uncertain, restricted, backend }
      if (!restored || result.uncertain) return result
      canvas.width = width
      canvas.height = height
      context.putImageData(new ImageData(restored, width, height), 0, 0)
      progress(95)
      const output = await new Promise<Blob>((resolve, reject) =>
        canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Не удалось сохранить PNG')), 'image/png'),
      )
      return { ...result, output }
    } finally {
      canvas.width = canvas.height = 1
    }
  }

  return {
    clean: (file: File, maxPixels: number, progress: (value: number) => void) => process(file, maxPixels, progress),
    restore: (file: File, maxPixels: number, mask: EditableMask, progress: (value: number) => void) =>
      process(file, maxPixels, progress, { ...mask, alpha: mask.alpha.slice() }),
    dispose,
  }
}

async function drawOriginal(file: File, canvas: HTMLCanvasElement, maxPixels: number) {
  const url = URL.createObjectURL(file)
  const image = new Image()
  try {
    await new Promise<void>((resolve, reject) => {
      image.onload = () => resolve()
      image.onerror = () => reject(new Error('Не удалось открыть изображение'))
      image.src = url
    })
    if (image.naturalWidth * image.naturalHeight > maxPixels || Math.max(image.naturalWidth, image.naturalHeight) > 16384) {
      throw new Error(`Изображение превышает предел ${maxPixels / 1_000_000} Мп или 16384 px по стороне`)
    }
    canvas.width = image.naturalWidth
    canvas.height = image.naturalHeight
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('Canvas недоступен')
    context.drawImage(image, 0, 0)
  } finally {
    image.removeAttribute('src')
    URL.revokeObjectURL(url)
  }
}
