import { Tensor, type InferenceSession } from 'onnxruntime-web/webgpu'
import type { Frame } from './detector'

const SIDE = 160
const PLANE = SIDE * SIDE
const mean = [.485, .456, .406]
const std = [.229, .224, .225]
const limit = (value: number, max: number) => Math.min(max, Math.max(0, value))
const mix = (a: number, b: number, t: number) => a + (b - a) * t

export async function inferMask(model: InferenceSession, frame: Frame) {
  const scale = Math.min(1, 640 / Math.max(frame.width, frame.height))
  const width = Math.max(1, Math.round(frame.width * scale))
  const height = Math.max(1, Math.round(frame.height * scale))
  const scores = new Float32Array(width * height)
  const crops = [{ x: 0, y: 0, w: width, h: height }]
  if (Math.max(width, height) >= 440) {
    const w = Math.ceil(width * .62), h = Math.ceil(height * .62)
    for (const y of [0, height - h]) for (const x of [0, width - w]) crops.push({ x, y, w, h })
  }
  const localScores = crops.length > 1 ? new Float32Array(scores.length) : scores
  for (const [index, crop] of crops.entries()) {
    const target = index ? localScores : scores
    const data = new Float32Array(3 * PLANE)
    for (let y = 0; y < SIDE; y++) {
      const fy = limit((crop.y + (y + .5) * crop.h / SIDE) * frame.height / height - .5, frame.height - 1)
      const y0 = Math.floor(fy), y1 = Math.min(y0 + 1, frame.height - 1)
      for (let x = 0; x < SIDE; x++) {
        const fx = limit((crop.x + (x + .5) * crop.w / SIDE) * frame.width / width - .5, frame.width - 1)
        const x0 = Math.floor(fx), x1 = Math.min(x0 + 1, frame.width - 1)
        for (let c = 0; c < 3; c++) {
          const a = mix(frame.rgba[(y0 * frame.width + x0) * 4 + c], frame.rgba[(y0 * frame.width + x1) * 4 + c], fx - x0)
          const b = mix(frame.rgba[(y1 * frame.width + x0) * 4 + c], frame.rgba[(y1 * frame.width + x1) * 4 + c], fx - x0)
          data[c * PLANE + y * SIDE + x] = (mix(a, b, fy - y0) / 255 - mean[c]) / std[c]
        }
      }
    }
    const input = new Tensor('float32', data, [1, 3, SIDE, SIDE])
    let output: Tensor | undefined
    try {
      output = (await model.run({ image: input })).probability
      const probability = output.data
      if (!(probability instanceof Float32Array) || probability.length !== PLANE) throw new Error('Неверный формат маски')
      for (let y = 0; y < crop.h; y++) {
        const sy = limit((y + .5) * SIDE / crop.h - .5, SIDE - 1)
        const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, SIDE - 1)
        for (let x = 0; x < crop.w; x++) {
          const sx = limit((x + .5) * SIDE / crop.w - .5, SIDE - 1)
          const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, SIDE - 1)
          const a = mix(probability[y0 * SIDE + x0], probability[y0 * SIDE + x1], sx - x0)
          const b = mix(probability[y1 * SIDE + x0], probability[y1 * SIDE + x1], sx - x0)
          const edge = Math.min(
            crop.x ? x : Infinity, crop.y ? y : Infinity,
            crop.x + crop.w < width ? crop.w - 1 - x : Infinity,
            crop.y + crop.h < height ? crop.h - 1 - y : Infinity,
          )
          const i = (crop.y + y) * width + crop.x + x
          target[i] = Math.max(target[i], mix(a, b, sy - y0) * Math.min(1, edge / 18))
        }
      }
    } finally {
      input.dispose()
      output?.dispose()
    }
  }
  if (localScores !== scores) {
    for (let i = 0; i < scores.length; i++) {
      // Reinforce agreement across scales without requiring small glyphs to survive the full-frame view.
      scores[i] = .75 * Math.max(scores[i], localScores[i]) + .25 * Math.min(scores[i], localScores[i])
    }
  }
  return { scores, width, height }
}
