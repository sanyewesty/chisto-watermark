import { Tensor, type InferenceSession } from 'onnxruntime-web/webgpu'
import type { Frame, Region } from './detector'

const SIDE = 512
const PLANE = SIDE * SIDE
export const MAX_WINDOW = 432

function reflect(pixel: number, size: number) {
  if (size === 1) return 0
  const period = 2 * (size - 1)
  const position = ((pixel % period) + period) % period
  return Math.min(position, period - position)
}

function coordinates(length: number, scale: number) {
  const low = new Uint16Array(SIDE)
  const high = new Uint16Array(SIDE)
  const weight = new Float32Array(SIDE)
  const start = (SIDE - length * scale) / 2
  for (let i = 0; i < SIDE; i++) {
    const position = (i - start + .5) / scale - .5
    const pixel = Math.floor(position)
    low[i] = reflect(pixel, length)
    high[i] = reflect(pixel + 1, length)
    weight[i] = position - pixel
  }
  return { low, high, weight, start }
}

function mix(a: number, b: number, fraction: number) {
  return a + (b - a) * fraction
}

export async function restoreRegion(model: InferenceSession, frame: Frame, region: Region) {
  const { x, y, width, height, mask, blend } = region
  const scale = SIDE / Math.max(width, height)
  const cx = coordinates(width, scale), cy = coordinates(height, scale)
  const data = new Float32Array(4 * PLANE)
  for (let row = 0; row < SIDE; row++) {
    const sy0 = cy.low[row], sy1 = cy.high[row], ty = cy.weight[row]
    for (let col = 0; col < SIDE; col++) {
      const sx0 = cx.low[col], sx1 = cx.high[col], tx = cx.weight[col]
      const p = row * SIDE + col
      // Include antialiased edge samples that would otherwise carry watermark color into the hole.
      if ((!mask[sy0 * width + sx0] && tx < 1 && ty < 1) ||
          (!mask[sy0 * width + sx1] && tx > 0 && ty < 1) ||
          (!mask[sy1 * width + sx0] && tx < 1 && ty > 0) ||
          (!mask[sy1 * width + sx1] && tx > 0 && ty > 0)) {
        data[3 * PLANE + p] = 1
        continue
      }
      const p00 = ((y + sy0) * frame.width + x + sx0) * 4
      const p01 = ((y + sy0) * frame.width + x + sx1) * 4
      const p10 = ((y + sy1) * frame.width + x + sx0) * 4
      const p11 = ((y + sy1) * frame.width + x + sx1) * 4
      for (let c = 0; c < 3; c++) {
        const upper = mix(frame.rgba[p00 + c], frame.rgba[p01 + c], tx)
        const lower = mix(frame.rgba[p10 + c], frame.rgba[p11 + c], tx)
        data[c * PLANE + p] = mix(upper, lower, ty) / 255
      }
    }
  }

  const input = new Tensor('float32', data, [1, 4, SIDE, SIDE])
  let output: Tensor | undefined
  try {
    output = (await model.run({ input })).output
    const restored = output.data
    if (!(restored instanceof Float32Array) || restored.length !== 3 * PLANE) {
      throw new Error('Неожиданный формат результата LaMa')
    }
    for (let row = 0; row < height; row++) {
      const sy = Math.max(0, Math.min(SIDE - 1, cy.start + (row + .5) * scale - .5))
      const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, SIDE - 1)
      for (let col = 0; col < width; col++) {
        const alpha = blend[row * width + col] / 255
        if (!alpha) continue
        const sx = Math.max(0, Math.min(SIDE - 1, cx.start + (col + .5) * scale - .5))
        const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, SIDE - 1)
        const p = ((y + row) * frame.width + x + col) * 4
        for (let c = 0; c < 3; c++) {
          const plane = c * PLANE
          const upper = mix(restored[plane + y0 * SIDE + x0], restored[plane + y0 * SIDE + x1], sx - x0)
          const lower = mix(restored[plane + y1 * SIDE + x0], restored[plane + y1 * SIDE + x1], sx - x0)
          const predicted = Math.min(1, Math.max(0, mix(upper, lower, sy - y0))) * 255
          frame.rgba[p + c] = mix(frame.rgba[p + c], predicted, alpha)
        }
      }
    }
  } finally {
    input.dispose()
    output?.dispose()
  }
}

export function combineRegions(regions: Region[]) {
  if (regions.length < 2) return regions
  const x = Math.min(...regions.map(region => region.x))
  const y = Math.min(...regions.map(region => region.y))
  const width = Math.max(...regions.map(region => region.x + region.width)) - x
  const height = Math.max(...regions.map(region => region.y + region.height)) - y
  if (width > MAX_WINDOW || height > MAX_WINDOW) return regions

  const mask = new Uint8Array(width * height).fill(255)
  const blend = new Uint8Array(width * height)
  for (const region of regions) {
    for (let row = 0; row < region.height; row++) {
      const offset = (row + region.y - y) * width + region.x - x
      for (let col = 0; col < region.width; col++) {
        const source = row * region.width + col
        const target = offset + col
        mask[target] = Math.min(mask[target], region.mask[source])
        blend[target] = Math.max(blend[target], region.blend[source])
      }
    }
  }
  return [{ x, y, width, height, mask, blend }]
}
