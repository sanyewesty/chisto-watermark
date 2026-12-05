import type { Frame, Region } from './detector'

export type EditableMask = { width: number; height: number; alpha: Uint8Array<ArrayBuffer> }

const TILE = 320
const CONTEXT = 56

export function maskPreview(frame: Frame, regions: Region[]): EditableMask {
  const scale = Math.min(1, 640 / Math.max(frame.width, frame.height))
  const width = Math.max(1, Math.round(frame.width * scale))
  const height = Math.max(1, Math.round(frame.height * scale))
  const alpha = new Uint8Array(width * height)
  for (const region of regions) {
    for (let y = 0; y < region.height; y++) {
      const row = Math.floor((region.y + y) * height / frame.height) * width
      for (let x = 0; x < region.width; x++) {
        const index = row + Math.floor((region.x + x) * width / frame.width)
        const value = region.blend[y * region.width + x]
        alpha[index] = Math.max(alpha[index], value)
      }
    }
  }
  return { width, height, alpha }
}

export function* manualRegions(frame: Frame, edited: EditableMask): Generator<Region> {
  const { alpha, width, height } = edited
  const scaleX = width / frame.width, scaleY = height / frame.height
  let minX = width, minY = height, maxX = -1, maxY = -1
  for (let i = 0; i < alpha.length; i++) {
    if (!alpha[i]) continue
    const x = i % width, y = Math.floor(i / width)
    minX = Math.min(minX, x)
    minY = Math.min(minY, y)
    maxX = Math.max(maxX, x)
    maxY = Math.max(maxY, y)
  }
  if (maxX < 0) return

  const startX = Math.floor(minX / scaleX), startY = Math.floor(minY / scaleY)
  const endX = Math.min(frame.width, Math.ceil((maxX + 1) / scaleX))
  const endY = Math.min(frame.height, Math.ceil((maxY + 1) / scaleY))
  for (let top = startY; top < endY; top += TILE) {
    const bottom = Math.min(top + TILE, endY)
    for (let left = startX; left < endX; left += TILE) {
      const right = Math.min(left + TILE, endX)
      let active = false
      for (let y = Math.floor(top * scaleY); y < Math.ceil(bottom * scaleY) && !active; y++) {
        for (let x = Math.floor(left * scaleX); x < Math.ceil(right * scaleX) && !active; x++) {
          active = alpha[y * width + x] > 0
        }
      }
      if (!active) continue

      const x = Math.max(0, left - CONTEXT)
      const y = Math.max(0, top - CONTEXT)
      const w = Math.min(frame.width, right + CONTEXT) - x
      const h = Math.min(frame.height, bottom + CONTEXT) - y
      const mask = new Uint8Array(w * h).fill(255)
      const blend = new Uint8Array(w * h)
      for (let py = y; py < y + h; py++) {
        const row = Math.min(height - 1, Math.floor(py * scaleY)) * width
        for (let px = x; px < x + w; px++) {
          const value = alpha[row + Math.min(width - 1, Math.floor(px * scaleX))]
          if (!value) continue
          const i = (py - y) * w + px - x
          mask[i] = 0
          if (px >= left && px < right && py >= top && py < bottom) blend[i] = value
        }
      }
      yield { x, y, width: w, height: h, mask, blend }
    }
  }
}
