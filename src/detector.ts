import { findTikTokSignatures } from './tiktok'

export type Frame = { rgba: Uint8ClampedArray; width: number; height: number }
export type Region = {
  x: number; y: number; width: number; height: number
  mask: Uint8Array
  blend: Uint8Array
}

type Box = { left: number; top: number; right: number; bottom: number; pixels: number[]; peak: number }
export type Glyph = Box & { ink: number }

function components(scores: Float32Array | Uint8Array, width: number, height: number, threshold: number,
                    minPixels = Math.max(3, scores.length * .000035), maxPixels = Infinity) {
  const claimed = Uint8Array.from(scores, value => Number(value >= threshold))
  const queue = new Uint32Array(scores.length)
  const boxes: Box[] = []
  for (let i = 0; i < claimed.length; i++) {
    if (!claimed[i]) continue
    let size = 1
    queue[0] = i
    claimed[i] = 0
    const box: Box = { left: i % width, right: i % width, top: Math.floor(i / width), bottom: 0, pixels: [], peak: 0 }
    for (let p = 0; p < size; p++) {
      const current = queue[p]
      const x = current % width, y = Math.floor(current / width)
      box.left = Math.min(box.left, x)
      box.right = Math.max(box.right, x)
      box.bottom = Math.max(box.bottom, y)
      box.peak = Math.max(box.peak, scores[current])
      for (let yy = Math.max(0, y - 1); yy <= Math.min(height - 1, y + 1); yy++) {
        for (let xx = Math.max(0, x - 1); xx <= Math.min(width - 1, x + 1); xx++) {
          const next = yy * width + xx
          if (!claimed[next]) continue
          claimed[next] = 0
          queue[size++] = next
        }
      }
    }
    if (size >= minPixels && size <= maxPixels && box.peak >= Math.min(.95, threshold + .09)) {
      box.pixels = Array.from(queue.subarray(0, size))
      boxes.push(box)
    }
  }
  return boxes
}

function joinNearby(boxes: Box[], gap: number) {
  const joined: Box[] = []
  for (const box of boxes) {
    for (let i = 0; i < joined.length;) {
      const other = joined[i]
      if (box.left > other.right + gap || box.right < other.left - gap ||
          box.top > other.bottom + gap || box.bottom < other.top - gap) {
        i++
        continue
      }
      box.left = Math.min(box.left, other.left)
      box.right = Math.max(box.right, other.right)
      box.top = Math.min(box.top, other.top)
      box.bottom = Math.max(box.bottom, other.bottom)
      box.peak = Math.max(box.peak, other.peak)
      for (const pixel of other.pixels) box.pixels.push(pixel)
      joined.splice(i, 1)
      i = 0
    }
    joined.push(box)
  }
  return joined
}

export function prepareRegions(frame: Frame, scores: Float32Array, width: number, height: number, threshold: number) {
  // The note and adjacent handle provide stronger evidence than the generic detector.
  // Keep the edit local when that detector also proposes unverified parts of the scene.
  const confirmed = confirmTikTok(frame)
  if (confirmed.length) return { regions: confirmed, count: confirmed.length, uncertain: false, restricted: true }

  const boxes = components(scores, width, height, threshold)
  const coverage = boxes.reduce((sum, box) => sum + box.pixels.length, 0) / scores.length
  const blocked = () => ({ regions: [], count: 0, uncertain: true, restricted: true })
  if (coverage > .14 || boxes.length > 1500 ||
      boxes.some(box => box.pixels.length > scores.length * .05)) return blocked()
  // Use the confidence slider for the extent, while requiring a stronger seed in each group.
  const seed = Math.min(.98, Math.max(.90, threshold + .09))
  const groups = joinNearby(boxes, Math.max(3, Math.round(Math.min(width, height) * .022)))
    .filter(group => group.peak >= seed)
  if (groups.length > 14) return blocked()
  const scaleX = frame.width / width, scaleY = frame.height / height
  const pad = 3
  const regions: Region[] = []
  for (const box of groups) {
    const gridX = Math.max(0, box.left - pad)
    const gridY = Math.max(0, box.top - pad)
    const gridW = Math.min(width, box.right + pad + 1) - gridX
    const gridH = Math.min(height, box.bottom + pad + 1) - gridY
    const dilated = new Uint8Array(gridW * gridH)
    for (const i of box.pixels) {
      const cx = i % width - gridX, cy = Math.floor(i / width) - gridY
      for (let dy = -pad; dy <= pad; dy++) {
        for (let dx = -pad; dx <= pad; dx++) {
          const x = cx + dx, y = cy + dy
          if (x < 0 || y < 0 || x >= gridW || y >= gridH) continue
          const d = Math.hypot(dx, dy)
          if (d >= pad) continue
          const local = y * gridW + x
          dilated[local] = Math.max(dilated[local], Math.round(255 * Math.min(1, pad - d)))
        }
      }
    }
    const startX = Math.floor(gridX * scaleX), startY = Math.floor(gridY * scaleY)
    const endX = Math.min(frame.width, Math.ceil((gridX + gridW) * scaleX))
    const endY = Math.min(frame.height, Math.ceil((gridY + gridH) * scaleY))
    const alphaAt = (x: number, y: number) => {
      const sx = (x + .5) / scaleX - gridX - .5, sy = (y + .5) / scaleY - gridY - .5
      const x0 = Math.floor(sx), y0 = Math.floor(sy)
      const get = (xx: number, yy: number) => xx >= 0 && yy >= 0 && xx < gridW && yy < gridH ? dilated[yy * gridW + xx] : 0
      const a = get(x0, y0) * (1 - sx + x0) + get(x0 + 1, y0) * (sx - x0)
      const b = get(x0, y0 + 1) * (1 - sx + x0) + get(x0 + 1, y0 + 1) * (sx - x0)
      return Math.round(a * (1 - sy + y0) + b * (sy - y0))
    }
    // Restore in bounded windows. The context extends on both sides of each owned tile.
    for (let ty = startY; ty < endY; ty += 320) {
      for (let tx = startX; tx < endX; tx += 320) {
        const right = Math.min(endX, tx + 320), bottom = Math.min(endY, ty + 320)
        const x = Math.max(0, tx - 56), y = Math.max(0, ty - 56)
        const w = Math.min(frame.width, right + 56) - x, h = Math.min(frame.height, bottom + 56) - y
        const mask = new Uint8Array(w * h).fill(255)
        const blend = new Uint8Array(w * h)
        let active = false
        for (let py = Math.max(y, startY); py < Math.min(y + h, endY); py++) {
          for (let px = Math.max(x, startX); px < Math.min(x + w, endX); px++) {
            const alpha = alphaAt(px, py)
            if (!alpha) continue
            const i = (py - y) * w + px - x
            mask[i] = 0
            const overlap = 24
            if (px >= tx && px < Math.min(endX, right + overlap) &&
                py >= ty && py < Math.min(endY, bottom + overlap)) {
              const edgeX = tx === startX ? 1 : Math.min(1, (px - tx + 1) / overlap)
              const edgeY = ty === startY ? 1 : Math.min(1, (py - ty + 1) / overlap)
              blend[i] = Math.round(alpha * edgeX * edgeY)
              active = true
            }
          }
        }
        if (active) regions.push({ x, y, width: w, height: h, mask, blend })
        if (regions.length > 180) return blocked()
      }
    }
  }
  return { regions, count: groups.length, uncertain: false, restricted: false }
}

function confirmTikTok(frame: Frame): Region[] {
  const scale = Math.min(1, 1500 / Math.max(frame.width, frame.height))
  const width = Math.max(1, Math.round(frame.width * scale))
  const height = Math.max(1, Math.round(frame.height * scale))
  if (width < 45 || height < 12) return []
  const rx = frame.width / width, ry = frame.height / height
  const white = new Uint8Array(width * height)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (Math.floor(y * ry) * frame.width + Math.floor(x * rx)) * 4
      const r = frame.rgba[i], g = frame.rgba[i + 1], b = frame.rgba[i + 2]
      if (frame.rgba[i + 3] >= 250 && r + g + b >= 570 && Math.max(r, g, b) - Math.min(r, g, b) <= 27) {
        white[y * width + x] = 1
      }
    }
  }
  const glyphs = components(white, width, height, 1, 3, 125 * 125).filter(box => {
    const h = box.bottom - box.top + 1, w = box.right - box.left + 1
    return h <= 125 && w <= Math.max(30, h * 2.25) && box.pixels.length >= w * h * .14
  }).map(box => ({ ...box, ink: 1 }))
  const signatures = findTikTokSignatures(glyphs, width)
  if (signatures.length > 4) return []
  return signatures.flatMap(line => {
    const left = Math.floor(Math.min(...line.map(g => g.left)) * rx)
    const right = Math.ceil((Math.max(...line.map(g => g.right)) + 1) * rx)
    const top = Math.floor(Math.min(...line.map(g => g.top)) * ry)
    const bottom = Math.ceil((Math.max(...line.map(g => g.bottom)) + 1) * ry)
    const margin = Math.max(3, Math.ceil((bottom - top) * .16))
    if (right - left > Math.min(420, frame.width * .55) || bottom - top > frame.height * .13) return []
    const x = Math.max(0, left - 48), y = Math.max(0, top - 48)
    const w = Math.min(frame.width, right + 48) - x, h = Math.min(frame.height, bottom + 48) - y
    const mask = new Uint8Array(w * h).fill(255)
    const blend = new Uint8Array(w * h)
    for (let py = Math.max(y, top - margin - 2); py < Math.min(y + h, bottom + margin + 2); py++) {
      for (let px = Math.max(x, left - margin - 2); px < Math.min(x + w, right + margin + 2); px++) {
        const distance = Math.hypot(Math.max(0, left - px, px - right + 1), Math.max(0, top - py, py - bottom + 1))
        if (distance >= margin + 2) continue
        const index = (py - y) * w + px - x
        mask[index] = 0
        blend[index] = Math.round(Math.min(1, (margin + 2 - distance) / 2) * 255)
      }
    }
    return [{ x, y, width: w, height: h, mask, blend }]
  })
}
