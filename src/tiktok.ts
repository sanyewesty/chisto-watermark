import type { Glyph } from './detector'

// Interior and exterior samples of the white note and the adjacent @ glyph.
// Edge samples (+) are ignored so that antialiasing and resizing can vary.
const noteShape = [
  '......+#+...', '......+##+..', '......+####+', '......+####+',
  '..+++.+#++++', '.+###.+#+...', '+##...+#+...', '+#+...+#+...',
  '+##...##+...', '+##+.+##+...', '.+#####+....', '..++++......',
]
const atShape = [
  '..+##+##+...', '.+##+.++#+..', '+##.+++.+#+.', '+#+.###++#+.',
  '++.++.+#.##.', '++.++..#.+#.', '++.+#++#+##.', '++.+#######.',
  '.##..++.+...', '.##+...+....', '..+#####+...', '...+++++....',
]
const openAtShape = [
  '...+####+...', '.+#+....+#+.', '.#+.++++++#.', '++.+#+##+.#+',
  '#.+#+..#+.++', '#.+#...#+.++', '#.++...#..#+', '#.++..##.+#.',
  '#++#+#####+.', '+#.+++.++.##', '.+#+....+##.', '..++#####+..',
]

const heightOf = (glyph: Glyph) => glyph.bottom - glyph.top + 1
const widthOf = (glyph: Glyph) => glyph.right - glyph.left + 1

function firstAtOrAfter(glyphs: Glyph[], left: number) {
  let low = 0, high = glyphs.length
  while (low < high) {
    const middle = Math.floor((low + high) / 2)
    if (glyphs[middle].left < left) low = middle + 1
    else high = middle
  }
  return low
}

function shapeError(glyph: Glyph, stride: number, template: string[]) {
  const width = widthOf(glyph)
  const height = heightOf(glyph)
  const occupancy = new Uint16Array(144)
  const sampleCounts = new Uint16Array(144)
  for (const pixel of glyph.pixels) {
    const x = pixel % stride - glyph.left
    const y = Math.floor(pixel / stride) - glyph.top
    occupancy[Math.floor(y * 12 / height) * 12 + Math.floor(x * 12 / width)]++
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      sampleCounts[Math.floor(y * 12 / height) * 12 + Math.floor(x * 12 / width)]++
    }
  }
  let inside = 0, outside = 0, missed = 0, spill = 0
  for (let i = 0; i < occupancy.length; i++) {
    if (!sampleCounts[i]) continue
    const amount = occupancy[i] / sampleCounts[i]
    const expected = template[Math.floor(i / 12)][i % 12]
    if (expected === '#') {
      missed += 1 - amount
      inside++
    } else if (expected === '.') {
      spill += amount
      outside++
    }
  }
  return (missed / inside + spill / outside) / 2
}

export function findTikTokSignatures(glyphs: Glyph[], stride: number) {
  const white = glyphs.filter(glyph => glyph.ink === 1).sort((a, b) => a.left - b.left)
  const signatures: Glyph[][] = []
  for (const note of white) {
    const height = heightOf(note)
    const width = widthOf(note)
    if (height < 12 || height > 108 || width < height * 0.66 || width > height * 1.05 ||
        note.pixels.length < width * height * 0.23 || note.pixels.length > width * height * 0.68 ||
        shapeError(note, stride, noteShape) > 0.24) continue

    let at: Glyph | undefined
    for (let i = firstAtOrAfter(white, note.right + 1); i < white.length; i++) {
      const glyph = white[i]
      if (glyph.left - note.right - 1 > height * 0.48) break
      if (
        heightOf(glyph) >= height * 0.64 && heightOf(glyph) <= height * 1.16 &&
        widthOf(glyph) >= height * 0.62 && widthOf(glyph) <= height * 1.25 &&
        glyph.top >= note.top - height * 0.18 &&
        Math.abs(glyph.bottom - note.bottom) <= height * 0.32 &&
        (shapeError(glyph, stride, atShape) <= 0.35 || shapeError(glyph, stride, openAtShape) <= 0.32)
      ) {
        at = glyph
        break
      }
    }
    if (!at) continue

    const line = [note, at]
    let right = at.right
    let letters = 0
    const start = firstAtOrAfter(white, at.right - height * 0.12)
    for (let i = start; i < white.length; i++) {
      const glyph = white[i]
      if (glyph.left - right > height * 0.39 || glyph.right - at.right > height * 25) break
      if (glyph.top < note.top - height * 0.18 || glyph.bottom > note.bottom + height * 0.27 ||
          glyph.bottom < at.top + height * 0.34 || heightOf(glyph) > height * 1.13 ||
          widthOf(glyph) > height * 0.95) continue
      line.push(glyph)
      right = Math.max(right, glyph.right)
      if (heightOf(glyph) >= height * 0.32) letters++
    }
    if (letters < 3) continue
    const nameGlyphs = line.slice(2)
    for (let i = start; i < white.length && white[i].left <= right; i++) {
      const dot = white[i]
      if (heightOf(dot) > height * 0.24 || widthOf(dot) > height * 0.24 || nameGlyphs.includes(dot)) continue
      const stem = nameGlyphs.find(glyph => dot.left <= glyph.right && dot.right >= glyph.left &&
        dot.bottom < glyph.top && glyph.top - dot.bottom <= height * 0.28)
      if (stem) line.push(dot)
    }
    signatures.push(line)
    if (signatures.length > 8) break
  }
  return signatures
}
