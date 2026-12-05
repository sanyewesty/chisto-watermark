import { expect, test } from '@playwright/test'
import { prepareRegions } from '../src/detector'

test('rejects a dense false-positive mask before restoration', () => {
  const width = 160, height = 160
  const rgba = new Uint8ClampedArray(width * height * 4)
  const scores = new Float32Array(width * height)
  // A single solid region covers six percent of the photograph.
  for (let y = 30; y < 70; y++) scores.fill(.91, y * width + 40, y * width + 79)

  expect(prepareRegions({ rgba, width, height }, scores, width, height, .55)).toEqual({
    regions: [], count: 0, uncertain: true, restricted: true,
  })
})

test('rejects a broad mask made of separate false positives', () => {
  const width = 160, height = 160
  const rgba = new Uint8ClampedArray(width * height * 4)
  const scores = new Float32Array(width * height)
  for (const [x, y] of [[15, 20], [95, 20], [15, 100], [95, 100]]) {
    for (let row = y; row < y + 32; row++) scores.fill(.91, row * width + x, row * width + x + 32)
  }

  expect(prepareRegions({ rgba, width, height }, scores, width, height, .55)).toEqual({
    regions: [], count: 0, uncertain: true, restricted: true,
  })
})

test('keeps low-confidence strokes near a strong seed and ignores isolated responses', () => {
  const width = 160, height = 160
  const rgba = new Uint8ClampedArray(width * height * 4)
  const scores = new Float32Array(width * height)
  for (let y = 30; y < 36; y++) {
    scores.fill(.94, y * width + 15, y * width + 19)
    scores.fill(.84, y * width + 21, y * width + 25)
    scores.fill(.88, y * width + 110, y * width + 118)
  }

  const { count, regions } = prepareRegions({ rgba, width, height }, scores, width, height, .65)
  expect(count).toBe(1)
  const [region] = regions
  expect(region.blend[(32 - region.y) * region.width + 23 - region.x]).toBe(255)
  expect(region.x + region.width).toBeLessThan(110)
})
