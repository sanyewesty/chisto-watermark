import { expect, test } from '@playwright/test'
import { manualRegions, maskPreview } from '../src/editor-mask'

test('preserves transparent mask areas and owns each edited pixel once across tiles', () => {
  const width = 670, height = 340
  const frame = { width, height, rgba: new Uint8ClampedArray(width * height * 4) }
  const alpha = new Uint8Array(width * height)
  alpha[0] = 192
  for (let y = 316; y < 325; y++) alpha.fill(192, y * width + 313, y * width + 328)
  alpha[320 * width + 320] = 0

  const regions = [...manualRegions(frame, { width, height, alpha })]
  expect(regions).toHaveLength(4)
  const combined = new Uint8Array(alpha.length)
  for (const region of regions) {
    for (let y = 0; y < region.height; y++) {
      for (let x = 0; x < region.width; x++) {
        const i = y * region.width + x
        if (!region.blend[i]) continue
        const pixel = (region.y + y) * width + region.x + x
        expect(combined[pixel]).toBe(0)
        expect(region.mask[i]).toBe(0)
        combined[pixel] = region.blend[i]
      }
    }
  }
  expect(combined).toEqual(alpha)
})

test('keeps small mask marks visible when creating a bounded edit preview', () => {
  const frame = { width: 2560, height: 1280, rgba: new Uint8ClampedArray(0) }
  const preview = maskPreview(frame, [{
    x: 1500, y: 244, width: 2, height: 2,
    mask: Uint8Array.of(255, 0, 255, 255),
    blend: Uint8Array.of(0, 241, 0, 0),
  }])
  expect([preview.width, preview.height]).toEqual([640, 320])
  expect(preview.alpha[61 * 640 + 375]).toBe(241)
})
