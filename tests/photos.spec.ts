import { expect, test } from '@playwright/test'
import { createHash } from 'node:crypto'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import JSZip from 'jszip'

const fixtures = process.env.CHISTO_PHOTO_FIXTURES

test('scores varied photographic backgrounds through the real batch and ZIP', async ({ context, page, baseURL }, testInfo) => {
  test.skip(!fixtures, 'Generate held-out photos with tools/export_photo_pairs.py')
  test.setTimeout(1_200_000)
  const root = fixtures!
  const names = (await readdir(root)).filter(name => name.endsWith('-marked.png'))
  expect(names).toHaveLength(24)
  const files = await Promise.all(names.map(async name => ({
    name: name.replace('-marked', ''),
    mimeType: 'image/png',
    buffer: await readFile(join(root, name)),
  })))
  files.splice(12, 0, { name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('not a PNG') })
  const uploads: string[] = []
  context.on('request', request => {
    const url = new URL(request.url())
    if (url.protocol === 'blob:' || url.protocol === 'data:') return
    if (url.origin !== new URL(baseURL!).origin || request.method() !== 'GET' || request.postData()) uploads.push(request.url())
  })

  const candidate = process.env.CHISTO_DETECTOR_ONNX
  let detectorSha: string | undefined
  if (candidate) {
    const weights = await readFile(candidate)
    detectorSha = createHash('sha256').update(weights).digest('hex')
    const detectorName = 'watermark-mnv3-v1.onnx'
    await context.route(/\/models\/watermark-mnv3-v1\.onnx\?v=/, route =>
      route.fulfill({ body: weights, contentType: 'application/octet-stream' }),
    )
    await context.route('**/models/manifest.json', async route => {
      const original = await route.fetch()
      const manifest = await original.json()
      manifest[detectorName] = { size: weights.length, sha256: detectorSha }
      await route.fulfill({ json: manifest })
    })
  }

  const cpu = testInfo.project.name !== 'desktop-chromium' || process.env.CHISTO_FORCE_WASM_BATCH === '1'
  await page.goto(cpu ? '/watermark/?wasm' : '/watermark/')
  await page.getByLabel('Изображения для обработки', { exact: true }).setInputFiles(files)
  const start = Date.now()
  await page.getByRole('button', { name: 'Найти и удалить' }).click()
  await expect(page.getByText('Обработано 25 из 25', { exact: true }).first()).toBeVisible({ timeout: 1_000_000 })
  const elapsed = Date.now() - start
  await expect(page.getByRole('button', { name: /^broken\.png.*Ошибка/s })).toBeVisible()

  const zipButton = page.getByRole('button', { name: /Скачать ZIP/ })
  let archive = new JSZip()
  if (await zipButton.isEnabled()) {
    const pending = page.waitForEvent('download')
    await zipButton.click()
    archive = await JSZip.loadAsync(await readFile(await (await pending).path()))
  }
  expect(archive.file('broken_cleaned.png')).toBeNull()
  const results = []
  for (const name of names) {
    const stem = name.slice(0, -'-marked.png'.length)
    const output = await archive.file(`${stem}_cleaned.png`)?.async('base64')
    if (!output) {
      results.push({ name: stem, exported: false })
      continue
    }

    const truth = await Promise.all(['marked', 'clean', 'mask'].map(async suffix =>
      (await readFile(join(root, `${stem}-${suffix}.png`))).toString('base64'),
    ))
    const scores = await page.evaluate(async buffers => {
      const canvas = document.createElement('canvas')
      canvas.width = canvas.height = 512
      const ctx = canvas.getContext('2d')!
      const [before, clean, mask, after] = await Promise.all(buffers.map(async buffer => {
        const image = new Image()
        image.src = `data:image/png;base64,${buffer}`
        await image.decode()
        if (image.naturalWidth !== 512 || image.naturalHeight !== 512) throw new Error('Unexpected image dimensions')
        ctx.drawImage(image, 0, 0)
        return ctx.getImageData(0, 0, 512, 512).data
      }))
      let totalBefore = 0, totalAfter = 0, markedBefore = 0, markedAfter = 0, changesOutside = 0
      for (let i = 0; i < clean.length; i += 4) {
        let changed = false
        for (let c = i; c < i + 3; c++) {
          const oldError = (before[c] - clean[c]) ** 2, newError = (after[c] - clean[c]) ** 2
          totalBefore += oldError
          totalAfter += newError
          if (mask[i] >= 128) {
            markedBefore += oldError
            markedAfter += newError
          }
          changed ||= before[c] !== after[c]
        }
        if (changed && mask[i] < 128) changesOutside++
      }
      return {
        psnrDelta: totalBefore && totalAfter ? 10 * Math.log10(totalBefore / totalAfter) : null,
        maskedMseRatio: markedBefore ? markedAfter / markedBefore : null,
        changedOutsideTruth: changesOutside,
      }
    }, [...truth, output])
    results.push({ name: stem, exported: true, ...scores })
  }
  const sources = await readFile(join(root, 'backgrounds.json'), 'utf8').then(JSON.parse, error => {
    if (error.code !== 'ENOENT') throw error
  })
  if (sources) expect(new Set(Object.values(sources)).size).toBe(24)
  const report = { elapsed, detectorSha, sources, results, unexpectedNetwork: uploads }
  await mkdir(testInfo.outputDir, { recursive: true })
  const reportPath = testInfo.outputPath('photographic-quality.json')
  await writeFile(reportPath, JSON.stringify(report, null, 2))
  await testInfo.attach('photographic-quality', { path: reportPath, contentType: 'application/json' })
  console.log(JSON.stringify(report))
  expect(uploads).toEqual([])
})
