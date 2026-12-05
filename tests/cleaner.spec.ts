import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import JSZip from 'jszip'
import { useCandidateDetector } from './detector-candidate'

const fixtures = ['text-2', 'transparent-14', 'diagonal-26', 'repeat-38', 'logo-50', 'multiple-62', 'clean-74']
const paths = (kind: string, version: string) => new URL(`./fixtures/${kind}-${version}.png`, import.meta.url)
const modelRequest = /\.onnx(?:\?|$)/

test('local detector, LaMa, full-size PNG, batch ZIP and persistent model cache', async ({ context, page, baseURL }, testInfo) => {
  test.setTimeout(1_200_000)
  const outbound: string[] = []
  const payloads = new Map<string, number>()
  const pending: Promise<void>[] = []
  const modelRequests: string[] = []
  context.on('request', request => {
    const url = new URL(request.url())
    if (url.protocol === 'blob:' || url.protocol === 'data:') return
    if (url.origin !== new URL(baseURL!).origin || request.method() !== 'GET' || request.postData()) {
      outbound.push(`${request.method()} ${request.url()}`)
    }
    if (modelRequest.test(url.href)) modelRequests.push(url.href)
  })
  context.on('response', response => {
    if (!response.ok() || !response.url().startsWith(baseURL!)) return
    pending.push(response.finished().then(() => response.request().sizes()).then(sizes => {
      payloads.set(response.url(), sizes.responseBodySize)
    }).catch(() => undefined))
  })
  page.on('console', message => { if (message.type() === 'error') console.warn(message.text()) })
  await useCandidateDetector(context)
  const cpu = testInfo.project.name !== 'desktop-chromium' || process.env.CHISTO_FORCE_WASM_BATCH === '1'
  await page.goto(cpu ? '/watermark/?wasm' : '/watermark/')
  await expect(page.getByRole('slider')).toHaveCount(0)

  const files = await Promise.all(fixtures.map(async kind => ({
    name: `${kind}.png`, mimeType: 'image/png', buffer: await readFile(paths(kind, 'marked')),
  })))
  const large = await page.evaluate(async data => {
    const image = new Image()
    image.src = data
    await image.decode()
    const canvas = document.createElement('canvas')
    canvas.width = 1920
    canvas.height = 1440
    canvas.getContext('2d')!.drawImage(image, 0, 0, 1920, 1440)
    return canvas.toDataURL()
  }, `data:image/png;base64,${files[4].buffer.toString('base64')}`)
  files.push({ name: 'large.png', mimeType: 'image/png', buffer: Buffer.from(large.split(',')[1], 'base64') })
  files.push({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('not an image') })
  for (let i = files.length; i < 25; i++) files.push({ ...files[4], name: `batch-${i}.png` })

  const picker = page.getByLabel('Изображения для обработки', { exact: true })
  await picker.setInputFiles(files)
  await page.getByRole('button', { name: 'Найти и удалить' }).click()
  await expect(page.getByText('Обработано 25 из 25', { exact: true }).first()).toBeVisible({ timeout: 1_000_000 })
  await expect(page.getByRole('button', { name: /^broken\.png.*Ошибка/s })).toBeVisible()
  const zipButton = page.getByRole('button', { name: /Скачать ZIP/ })
  await expect(zipButton).toBeEnabled()
  const download = page.waitForEvent('download')
  await zipButton.click()
  const zipFile = await download
  const zip = await JSZip.loadAsync(await readFile(await zipFile.path()))
  const largeOutput = await zip.file('large_cleaned.png')?.async('nodebuffer')
  expect(largeOutput?.readUInt32BE(16)).toBe(1920)
  expect(largeOutput?.readUInt32BE(20)).toBe(1440)
  expect(zip.file('broken_cleaned.png')).toBeNull()
  expect(zip.file('batch-24_cleaned.png')).not.toBeNull()
  expect(zip.file('clean-74_cleaned.png')).toBeNull()
  await page.getByRole('button', { name: /^clean-74\.png/ }).click()
  await expect(page.getByText('Уверенной маски нет. Доступен оригинал.')).toBeVisible()
  await expect(page.getByAltText('После обработки')).toHaveCount(0)
  await expect(page.getByRole('link', { name: 'Скачать PNG' })).toHaveCount(0)

  for (const kind of fixtures.slice(0, -1)) {
    await page.getByRole('button', { name: new RegExp(`^${kind}\\.png`) }).click()
    await expect(page.getByAltText('После обработки')).toBeVisible()
    const clean = await readFile(paths(kind, 'clean'))
    const mask = await readFile(paths(kind, 'mask'))
    const score = await page.evaluate(async ({ clean, mask }) => {
      const canvas = document.createElement('canvas')
      canvas.width = canvas.height = 160
      const ctx = canvas.getContext('2d')!
      async function fromUrl(src: string) {
        const image = new Image()
        image.src = src
        await image.decode()
        ctx.drawImage(image, 0, 0)
        return ctx.getImageData(0, 0, 160, 160).data
      }
      const target = await fromUrl(clean), truthMask = await fromUrl(mask)
      const before = await fromUrl(document.querySelector<HTMLImageElement>('img[alt="Оригинал"]')!.src)
      const after = await fromUrl(document.querySelector<HTMLImageElement>('img[alt="После обработки"]')!.src)
      let errorBefore = 0, errorAfter = 0, maskedBefore = 0, maskedAfter = 0, n = 0
      let tx = 0, ox = 0, tt = 0, oo = 0, to = 0
      for (let i = 0; i < target.length; i++) {
        if (i % 4 === 3) continue
        errorBefore += (before[i] - target[i]) ** 2
        errorAfter += (after[i] - target[i]) ** 2
        if (truthMask[i - i % 4] < 128) continue
        maskedBefore += (before[i] - target[i]) ** 2
        maskedAfter += (after[i] - target[i]) ** 2
        tx += target[i]; ox += after[i]; tt += target[i] ** 2; oo += after[i] ** 2; to += target[i] * after[i]
        n++
      }
      const a = tx / n, b = ox / n
      const ssim = ((2 * a * b + 6.5025) * (2 * (to / n - a * b) + 58.5225)) /
        ((a * a + b * b + 6.5025) * (tt / n - a * a + oo / n - b * b + 58.5225))
      const psnr = (error: number) => 10 * Math.log10(255 ** 2 * 160 * 160 * 3 / error)
      return { before: psnr(errorBefore), after: psnr(errorAfter), maskedRatio: maskedAfter / maskedBefore, ssim }
    }, { clean: `data:image/png;base64,${clean.toString('base64')}`, mask: `data:image/png;base64,${mask.toString('base64')}` })
    console.log(`${testInfo.project.name} ${kind}: PSNR ${score.before.toFixed(2)} → ${score.after.toFixed(2)} dB, masked SSIM ${score.ssim.toFixed(3)}, masked MSE ratio ${score.maskedRatio.toFixed(3)}`)
    expect(score.maskedRatio).toBeLessThan(1.05)
  }

  await Promise.all(pending)
  const coldPayload = [...payloads.values()].reduce((sum, size) => sum + size, 0)
  console.log(`Cold network response bodies: ${coldPayload} bytes`)
  expect(coldPayload).toBeGreaterThan(40_000_000)
  expect(coldPayload).toBeLessThan(500_000_000)
  expect(modelRequests).toHaveLength(2)
  expect(modelRequests.some(url => new URL(url).pathname.endsWith('/lama_512_int8.onnx'))).toBe(true)
  await page.reload()
  await picker.setInputFiles(files[4])
  await page.getByRole('button', { name: 'Найти и удалить' }).click()
  await expect(page.getByRole('link', { name: 'Скачать PNG' })).toBeVisible({ timeout: 90_000 })
  expect(modelRequests).toHaveLength(2)

  await page.evaluate(async url => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open('chisto-models-v5')
      request.onsuccess = () => resolve(request.result)
      request.onerror = () => reject(request.error)
    })
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction('weights', 'readwrite')
      tx.objectStore('weights').put(new Uint8Array([0]).buffer, url)
      tx.oncomplete = () => resolve()
      tx.onerror = () => reject(tx.error)
    })
    db.close()
  }, modelRequests[0])
  await page.reload()
  await picker.setInputFiles(files[4])
  await page.getByRole('button', { name: 'Найти и удалить' }).click()
  await expect(page.getByRole('link', { name: 'Скачать PNG' })).toBeVisible({ timeout: 90_000 })
  expect(modelRequests).toHaveLength(3)
  expect(outbound).toEqual([])
})

test('automatic provider on an available WebGPU adapter', async ({ page, browserName }) => {
  test.skip(browserName !== 'chromium', 'GPU verification runs on Chromium')
  await page.goto('/watermark/')
  const gpu = await page.evaluate(async () => {
    const hardware = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<object | null> } }).gpu
    return Boolean(await hardware?.requestAdapter().catch(() => null))
  })
  test.skip(!gpu, 'No WebGPU adapter in this browser session')
  await page.getByLabel('Изображения для обработки', { exact: true }).setInputFiles({
    name: 'logo.png', mimeType: 'image/png', buffer: await readFile(paths('logo-50', 'marked')),
  })
  await page.getByRole('button', { name: 'Найти и удалить' }).click()
  await expect(page.getByRole('link', { name: 'Скачать PNG' })).toBeVisible({ timeout: 60_000 })
  await expect(page.getByText(/Найдено областей: .+ WebGPU/)).toBeVisible()
})

test('recovers in WASM when WebGPU adapter initialization fails in the worker', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'desktop-chromium', 'Exercises WebGPU initialization on desktop Chromium')
  let patched = false
  let rejected = false
  page.on('console', message => {
    if (message.text() === 'test WebGPU initialization error') rejected = true
  })
  await page.route(/\/assets\/cleaner\.worker-[^/]+\.js$/, async route => {
    const response = await route.fetch()
    const original = await response.text()
    patched = true
    await route.fulfill({
      response,
      body: `
        let selected = false;
        Object.defineProperty(navigator, 'gpu', {
          value: { requestAdapter: async () => {
            if (!selected) {
              selected = true;
              return {};
            }
            console.info('test WebGPU initialization error');
            throw new Error('test WebGPU initialization error');
          } }
        });
        ${original}
      `,
    })
  })
  await page.goto('/watermark/')
  await page.getByLabel('Изображения для обработки', { exact: true }).setInputFiles({
    name: 'logo.png', mimeType: 'image/png', buffer: await readFile(paths('logo-50', 'marked')),
  })
  await page.getByRole('button', { name: 'Найти и удалить' }).click()
  await expect(page.getByRole('link', { name: 'Скачать PNG' })).toBeVisible({ timeout: 120_000 })
  await expect(page.getByText(/Найдено областей: .+ WASM/)).toBeVisible()
  expect(patched).toBe(true)
  expect(rejected).toBe(true)
})
