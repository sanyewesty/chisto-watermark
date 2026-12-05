import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'

test('edits a mask independently during a running batch and preserves unmarked pixels', async ({ page }, testInfo) => {
  test.setTimeout(300_000)
  const maskEditor = page.getByRole('region', { name: 'Редактор маски' })
  const maskCanvas = page.getByLabel('Маска водяного знака')
  const apply = page.getByRole('button', { name: 'Применить маску' })
  const firstFile = page.getByRole('button', { name: /^auto\.png/ })
  const manualFile = page.getByRole('button', { name: /^manual\.png/ })
  const fixture = await readFile(new URL('./fixtures/logo-50-marked.png', import.meta.url))
  const openEditor = () => page.getByRole('button', { name: 'Исправить маску' }).click()
  const closeEditor = () => page.getByRole('button', { name: 'К предпросмотру' }).click()

  let releaseModel!: () => void
  const waitForEditing = new Promise<void>(resolve => { releaseModel = resolve })
  await page.route(/watermark-mnv3-v1\.onnx/, async route => {
    await waitForEditing
    await route.continue()
  })

  await page.goto('/watermark/?wasm')
  await page.getByLabel('Изображения для обработки', { exact: true }).setInputFiles(['auto.png', 'manual.png'].map(name => ({
    name, mimeType: 'image/png', buffer: fixture,
  })))
  try {
    const request = page.waitForRequest(/watermark-mnv3-v1\.onnx/)
    await page.getByRole('button', { name: 'Найти и удалить' }).click()
    await request
    await manualFile.click()
    await openEditor()
    await expect(maskEditor).toBeVisible()
    await expect(maskCanvas).toBeVisible()
    await expect(apply).toBeDisabled()
    if (!testInfo.project.use.hasTouch) {
      await maskCanvas.press('ArrowRight')
      await maskCanvas.press('Space')
      await expect(apply).toBeEnabled()
      await page.getByRole('button', { name: 'Очистить маску' }).click()
      await expect(apply).toBeDisabled()
    }

    const tapCanvas = async () => {
      await maskCanvas.scrollIntoViewIfNeeded()
      const box = (await maskCanvas.boundingBox())!
      const x = box.x + box.width / 2, y = box.y + box.height / 2
      if (testInfo.project.use.hasTouch) await page.touchscreen.tap(x, y)
      else await page.mouse.click(x, y)
    }
    await tapCanvas()
    await expect(apply).toBeEnabled()
    await page.getByRole('button', { name: 'Ластик' }).click()
    await page.getByRole('slider', { name: 'Размер кисти' }).press('End')
    await tapCanvas()
    await expect(apply).toBeDisabled()
    await page.getByRole('button', { name: 'Кисть' }).click()
    await tapCanvas()
    await closeEditor()
    await firstFile.click()
    await manualFile.click()
    await openEditor()
    await expect(apply).toBeEnabled()
    await apply.click()
    await expect(manualFile).toContainText('Маска в очереди')
  } finally {
    releaseModel()
  }

  await expect(page.getByText('Обработано 2 из 2', { exact: true }).first()).toBeVisible({ timeout: 180_000 })
  await manualFile.click()
  await expect(page.getByText('Восстановлено по исправленной маске.')).toBeVisible()
  await expect(page.getByRole('link', { name: 'Скачать PNG' })).toBeVisible()

  const differences = await page.evaluate(async () => {
    const before = document.querySelector<HTMLImageElement>('img[alt="Оригинал"]')!
    const after = document.querySelector<HTMLImageElement>('img[alt="После обработки"]')!
    await Promise.all([before.decode(), after.decode()])
    const canvas = document.createElement('canvas')
    const width = canvas.width = before.naturalWidth
    const height = canvas.height = before.naturalHeight
    const context = canvas.getContext('2d')!
    context.drawImage(before, 0, 0)
    const original = context.getImageData(0, 0, width, height).data
    context.clearRect(0, 0, width, height)
    context.drawImage(after, 0, 0)
    const result = context.getImageData(0, 0, width, height).data
    let changed = 0, outside = 0
    for (let i = 0; i < original.length; i++) {
      if (original[i] === result[i]) continue
      changed++
      const x = Math.floor(i / 4) % width, y = Math.floor(i / 4 / width)
      if (Math.abs(x - width / 2) > width / 4 || Math.abs(y - height / 2) > height / 4) outside++
    }
    return { changed, outside, dimensionsMatch: width === after.naturalWidth && height === after.naturalHeight }
  })
  expect(differences.changed).toBeGreaterThan(0)
  expect(differences.outside).toBe(0)
  expect(differences.dimensionsMatch).toBe(true)

  await firstFile.click()
  await openEditor()
  await expect(apply).toBeEnabled()
})
