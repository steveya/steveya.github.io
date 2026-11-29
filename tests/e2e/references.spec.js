const { test, expect } = require('@playwright/test');
const { execFileSync } = require('node:child_process');
const { existsSync, readdirSync } = require('node:fs');
const path = require('node:path');

test('render scope includes only public site sources', async () => {
    const project = JSON.parse(execFileSync('quarto', ['inspect'], { encoding: 'utf8' }));
    const inputs = project.files.input.map((file) => (
        path.relative(process.cwd(), file).split(path.sep).join('/')
    ));
    const expected = [
        'index.qmd',
        ...readdirSync('pages').filter((file) => file.endsWith('.qmd')).map((file) => `pages/${file}`),
        ...readdirSync('posts', { withFileTypes: true })
            .filter((entry) => entry.isDirectory())
            .flatMap((entry) => ['index.qmd', 'index.ipynb']
                .map((file) => `posts/${entry.name}/${file}`)
                .filter((file) => existsSync(file))),
    ];

    expect(inputs.sort()).toEqual(expected.sort());
});

test('Volatility Forecasts Part 1 renders references', async ({ page }) => {
    await page.goto('/posts/volatility-forecasts-1/index.html');

    const refs = page.locator('#refs');
    await expect(refs).toBeVisible();

    await expect(page.locator('#ref-engle1982')).toBeVisible();
    await expect(page.locator('#ref-bollerslev1986')).toBeVisible();
});

test('Series and Projects pages omit unpublished volatility-forecasts drafts', async ({ page }) => {
    for (const url of ['/pages/series.html', '/pages/projects.html']) {
        await page.goto(url);
        const hrefs = await page.$$eval('a[href]', (els) => els.map((el) => el.getAttribute('href') || ''));
        expect(hrefs.some((href) => /volatility-forecasts-(?:[2-9]|10)\b/.test(href))).toBe(false);
    }
});
