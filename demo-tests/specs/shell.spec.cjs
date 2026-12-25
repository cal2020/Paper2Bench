// What every part of the site shares: navigation, theme, text size, contrast,
// copy boxes and anchors. Sections with their own style sheet have more checks.
const { test: base, expect } = require('@playwright/test');

const WIDTHS = [320, 390, 768, 1280];
const PAGES = ['/', '/example.html?paper=cgcnn', '/example.html?paper=none'];
const LIGHT = 'rgb(246, 243, 236)';
const DARK = 'rgb(22, 19, 16)';

const test = base.extend({
  localOnly: [async ({ context, page, baseURL }, use) => {
    const origin = new URL(baseURL).origin;
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await context.route('**/*', route => (new URL(route.request().url()).origin === origin
      ? route.continue() : route.abort('blockedbyclient')));
    await use();
    expect(errors, 'No uncaught application errors').toEqual([]);
  }, { auto: true }],
});

async function openHome(page, hash = '') {
  await page.goto('/' + hash);
  await expect(page.locator('#install')).toBeAttached();
}

const atWidth = (page, width) => page.setViewportSize({ width, height: 800 });
const pause = (page, ms) => page.waitForTimeout(ms);
const background = page => page.evaluate(() => getComputedStyle(document.documentElement).backgroundColor);

async function openPage(page, url) {
  await page.goto(url);
  await expect(page.locator('.footer')).toBeAttached();
}

// Every visible run of text, with its size and its contrast against the
// colours actually painted behind it.
function readText() {
  const parse = value => {
    const numbers = value.match(/-?[\d.]+(?:e-?\d+)?/g).map(Number);
    const unit = value.startsWith('color(') ? 255 : 1;
    return [numbers[0] * unit, numbers[1] * unit, numbers[2] * unit, numbers[3] === undefined ? 1 : numbers[3]];
  };
  const over = (top, under) => [0, 1, 2].map(i => top[i] * top[3] + under[i] * (1 - top[3])).concat(1);
  const light = colour => {
    const part = colour.slice(0, 3).map(v => (v / 255 <= 0.03928 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
    return 0.2126 * part[0] + 0.7152 * part[1] + 0.0722 * part[2];
  };
  const behind = element => {
    const layers = [];
    for (let node = element; node; node = node.parentElement) {
      const colour = parse(getComputedStyle(node).backgroundColor);
      if (colour[3] > 0) layers.push(colour);
      if (colour[3] === 1) break;
    }
    return layers.reverse().reduce((under, top) => over(top, under), [255, 255, 255, 1]);
  };
  const found = [];
  const walker = document.createTreeWalker(document.getElementById('root'), NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const text = walker.currentNode.textContent.trim();
    const element = walker.currentNode.parentElement;
    if (!text || !element.getClientRects().length) continue;
    const style = getComputedStyle(element);
    if (style.visibility === 'hidden') continue;
    const ground = behind(element);
    const [a, b] = [light(over(parse(style.color), ground)), light(ground)].sort((x, y) => y - x);
    found.push({
      text: text.slice(0, 50), where: element.className || element.tagName, size: parseFloat(style.fontSize),
      bold: Number(style.fontWeight) >= 600, decoration: Boolean(element.closest('[aria-hidden]')),
      contrast: Math.round((a + 0.05) / (b + 0.05) * 100) / 100,
    });
  }
  return found;
}

const openDetails = page => page.evaluate(() => document.querySelectorAll('details').forEach(item => { item.open = true; }));

test('nothing a person reads is under 12 px, and running text is 16 px', async ({ page }) => {
  test.slow();
  for (const url of PAGES) {
    await openPage(page, url);
    await openDetails(page);
    for (const width of WIDTHS) {
      await atWidth(page, width);
      const small = (await page.evaluate(readText)).filter(item => item.size < 12);
      expect(small, `Text under 12 px on ${url} at ${width} px wide`).toEqual([]);
    }
  }
  await openHome(page);
  for (const width of WIDTHS) {
    await atWidth(page, width);
    const running = await page.locator('.hero .lede, .section-lede, .demo-description, .capability-row p, .repro-evidence-intro p, .repro-guide p, .demo-result p')
      .evaluateAll(nodes => nodes.map(node => parseFloat(getComputedStyle(node).fontSize)));
    expect(running.length).toBeGreaterThan(8);
    expect(Math.min(...running), `Running text at ${width} px wide`).toBeGreaterThanOrEqual(16);
  }
});

for (const mode of ['light', 'dark']) {
  test(`text keeps its contrast in the ${mode} theme`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: mode });
    for (const [url, least] of [['/', 400], ['/example.html?paper=cgcnn', 100], ['/example.html?paper=none', 20]]) {
      await openPage(page, url);
      await openDetails(page);
      if (url === '/') await page.getByRole('button', { name: 'Run browser check', exact: true }).click();
      const text = (await page.evaluate(readText)).filter(item => !item.decoration);
      expect(text.length, url).toBeGreaterThan(least);
      const faint = text.filter(item => item.contrast < (item.size >= 24 || (item.bold && item.size >= 18.66) ? 3 : 4.5));
      expect(faint, `Text without enough contrast on ${url}`).toEqual([]);
    }
  });
}

test('the page never scrolls sideways and keeps a margin beside its text', async ({ page }) => {
  test.slow();
  for (const url of ['/', '/example.html?paper=cgcnn']) {
    await page.goto(url);
    await expect(page.getByRole('link', { name: 'Paper2Bench home' })).toBeVisible();
    await openDetails(page);
    for (const width of WIDTHS) {
      await atWidth(page, width);
      const box = () => page.evaluate(() => ({
        extra: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        left: Math.min(...[...document.querySelectorAll('.brand, h1, .section-title, .footer span')].map(node => node.getBoundingClientRect().left)),
      }));
      await expect.poll(async () => (await box()).extra, { message: `${url} scrolls sideways at ${width} px` }).toBeLessThanOrEqual(1);
      expect((await box()).left, `Left margin of ${url} at ${width} px`).toBeGreaterThanOrEqual(16);
    }
  }
});

// A phone zooms out when a page is too wide, even for one moment, and then loses its place.
test('the page is never wider than the screen, from its first drawing on', async ({ page }) => {
  await page.addInitScript(() => {
    window.widest = 0;
    const look = () => { window.widest = Math.max(window.widest, document.documentElement.scrollWidth); };
    new MutationObserver(look).observe(document, { childList: true, subtree: true, attributes: true });
  });
  for (const motion of ['no-preference', 'reduce']) {
    await page.emulateMedia({ reducedMotion: motion });
    for (const width of [320, 390, 620]) {
      await atWidth(page, width);
      await openHome(page);
      await expect(page.locator('.paper-trace-chart')).toBeAttached();
      expect(await page.evaluate(() => window.widest), `Widest moment at ${width} px`).toBeLessThanOrEqual(width);
    }
  }
});

test('a page whose program never arrives says so, and only then', async ({ page }) => {
  const message = page.getByText('This page has not loaded completely.', { exact: false });
  await openHome(page);
  await expect(message).toHaveCount(0);
  await page.route('**/assets/*.js', route => route.abort());
  for (const url of PAGES) {
    await page.goto(url);
    await expect(message).toBeHidden();
    await expect(message).toBeVisible();
    await expect(page.getByRole('link', { name: /on GitHub$/ })).toBeVisible();
  }
});

test('the small-screen menu reaches every section from the keyboard', async ({ page }) => {
  await atWidth(page, 390);
  await openHome(page);
  const nav = page.getByRole('navigation', { name: 'Main' });
  const menu = nav.getByRole('button', { name: 'Menu', exact: true });
  await expect(menu).toHaveAttribute('aria-expanded', 'false');
  await expect(nav.getByRole('link', { name: 'Install', exact: true })).toBeHidden();
  await menu.focus();
  await page.keyboard.press('Enter');
  await expect(menu).toHaveAttribute('aria-expanded', 'true');
  const panel = page.locator('#' + await menu.getAttribute('aria-controls'));
  await expect(panel).toBeVisible();
  const sections = await page.locator('main section[id]').evaluateAll(nodes => nodes.map(node => '#' + node.id));
  expect(sections.length).toBeGreaterThan(6);
  const targets = await panel.getByRole('link').evaluateAll(links => links.map(link => link.getAttribute('href')));
  expect(targets).toEqual(expect.arrayContaining(sections));
  const sizes = await panel.getByRole('link').evaluateAll(links => links.map(link => link.getBoundingClientRect().height));
  expect(Math.min(...sizes), 'Links are large enough to press').toBeGreaterThanOrEqual(44);

  await page.keyboard.press('Tab');
  await expect(panel.getByRole('link').first()).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(panel).toBeHidden();
  await expect(menu).toBeFocused();
  await expect(menu).toHaveAttribute('aria-expanded', 'false');

  await page.keyboard.press('Space');
  const install = panel.getByRole('link', { name: 'Install', exact: true });
  await install.focus();
  await page.keyboard.press('Enter');
  await expect(panel).toBeHidden();
  await expect(page).toHaveURL(/#install$/);
  await expect(page.locator('#install h2')).toBeInViewport();
});

test('the menu closes when the visitor goes elsewhere', async ({ page }) => {
  await atWidth(page, 390);
  await openHome(page);
  const menu = page.getByRole('button', { name: 'Menu', exact: true });
  await menu.click();
  await expect(page.locator('#site-menu')).toBeVisible();
  await page.mouse.click(200, 780);
  await expect(page.locator('#site-menu')).toBeHidden();
  await menu.click();
  await page.locator('#site-menu').getByRole('link').last().focus();
  await page.keyboard.press('Tab');
  await expect(page.locator('#site-menu')).toBeHidden();
  await expect(menu).toHaveAttribute('aria-expanded', 'false');
});

test('wide screens show the links and the detail page leads back to the sections', async ({ page }) => {
  await atWidth(page, 1280);
  await openHome(page);
  const nav = page.getByRole('navigation', { name: 'Main' });
  await expect(nav.getByRole('button', { name: 'Menu', exact: true })).toBeHidden();
  await expect(nav.getByRole('link', { name: 'Install', exact: true })).toHaveAttribute('href', '#install');
  await expect(nav.getByRole('link', { name: 'Draft check', exact: true })).toHaveAttribute('href', '#draft-check');
  // The narrowest bar that has room for every link, and one pixel less.
  await atWidth(page, 1080);
  const edge = () => nav.evaluate(bar => Math.max(...[...bar.querySelectorAll('a, button')].filter(node => node.offsetWidth).map(node => node.getBoundingClientRect().right)));
  await expect.poll(edge).toBeLessThanOrEqual(1080 - 40);
  await atWidth(page, 1079);
  await expect(nav.getByRole('button', { name: 'Menu', exact: true })).toBeVisible();
  await atWidth(page, 1280);
  await page.goto('/example.html?paper=cgcnn');
  await expect(nav.getByRole('link', { name: 'Install', exact: true })).toHaveAttribute('href', 'index.html#install');
  await atWidth(page, 390);
  await nav.getByRole('button', { name: 'Menu', exact: true }).click();
  await page.locator('#site-menu').getByRole('link', { name: 'Install', exact: true }).click();
  await expect(page).toHaveURL(/index\.html#install$/);
  await expect(page.locator('#install h2')).toBeInViewport();
});

test('the skip link is the first stop and passes the navigation', async ({ page }) => {
  await openHome(page);
  await page.keyboard.press('Tab');
  const skip = page.getByRole('link', { name: 'Skip to the content' });
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  await page.keyboard.press('Enter');
  await page.keyboard.press('Tab');
  expect(await page.evaluate(() => Boolean(document.activeElement.closest('.nav')))).toBe(false);
  expect(await page.evaluate(() => Boolean(document.activeElement.closest('.hero')))).toBe(true);
});

test('the first paint follows the system, before any script has run', async ({ page }) => {
  await page.route('**/assets/*.js', route => route.abort());
  for (const url of PAGES) {
    for (const [scheme, colour] of [['dark', DARK], ['light', LIGHT]]) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.goto(url);
      expect(await background(page), `${url}, ${scheme} system, no script`).toBe(colour);
      expect(await page.evaluate(() => getComputedStyle(document.documentElement).colorScheme)).toBe(scheme);
    }
  }
});

test('a saved theme is on the first paint, before the page program arrives', async ({ page }) => {
  await page.route('**/assets/*.js', route => route.abort());
  await page.emulateMedia({ colorScheme: 'light' });
  await page.addInitScript(() => localStorage.setItem('p2b-mode', 'dark'));
  for (const url of PAGES) {
    await page.goto(url);
    expect(await background(page), url).toBe(DARK);
  }
});

test('both ways into the dark theme use the same colours', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await openHome(page);
  const names = ['--bg', '--surface', '--surface-2', '--rule', '--rule-strong', '--fg', '--muted', '--faint', '--accent', '--accent-bg', '--accent-soft', '--on-accent'];
  const [chosen, system] = await page.evaluate(list => {
    const root = document.documentElement;
    const read = () => list.map(name => name + ' ' + getComputedStyle(root).getPropertyValue(name).trim());
    root.setAttribute('data-mode', 'dark');
    const first = read();
    root.removeAttribute('data-mode');
    return [first, read()];
  }, names);
  expect(system).toEqual(chosen);
});

test('the theme follows the system until the visitor chooses one', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await openHome(page);
  const root = page.locator('html');
  const bar = () => page.evaluate(() => [...document.querySelectorAll('meta[name="theme-color"]')]
    .filter(meta => !meta.media || matchMedia(meta.media).matches).map(meta => meta.content));
  await expect(root).toHaveAttribute('data-mode', 'dark');
  await page.emulateMedia({ colorScheme: 'light' });
  await expect(root).toHaveAttribute('data-mode', 'light');
  expect(await bar()).toEqual(['#f6f3ec']);
  expect(await page.evaluate(() => localStorage.getItem('p2b-mode'))).toBeNull();

  await page.getByRole('button', { name: 'Switch to dark mode' }).click();
  await expect(root).toHaveAttribute('data-mode', 'dark');
  expect(await background(page)).toBe(DARK);
  expect(await bar()).toEqual(['#161310']);
  expect(await page.evaluate(() => getComputedStyle(document.documentElement).colorScheme)).toBe('dark');
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.emulateMedia({ colorScheme: 'light' });
  await expect(root).toHaveAttribute('data-mode', 'dark');
});

test('a saved theme is in place before the page draws its content', async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem('p2b-mode', 'dark');
    new MutationObserver((records, observer) => {
      const root = document.getElementById('root');
      if (!root || !root.firstElementChild) return;
      window.modeAtFirstContent = document.documentElement.getAttribute('data-mode');
      observer.disconnect();
    }).observe(document, { childList: true, subtree: true });
  });
  for (const url of ['/', '/example.html?paper=cgcnn']) {
    await page.goto(url);
    await expect(page.getByRole('button', { name: 'Switch to light mode' })).toBeVisible();
    expect(await page.evaluate(() => window.modeAtFirstContent), url).toBe('dark');
  }
});

test('commands stay clear of the copy button at every width', async ({ page }) => {
  await openHome(page);
  await page.locator('.demo-reproduce > summary').click();
  for (const width of WIDTHS) {
    await atWidth(page, width);
    const problems = await page.locator('.code-block').evaluateAll(blocks => blocks
      .filter(block => block.getClientRects().length).flatMap(block => {
        const button = block.querySelector('button').getBoundingClientRect();
        const range = document.createRange();
        range.selectNodeContents(block.querySelector('.command'));
        const edge = block.getBoundingClientRect();
        const lines = [...range.getClientRects()];
        const bad = [];
        if (lines.some(line => line.right > button.left + 1 && line.left < button.right - 1 && line.bottom > button.top + 1 && line.top < button.bottom - 1)) bad.push('text under the button');
        if (lines.some(line => line.right > edge.right + 1)) bad.push('text cut at the edge');
        return bad.map(problem => problem + ': ' + block.textContent.slice(0, 50));
      }));
    expect(problems, `Copy boxes at ${width} px wide`).toEqual([]);
  }
});

test('a copied command is announced', async ({ page }) => {
  await openHome(page);
  const box = page.getByRole('banner').locator('.code-block').first();
  const live = box.locator('[aria-live="polite"]');
  await expect(live).toBeEmpty();
  await box.getByRole('button').click();
  await expect(box.getByRole('button')).toHaveText('✓ copied');
  await expect(live).toHaveText('Copied to the clipboard.');
});

test('a blocked clipboard selects the command and says what to do', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: () => Promise.reject(new Error('blocked')) } });
    document.execCommand = () => false;
  });
  await openHome(page);
  const box = page.getByRole('banner').locator('.code-block').first();
  await box.getByRole('button').click();
  await expect(box.locator('[aria-live="polite"]')).toContainText('could not copy');
  await expect(box.locator('[aria-live="polite"]')).toBeVisible();
  await expect(box.getByRole('button')).toHaveText('copy');
  expect(await page.evaluate(() => getSelection().toString())).toBe('pip install git+https://github.com/cal2020/Paper2Bench.git');
});

test('copying still works where only the clipboard API is missing', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
    document.execCommand = command => { window.copied = [command, getSelection().toString()]; return true; };
  });
  await openHome(page);
  const box = page.getByRole('banner').locator('.code-block').first();
  await box.getByRole('button').click();
  await expect(box.getByRole('button')).toHaveText('✓ copied');
  expect(await page.evaluate(() => window.copied)).toEqual(['copy', 'pip install git+https://github.com/cal2020/Paper2Bench.git']);
});

const unseen = (page, scope) => page.evaluate(where => [...document.querySelectorAll('.reveal, .reveal-fade')].filter(node => {
  const box = node.getBoundingClientRect();
  return Number(getComputedStyle(node).opacity) < 1 && (where === 'page' || box.top < innerHeight - 1);
}).map(node => (node.className + ' ' + node.textContent).slice(0, 70)), scope);

test('reduced motion and print show the whole page at once', async ({ page }) => {
  await openHome(page);
  await pause(page, 200);
  expect(await unseen(page, 'page'), 'Hidden with reduced motion').toEqual([]);
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.reload();
  await expect(page.locator('#install')).toBeAttached();
  // Something has to be held back on the screen, or the next check would prove nothing.
  await expect.poll(async () => (await unseen(page, 'page')).length, { message: 'Held back below the window' }).toBeGreaterThan(5);
  await page.emulateMedia({ media: 'print' });
  expect(await unseen(page, 'page'), 'Hidden in print').toEqual([]);
});

test('a jump or a fast scroll leaves nothing hidden on the way', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await openHome(page, '#install');
  await expect(page.locator('#install h2')).toBeInViewport();
  await expect.poll(() => unseen(page, 'above and in view'), { message: 'Hidden after opening #install' }).toEqual([]);
  await page.goto('/');
  await expect(page.locator('#install')).toBeAttached();
  await page.evaluate(() => scrollTo({ top: document.documentElement.scrollHeight, behavior: 'instant' }));
  await expect.poll(() => unseen(page, 'page'), { message: 'Hidden after a jump to the end' }).toEqual([]);
});

test('a link to any section opens there, just below the navigation', async ({ page }) => {
  test.slow();
  await openHome(page);
  const ids = await page.locator('section[id]').evaluateAll(nodes => nodes.map(node => node.id));
  expect(ids.length).toBeGreaterThan(6);
  for (const id of ids) {
    await page.goto('about:blank');
    await openHome(page, '#' + id);
    const place = () => page.evaluate(name => ({
      gap: Math.round(document.getElementById(name).getBoundingClientRect().top - document.querySelector('.nav').getBoundingClientRect().bottom),
      end: scrollY + innerHeight >= document.documentElement.scrollHeight - 2,
    }), id);
    await expect.poll(async () => (await place()).gap, { message: `#${id} starts below the navigation` }).toBeGreaterThanOrEqual(-1);
    // Only the end of the page may stop a section from reaching the top.
    await expect.poll(async () => { const now = await place(); return now.end || now.gap <= 40; }, { message: `#${id} is not far below it` }).toBe(true);
  }
});

test('the keyboard reaches everything from top to bottom, with a visible focus', async ({ page }) => {
  test.slow();
  await openHome(page);
  const stops = [];
  // One stop at a time: the page has drawn before it is measured, so none is skipped.
  while (stops.length < 300 && !stops.at(-1)?.last) {
    await page.keyboard.press('Tab');
    stops.push(await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => {
      const node = document.activeElement;
      // A choice hidden inside its label shows the focus on the label.
      const rings = [node, node.closest('label')].filter(Boolean).map(item => getComputedStyle(item));
      const box = node.getBoundingClientRect();
      const bar = document.querySelector('.nav').getBoundingClientRect();
      done({
        name: (node.tagName + ' ' + node.className + ' ' + node.textContent).slice(0, 60),
        place: node.closest('section[id], header, footer, nav')?.id || '',
        ring: rings.some(style => style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) >= 2),
        away: box.bottom <= 0 || box.top >= innerHeight,
        covered: !node.closest('.nav, .skip-link') && box.top < bar.bottom - 1 && box.bottom > 0 && box.height < innerHeight / 2,
        last: node === [...document.querySelectorAll('.footer a')].at(-1),
      });
    })))));
  }
  expect(stops.at(-1).last, 'Reached the last link of the page').toBe(true);
  const sections = await page.locator('section[id]').evaluateAll(nodes => nodes.map(node => node.id));
  const order = [...new Set(stops.map(stop => stop.place).filter(place => sections.includes(place)))];
  expect(order, 'Sections in the order of the page, except those without a control').toEqual(sections.filter(id => id !== 'capabilities'));
  expect(stops.filter(stop => !stop.ring), 'No visible focus').toEqual([]);
  expect(stops.filter(stop => stop.away), 'Focus outside the window').toEqual([]);
  expect(stops.filter(stop => stop.covered), 'Focus behind the navigation').toEqual([]);
});

test('links on the home page move within it instead of loading it again', async ({ page }) => {
  await atWidth(page, 1280);
  await openHome(page);
  await page.evaluate(() => { window.sameVisit = true; });
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Install', exact: true }).click();
  await expect(page.locator('#install h2')).toBeInViewport();
  expect(await page.evaluate(() => window.sameVisit)).toBe(true);
});

test('the page describes itself to other sites without promising an image', async ({ page }) => {
  await openHome(page);
  const meta = name => page.locator(`meta[property="${name}"], meta[name="${name}"]`).getAttribute('content');
  expect(await meta('og:title')).toContain('Paper2Bench');
  expect(await meta('og:description')).toBe(await meta('description'));
  expect(await meta('og:type')).toBe('website');
  await expect(page.locator('meta[property="og:image"], meta[name="twitter:image"]')).toHaveCount(0);
  const drawn = await page.evaluate(async () => {
    const icon = new Image();
    icon.src = document.querySelector('link[rel="icon"]').href;
    await icon.decode();
    return icon.src.startsWith('data:image/svg+xml') && icon.width > 0;
  });
  expect(drawn, 'The inline icon can be drawn').toBe(true);
});

test('example cards name their counts', async ({ page }) => {
  await openHome(page);
  await expect(page.locator('.example-card').first()).toContainText(/\d+ questions? · \d+ experiments? · \d+ datasets?/);
});
