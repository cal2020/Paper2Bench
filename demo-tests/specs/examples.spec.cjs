const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test: base, expect } = require('@playwright/test');

// The five illustrative drafts: the walkthrough, the comparison, the page of
// each paper and the older static pages.
const docs = path.resolve(__dirname, '../../docs');
const read = (...parts) => fs.readFileSync(path.join(docs, ...parts), 'utf8');
const sandbox = { window: {}, TextEncoder };
vm.runInNewContext(read('data.js'), sandbox);
const papers = sandbox.window.P2B_DATA.papers;
const recorded = id => ({
  brief: read('examples', id, 'instruction.txt'),
  reference: read('examples', id, 'instruction_gt.txt'),
  config: read('examples', id, 'task_config.yaml'),
  tree: JSON.parse(read('examples', id, 'tree.json')),
});
const lines = text => text.replace(/\n$/, '').split('\n');

const test = base.extend({
  guard: [async ({ context, page, baseURL }, use) => {
    const origin = new URL(baseURL).origin;
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', response => {
      if (new URL(response.url()).origin === origin && response.status() >= 400) errors.push(`${response.status()} ${response.url()}`);
    });
    await context.route('**/*', route => new URL(route.request().url()).origin === origin ? route.continue() : route.abort('blockedbyclient'));
    await use();
    expect(errors, 'No page errors and no missing files').toEqual([]);
  }, { auto: true }],
});

const open = async (page, id) => {
  await page.goto('/example.html' + (id === undefined ? '' : '?paper=' + encodeURIComponent(id)));
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible();
};
const heading = page => page.getByRole('heading', { level: 1 });
const sideways = page => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
const switchTo = (page, name) => page.getByRole('group', { name: 'Choose which text to read' }).getByRole('button', { name });

// Every visible piece of text with its real size on screen, also inside a scaled drawing.
const smallText = (page, roots) => page.evaluate(selector => {
  const found = [];
  for (const root of document.querySelectorAll(selector)) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const text = walker.currentNode.textContent.trim();
      const el = walker.currentNode.parentElement;
      if (!text || !el.getClientRects().length || getComputedStyle(el).visibility === 'hidden') continue;
      const svg = el.closest('svg');
      const size = parseFloat(getComputedStyle(el).fontSize) * (svg ? svg.getScreenCTM().a : 1);
      if (size < 12) found.push(`${size.toFixed(1)}px ${text.slice(0, 40)}`);
    }
  }
  return found;
}, roots);

// Contrast of each visible text against what is painted behind it.
const weakText = (page, roots) => page.evaluate(selector => {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 1;
  const pen = canvas.getContext('2d', { willReadFrequently: true });
  const paint = colours => {
    pen.clearRect(0, 0, 1, 1);
    for (const colour of colours) { pen.fillStyle = colour; pen.fillRect(0, 0, 1, 1); }
    return [...pen.getImageData(0, 0, 1, 1).data].slice(0, 3);
  };
  const light = rgb => rgb.map(v => v / 255).map(v => v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
    .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
  const found = new Set();
  for (const root of document.querySelectorAll(selector)) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const text = walker.currentNode.textContent.trim();
      const el = walker.currentNode.parentElement;
      if (!text || !el.getClientRects().length || getComputedStyle(el).visibility === 'hidden' || el.closest('[aria-hidden="true"]')) continue;
      const behind = [];
      for (let up = el; up; up = up.parentElement) behind.unshift(getComputedStyle(up).backgroundColor);
      const [a, b] = [light(paint(behind)), light(paint([...behind, getComputedStyle(el).color]))].sort((x, y) => y - x);
      const large = parseFloat(getComputedStyle(el).fontSize) >= 24;
      const ratio = (a + 0.05) / (b + 0.05);
      if (ratio < (large ? 3 : 4.5)) found.add(`${ratio.toFixed(2)} ${el.className || el.tagName}: ${text.slice(0, 30)}`);
    }
  }
  return [...found];
}, roots);

for (const paper of papers) {
  test(`${paper.id}: the page names its paper, warns and shows the recorded files`, async ({ page, baseURL }) => {
    const files = recorded(paper.id);
    await open(page, paper.id);
    await expect(heading(page)).toHaveText(paper.title);
    await expect(page).toHaveTitle(`${paper.title}, illustrative draft · Paper2Bench`);
    const top = page.locator('.example-header');
    await expect(top).toContainText(paper.longTitle);
    expect(paper.longTitle.toLowerCase()).toBe(files.tree.paper.title.toLowerCase());
    expect(String(paper.year)).toBe(files.tree.paper.year);
    expect(files.config).toContain(`research_question: ${paper.rq}\n`);
    await expect(top).toContainText(paper.rq);
    await expect(page.getByText('It comes from the original project and has not been validated as a reproduction of the published paper.', { exact: false })).toBeVisible();

    // The comparison is the recorded text, line for line.
    const brief = page.locator('.diff-col.brief .diff-line .text');
    expect((await brief.allTextContents()).map(line => line === ' ' ? '' : line)).toEqual(lines(files.brief));
    const reference = page.getByRole('group', { name: 'Lines of instruction_gt.txt' });
    await reference.getByRole('button', { name: /are the same as instruction\.txt/ }).click();
    expect((await reference.locator('.text').allTextContents()).map(line => line === ' ' ? '' : line)).toEqual(lines(files.reference));
    const kb = text => (Buffer.byteLength(text) / 1024).toFixed(1) + ' KB';
    await expect(page.locator('.diff-col.gt .diff-col-head')).toContainText(`${kb(files.reference)} · ${lines(files.reference).length} lines`);
    await expect(page.locator('.diff-col.brief .diff-col-head')).toContainText(`${kb(files.brief)} · ${lines(files.brief).length} lines`);

    // The problem tree is the recorded one.
    const plain = text => text.replace(/^(Root|RQ\d+): /, '').replace(/\s+/g, ' ').trim();
    const root = files.tree.problem_tree;
    expect(paper.tree.question).toBe(plain(root.node));
    expect(paper.tree.rqs.map(rq => rq.question)).toEqual(root.children.map(rq => plain(rq.node)));
    expect(paper.tree.rqs.map(rq => rq.leaves.map(leaf => [leaf.task, leaf.dataset, leaf.method, leaf.measure])))
      .toEqual(root.children.map(rq => rq.children.map(leaf => [leaf.task, leaf.dataset.join(', '), leaf.model_or_method.join(', '), leaf.metrics.join(', ')])));
    expect(paper.counts).toEqual({ rqs: root.children.length, leaves: root.children.flatMap(rq => rq.children).length, datasets: files.config.match(/^ {2}- name:/gm).length });

    // Links to the files themselves work.
    for (const name of ['instruction.txt', 'instruction_gt.txt', 'task_config.yaml', 'tree.json', 'bundle.zip']) {
      const href = `examples/${paper.id}/${name}`;
      await expect(page.locator(`.example-files a[href="${href}"]`)).toBeVisible();
      expect((await page.request.get(new URL(href, baseURL).href)).ok(), href).toBeTruthy();
    }
    expect(await sideways(page)).toBeLessThanOrEqual(1);
  });
}

test('an unknown paper is not replaced by another one', async ({ page }) => {
  await open(page, 'no-such-paper');
  await expect(heading(page)).toHaveText('No such draft.');
  await expect(page).toHaveTitle('No such draft · Paper2Bench');
  await expect(page.locator('.example-subtitle')).toContainText('no-such-paper');
  await expect(page.getByText('None of them has been validated', { exact: false })).toBeVisible();
  await expect(page.locator('.example-other-link')).toHaveCount(papers.length);
  await expect(page.locator('.walk')).toHaveCount(0);
  await page.getByRole('link', { name: /^MACE/ }).click();
  await expect(heading(page)).toHaveText('MACE');
});

test('a missing paper value lists the five drafts, and capitals still find a paper', async ({ page }) => {
  await open(page);
  await expect(heading(page)).toHaveText('Five paper drafts.');
  await expect(page).toHaveTitle('Paper drafts · Paper2Bench');
  await expect(page.locator('.example-other-link')).toHaveCount(papers.length);
  await open(page, 'CGCNN');
  await expect(heading(page)).toHaveText('CGCNN');
  await open(page, '<b>x</b>');
  await expect(page.locator('.example-subtitle code')).toHaveText('<b>x</b>');
});

test('links between papers and the back and forward buttons keep page and title together', async ({ page }) => {
  await open(page, 'cgcnn');
  await expect(page.locator('.example-other-link')).toHaveCount(papers.length - 1);
  await page.getByRole('link', { name: /^DNABERT-2/ }).click();
  await expect(heading(page)).toHaveText('DNABERT-2');
  await page.goBack();
  await expect(heading(page)).toHaveText('CGCNN');
  await expect(page).toHaveTitle(/^CGCNN/);
  await page.goForward();
  await expect(heading(page)).toHaveText('DNABERT-2');
  await expect(page).toHaveTitle(/^DNABERT-2/);
  for (const back of await page.getByRole('link', { name: '← Back to the five drafts' }).all()) {
    await expect(back).toHaveAttribute('href', 'index.html#examples');
  }
  await page.goto('/example.html?paper=mace_potential#diff');
  await expect(page.locator('#diff .section-title')).toBeInViewport();
});

test('stacked stages show every stage in full and work with a keyboard', async ({ page }) => {
  await open(page, 'cgcnn');
  const parts = page.locator('.walk-stack > li');
  await expect(parts).toHaveCount(3);
  await expect(page.locator('.walk-canvas')).toBeHidden();
  const tree = recorded('cgcnn').tree.problem_tree;
  for (const rq of tree.children) {
    await expect(parts.nth(1).getByText(rq.node.replace(/^RQ\d+: /, ''), { exact: true })).toBeVisible();
    for (const leaf of rq.children) await expect(parts.nth(1).getByText(leaf.task, { exact: true })).toBeVisible();
  }
  await expect(parts.nth(2)).toContainText('A good score for a conclusion does not show that the method was right.');
  const stages = page.getByRole('group', { name: 'Go to a stage' });
  const last = stages.getByRole('button', { name: '03 Render the briefs' });
  await stages.getByRole('button', { name: '01 Drop the paper' }).focus();
  await page.keyboard.press('Tab');
  await page.keyboard.press('Tab');
  await expect(last).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(last).toHaveAttribute('aria-current', 'step');
  await expect(parts.nth(2).getByRole('heading')).toBeFocused();
  await expect(parts.nth(2).getByRole('heading')).toBeInViewport();
});

test('on a wide screen the drawing follows the scroll, the keys and the stage buttons', async ({ page, isMobile }) => {
  test.skip(isMobile, 'The drawing that stays in place is for wide screens');
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.setViewportSize({ width: 1280, height: 800 });
  await open(page, 'lost_in_the_middle');
  const walk = page.locator('.walk');
  const current = page.locator('.walk-stage-dot[aria-current="step"]');
  await expect(page.locator('.walk-stack')).toBeHidden();
  const scrollTo = part => walk.evaluate((el, share) => {
    const box = el.getBoundingClientRect();
    window.scrollTo({ top: window.scrollY + box.top - 70 + share * (box.height - el.firstElementChild.offsetHeight), behavior: 'instant' });
  }, part);
  for (const [part, name] of [[0.1, '01'], [0.5, '02'], [0.9, '03'], [0.5, '02'], [0.1, '01']]) {
    await scrollTo(part);
    await expect(current).toContainText(name);
  }
  await expect(page.locator('.walk-node.leaf').first()).toBeHidden();
  await page.getByRole('button', { name: '03 Render the briefs' }).focus();
  await page.keyboard.press('Space');
  await expect(current).toContainText('03');
  await expect(page.locator('.walk-canvas .walk-file.gt')).toBeVisible();
  await expect(page.locator('.walk-node.leaf')).toHaveCount(4);
  // Everything stays inside the frame, and the explanation is on screen with it.
  const outside = await page.locator('.walk-canvas').evaluate(frame => {
    const box = frame.getBoundingClientRect();
    return [...frame.querySelectorAll('.walk-node, .walk-note, .walk-file, .walk-paper')].filter(el => {
      const own = el.getBoundingClientRect();
      return own.left < box.left || own.right > box.right || own.top < box.top || own.bottom > box.bottom;
    }).map(el => el.textContent);
  });
  expect(outside).toEqual([]);
  await expect(page.locator('.walk-stage-card')).toBeInViewport({ ratio: 1 });
  expect(await smallText(page, '#walkthrough')).toEqual([]);
  // The page keeps its own keys: Page Down leaves the walkthrough in the end.
  for (let i = 0; i < 12; i += 1) await page.keyboard.press('PageDown');
  await expect(page.locator('#diff')).toBeInViewport();
});

test('a short window gets the stacked stages instead of a cut-off drawing', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.setViewportSize({ width: 1280, height: 620 });
  await open(page, 'cgcnn');
  await expect(page.locator('.walk-stack')).toBeVisible();
  await expect(page.locator('.walk-canvas')).toBeHidden();
});

test('printing keeps all three stages and both texts', async ({ page }) => {
  await open(page, 'mace_potential');
  await page.emulateMedia({ media: 'print', reducedMotion: 'no-preference' });
  await expect(page.locator('.walk-stack > li')).toHaveCount(3);
  for (const part of await page.locator('.walk-stack > li').all()) await expect(part).toBeVisible();
  for (const column of ['.brief', '.gt']) {
    const body = page.locator(`.diff-col${column} .diff-body`);
    await expect(body).toBeVisible();
    expect(await body.evaluate(el => el.scrollHeight - el.clientHeight), column + ' is not cut off').toBeLessThanOrEqual(1);
  }
  const hidden = await page.locator('.example-page .reveal').evaluateAll(els => els.filter(el => getComputedStyle(el).opacity !== '1').length);
  expect(hidden).toBe(0);
});

test('at 320 px the comparison starts with what the plan adds and switches to the brief', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  await open(page, 'cot_prompting');
  const files = recorded('cot_prompting');
  const added = lines(files.reference).length - lines(files.brief).length;
  const compare = page.locator('.compare');
  const brief = page.getByRole('region', { name: /^instruction\.txt/ });
  const reference = page.getByRole('region', { name: /^instruction_gt\.txt/ });
  await expect(compare.locator('.diff-summary')).toContainText(`adds ${added} lines that only the evaluator sees`);
  await expect(reference).toBeVisible();
  await expect(brief).toBeHidden();
  // Added lines carry a sign as well as a colour.
  const marks = await reference.locator('.diff-line.added .gutter').allTextContents();
  expect(marks).toEqual(Array(added).fill('+'));
  const line = reference.locator('.diff-line.added .text').filter({ hasText: 'Solve rate (%)' });
  await expect(line).toHaveCount(1);
  // The list starts short; a section button opens it and goes there.
  const more = reference.getByRole('button', { name: `Show all ${added} added lines` });
  const short = (await reference.boundingBox()).height;
  expect(short).toBeLessThan(900);
  await more.click();
  expect((await reference.boundingBox()).height).toBeGreaterThan(short);
  await reference.getByRole('button', { name: 'Show less' }).click();
  await compare.getByRole('button', { name: 'Implementation Notes' }).click();
  await expect(reference.locator('[data-section="Implementation Notes"]')).toBeInViewport();
  await switchTo(page, /brief/).click();
  await expect(brief).toBeVisible();
  await expect(reference).toBeHidden();
  await expect(switchTo(page, /brief/)).toHaveAttribute('aria-pressed', 'true');
  expect(await sideways(page)).toBeLessThanOrEqual(1);
});

test('on a wide screen both texts are side by side and the section buttons move the right one', async ({ page, isMobile }) => {
  test.skip(isMobile, 'Side by side is for wide screens');
  await open(page, 'cgcnn');
  const brief = page.getByRole('region', { name: /^instruction\.txt/ });
  const reference = page.getByRole('region', { name: /^instruction_gt\.txt/ });
  await expect(brief).toBeVisible();
  await expect(reference).toBeVisible();
  await expect(page.getByRole('group', { name: 'Choose which text to read' })).toBeHidden();
  await page.getByRole('button', { name: 'Evaluation Details' }).focus();
  const before = await page.evaluate(() => window.scrollY);
  await page.keyboard.press('Enter');
  await expect(reference.locator('[data-section="Evaluation Details"]')).toBeInViewport();
  expect(await reference.locator('.diff-body').evaluate(el => el.scrollTop)).toBeGreaterThan(200);
  expect(await page.evaluate(() => window.scrollY)).toBe(before);
});

// Lines whose box is much taller than their own words need, for example because
// a rule meant for page sections squeezed the text into a sliver.
const oversized = page => page.evaluate(() => {
  const pen = document.createElement('canvas').getContext('2d');
  return [...document.querySelectorAll('.diff-line')].filter(row => row.getClientRects().length).flatMap(row => {
    const text = row.querySelector('.text');
    const style = getComputedStyle(text);
    pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const room = row.clientWidth - 44 - 20 - 16 - parseFloat(style.paddingLeft);
    const rows = 1 + Math.ceil(pen.measureText(text.textContent).width / (room * 0.6));
    const height = row.getBoundingClientRect().height;
    return height > rows * parseFloat(style.lineHeight) + 4 ? [`${Math.round(height)}px for ${rows} rows: ${text.textContent.slice(0, 40)}`] : [];
  });
});

test('no line of the comparison is taller than its text needs', async ({ page, isMobile }) => {
  for (const width of isMobile ? [320, 390] : [1280]) {
    await page.setViewportSize({ width, height: 844 });
    for (const url of ['/example.html?paper=cgcnn', '/']) {
      await page.goto(url);
      const reference = page.getByRole('region', { name: /^instruction_gt\.txt/ });
      await reference.getByRole('button', { name: /are the same as instruction\.txt/ }).click();
      await expect(reference.locator('.diff-line')).toHaveCount(101);
      expect(await oversized(page), `${url}, reference file at ${width}px`).toEqual([]);
      if (!isMobile) continue;
      await switchTo(page, /brief/).click();
      await expect(page.getByRole('region', { name: /^instruction\.txt/ })).toBeVisible();
      expect(await oversized(page), `${url}, brief at ${width}px`).toEqual([]);
    }
  }
});

const PARTS = '.example-page, #walkthrough, #diff';

test('no sideways scrolling and no text under 12 px at phone, tablet and desktop widths', async ({ page, isMobile }) => {
  test.setTimeout(90_000);
  for (const width of isMobile ? [320, 390, 768] : [1280]) {
    await page.setViewportSize({ width, height: 844 });
    for (const url of ['/', ...papers.map(paper => '/example.html?paper=' + paper.id), '/example.html?paper=nope']) {
      await page.goto(url);
      await expect(heading(page)).toBeVisible();
      expect(await sideways(page), `${url} at ${width}px`).toBeLessThanOrEqual(1);
      expect(await smallText(page, PARTS), `${url} at ${width}px`).toEqual([]);
    }
  }
});

test('text stands out from its background in both themes', async ({ page }) => {
  test.setTimeout(60_000);
  for (const mode of ['light', 'dark']) {
    await page.goto('/example.html?paper=cgcnn');
    await page.evaluate(value => localStorage.setItem('p2b-mode', value), mode);
    for (const url of ['/example.html?paper=cgcnn', '/example.html', '/']) {
      await page.goto(url);
      await expect(heading(page)).toBeVisible();
      await expect(page.locator('html')).toHaveAttribute('data-mode', mode);
      // Colours settle over a few frames after the theme is set.
      await expect.poll(() => weakText(page, '.example-page, .walk, .compare'), `${url} in ${mode} mode`).toEqual([]);
    }
  }
});

test('the older static pages fit the screen, warn like the main site and lead back to it', async ({ page, isMobile }) => {
  test.setTimeout(90_000);
  for (const paper of papers) {
    for (const width of isMobile ? [320, 390] : [1280]) {
      await page.setViewportSize({ width, height: 844 });
      await page.goto(`/examples/${paper.id}/index.html`);
      expect(await sideways(page), `${paper.id} at ${width}px`).toBeLessThanOrEqual(1);
      expect(await smallText(page, 'body'), `${paper.id} at ${width}px`).toEqual([]);
    }
    await expect(page.getByText('has not been validated as a reproduction of the published paper', { exact: false })).toBeVisible();
    await page.getByRole('button', { name: 'instruction_gt.txt' }).click();
    await expect(page.locator('.tab-panel.active')).toContainText('Implementation Notes');
    for (const href of await page.locator('a[href]').evaluateAll(links => links.map(link => link.href).filter(url => url.startsWith(location.origin)))) {
      expect((await page.request.get(href.replace(/\/(#.*)?$/, '/index.html'))).ok(), href).toBeTruthy();
    }
    await page.getByRole('link', { name: 'See this draft on the current site' }).click();
    await expect(heading(page)).toHaveText(paper.title);
  }
});
