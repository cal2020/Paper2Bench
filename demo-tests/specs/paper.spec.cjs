const fs = require('node:fs');
const path = require('node:path');
const { test: base, expect } = require('@playwright/test');

const receiptPath = path.resolve(__dirname, '../../docs/results/adam-counterexample.json');
const receipt = fs.existsSync(receiptPath) ? JSON.parse(fs.readFileSync(receiptPath, 'utf8')) : null;

// A published paper result must work from the packaged static evidence alone.
// Treat model calls, compute calls, offsite scripts, and missing assets as errors.
const test = base.extend({
  staticEvidenceGuard: [async ({ context, page, baseURL }, use) => {
    const origin = new URL(baseURL).origin;
    const errors = [];
    const liveRequests = [];
    const outsideScripts = [];
    const missingAssets = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', response => {
      if (new URL(response.url()).origin === origin && response.status() >= 400 &&
          ['document', 'script', 'stylesheet'].includes(response.request().resourceType())) {
        missingAssets.push(`${response.status()} ${response.url()}`);
      }
    });
    await context.route('**/*', async route => {
      const request = route.request();
      const url = new URL(request.url());
      if (['fetch', 'xhr', 'websocket'].includes(request.resourceType()) || !['GET', 'HEAD'].includes(request.method())) {
        liveRequests.push(`${request.method()} ${request.url()}`);
      }
      if (url.origin !== origin) {
        if (request.resourceType() === 'script') outsideScripts.push(request.url());
        await route.abort('blockedbyclient');
      } else {
        await route.continue();
      }
    });
    await context.routeWebSocket(/.*/, socket => {
      liveRequests.push(`WebSocket ${socket.url()}`);
      socket.close();
    });
    await use();
    expect(errors, 'No uncaught paper-study application errors').toEqual([]);
    expect(missingAssets, 'Every packaged paper-study asset resolves').toEqual([]);
    expect(outsideScripts, 'Paper-study JavaScript is self-contained').toEqual([]);
    expect(liveRequests, 'Inspecting recorded evidence never calls a model or compute API').toEqual([]);
  }, { auto: true }],
});

async function openPaper(page) {
  expect(receipt, 'A real, sanitized receipt is required before publishing this case study').not.toBeNull();
  expect(receipt.schema_version).toBe(1);
  await page.goto('/#real-paper');
  const section = page.locator('#real-paper');
  await expect(section.getByRole('heading', { name: 'A real paper, through the pipeline.' })).toBeVisible();
  return section;
}

function displayNumber(value, precision = 6) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return value == null ? 'Not recorded' : String(value);
  return value.toLocaleString('en-US', { maximumFractionDigits: Number.isInteger(precision) ? Math.max(0, Math.min(12, precision)) : 6 });
}

test('real-paper case study exposes the exact source, question, and finite scope', async ({ page }) => {
  const section = await openPaper(page);
  await expect(section.getByRole('link', { name: receipt.paper.title + ' ↗', exact: true })).toHaveAttribute('href', receipt.paper.url);
  await expect(section.locator('.paper-question')).toHaveText(receipt.question);
  await expect(section.locator('.paper-scope-box')).toContainText(receipt.scope);
  await expect(section.getByText('Finite-horizon evidence, not a proof of asymptotic convergence or a full-paper reproduction.', { exact: true })).toBeVisible();
  const stages = section.getByRole('list', { name: 'Recorded paper pipeline' });
  await expect(stages.locator('> li')).toHaveCount(3);
  await expect(stages.getByRole('heading')).toHaveText(['Authoring', 'Correction', 'Isolated execution']);
  await expect(section.locator('.paper-assurance')).toContainText(receipt.authoring.review);
  for (const limit of receipt.limitations) await expect(section.locator('.paper-assurance')).toContainText(limit);
  await expect(page.getByRole('link', { name: 'Inspect the recorded real-paper run ↘', exact: true })).toHaveAttribute('href', '#real-paper');
  await expect(page.getByRole('status')).toHaveCount(1);
});

test('published metric cards display the recorded trusted values', async ({ page }) => {
  const section = await openPaper(page);
  expect(receipt.metrics.length).toBeGreaterThan(0);
  for (let i = 0; i < receipt.metrics.length; i += 1) {
    const metric = receipt.metrics[i];
    const card = section.getByTestId('paper-metric-' + i);
    await expect(card).toContainText(metric.label);
    await expect(card.locator('strong')).toHaveText(displayNumber(metric.value, metric.precision));
    if (metric.unit) await expect(card).toContainText(metric.unit);
  }
  await expect(section.locator('.paper-chart-caption')).toContainText('the plot does not rerun the experiment');
});

test('recorded trajectory switches metrics and supports keyboard checkpoint inspection', async ({ page }) => {
  const section = await openPaper(page);
  const checkpoints = [...receipt.checkpoints].sort((a, b) => a.step - b.step);
  expect(checkpoints.length).toBeGreaterThan(1);
  const first = checkpoints[0];
  const last = checkpoints[checkpoints.length - 1];
  const position = section.getByRole('button', { name: 'Position', exact: true });
  const regret = section.getByRole('button', { name: 'Average regret', exact: true });
  const slider = section.getByRole('slider', { name: 'Recorded checkpoint' });
  await expect(position).toHaveAttribute('aria-pressed', 'true');
  await expect(section.getByRole('img', { name: /^Recorded Adam and AMSGrad positions/ })).toBeVisible();
  await expect(section.locator('.paper-trace')).toHaveCount(2);
  await expect(slider).toHaveAttribute('aria-valuetext', 'Iteration ' + last.step);
  await slider.focus();
  await slider.press('Home');
  await expect(slider).toHaveValue('0');
  await expect(slider).toHaveAttribute('aria-valuetext', 'Iteration ' + first.step);
  await expect(section.locator('.paper-checkpoint-values')).toContainText(displayNumber(first.adam_position));
  await regret.click();
  await expect(regret).toHaveAttribute('aria-pressed', 'true');
  await expect(position).toHaveAttribute('aria-pressed', 'false');
  await expect(section.getByRole('img', { name: /^Recorded Adam and AMSGrad average regret/ })).toBeVisible();
  await expect(section.locator('.paper-checkpoint-values')).toContainText(displayNumber(first.adam_average_regret));
  checkpoints.slice(1).forEach((point, i) => expect(point.amsgrad_average_regret).toBeLessThan(checkpoints[i].amsgrad_average_regret));
  await expect(section.locator('.paper-chart-text')).toContainText(`Adam levels off near ${displayNumber(last.adam_average_regret, 3)}. AMSGrad is lower at every checkpoint than at the one before, and ends at ${displayNumber(last.amsgrad_average_regret, 3)}.`);
  await slider.focus();
  await slider.press('End');
  await expect(slider).toHaveAttribute('aria-valuetext', 'Iteration ' + last.step);
  await expect(section.locator('.paper-checkpoint-values')).toContainText(displayNumber(last.amsgrad_average_regret));
});

test('downloaded receipt matches the published case study and exposes the reproduction command', async ({ page }) => {
  const section = await openPaper(page);
  const downloadLink = section.getByRole('link', { name: 'Download recorded run JSON ↓', exact: true });
  await expect(downloadLink).toHaveAttribute('href', 'results/adam-counterexample.json');
  await expect(downloadLink).toHaveAttribute('download', '');
  const [download] = await Promise.all([page.waitForEvent('download'), downloadLink.click()]);
  expect(download.suggestedFilename()).toBe('adam-counterexample.json');
  const downloadedReceipt = JSON.parse(fs.readFileSync(await download.path(), 'utf8'));
  expect(downloadedReceipt).toEqual(receipt);
  await section.locator('.paper-run-details > summary').click();
  await expect(section.locator('.paper-run-details')).toContainText(receipt.paper.pdf_sha256);
  await expect(section.locator('.paper-run-details')).toContainText(receipt.execution.submission_sha256);
  expect(joined(await section.locator('.paper-run-details pre').last().textContent())).toBe(receipt.reproduction.command);
});

// ---- What the case study must say, and what it must not suggest ----

const revision = '6e832942c4113953c355356372c66e9d65895a9f';
const repository = 'https://github.com/cal2020/Paper2Bench';
const folder = 'examples/papers/adam-counterexample';

// The page puts each option on its own line. A shell reads the joined line.
function joined(command) {
  return command.replace(/ \\\n +/g, ' ');
}

async function openReplay(page) {
  const section = await openPaper(page);
  await section.locator('.paper-replay > summary').click();
  return section.locator('.paper-replay');
}

test('the section opens with the finding, and the record supports it', async ({ page }) => {
  const section = await openPaper(page);
  const last = [...receipt.checkpoints].sort((a, b) => a.step - b.step).pop();
  const [best, worst] = receipt.execution.parameters.domain;
  for (const { metric } of receipt.execution.children) {
    expect(metric.adam_position_after_T, 'Adam is at the worst answer').toBe(worst);
    expect(Math.abs(metric.amsgrad_position_after_T - best), 'AMSGrad is almost at the best answer').toBeLessThan(0.001);
  }
  const finding = section.locator('.paper-finding');
  await expect(finding).toHaveText(`After ${displayNumber(last.step)} steps on one small test problem, Adam was still at the worst answer and AMSGrad was almost at the best: ${displayNumber(last.adam_average_regret, 3)} average extra loss per step against ${displayNumber(last.amsgrad_average_regret, 3)}.`);
  // The first paragraph of the section, on the first screen after the link in the page header, with its limits beside it.
  expect(await section.locator('p').first().getAttribute('class')).toBe('paper-finding');
  await page.getByRole('link', { name: 'Inspect the recorded real-paper run ↘', exact: true }).click();
  await expect(finding).toBeInViewport({ ratio: 1 });
  await expect(section.locator('.paper-intro > .paper-scope-box')).toContainText('It does not show which optimizer is better for training real models.');
});

test('what was run and what was not stand together, each with its evidence label', async ({ page, baseURL }) => {
  const section = await openPaper(page);
  await expect(section.getByRole('heading', { name: 'What was run here, and what was not.' })).toBeVisible();
  const upstream = section.getByTestId('paper-scope-upstream');
  const own = section.getByTestId('paper-scope-case-study');
  await expect(upstream.locator('.paper-evidence-label')).toHaveText('Not run');
  await expect(upstream).toContainText('The benchmark suite of the original project');
  await expect(upstream).toContainText('That suite was not run here');
  await expect(own.locator('.paper-evidence-label')).toHaveText('Recorded evidence');
  expect(receipt.authoring.model_calls).toBe(4);
  expect(receipt.execution.children).toHaveLength(3);
  await expect(own).toContainText('4 local model calls wrote the draft. After an automated review, a run of 30,000 steps was repeated 3 times, each in a fresh container.');
  for (const label of [upstream, own]) {
    await expect(label.locator('.paper-evidence-label')).toBeVisible();
    expect(await label.evaluate(element => Boolean(element.closest('details')))).toBe(false);
  }
  const [a, b] = [await upstream.boundingBox(), await own.boundingBox()];
  if (page.viewportSize().width > 620) expect(Math.abs(a.y - b.y)).toBeLessThan(1);
  else expect(b.y - (a.y + a.height)).toBeLessThan(24);
  const open = own.getByRole('link', { name: 'Open the receipt ↗' });
  const response = await page.request.get(new URL(await open.getAttribute('href'), baseURL).href);
  expect(await response.json()).toEqual(receipt);
});

test('authoring, correction and execution are told apart and none is overstated', async ({ page }) => {
  const section = await openPaper(page);
  const [authoring, correction, execution] = await section.getByRole('list', { name: 'Recorded paper pipeline' }).locator('> li').all();
  await expect(authoring).toContainText(receipt.authoring.model);
  await expect(authoring).toContainText(receipt.authoring.status);
  expect(receipt.authoring.stages.map(stage => stage.status)).toEqual(Array(5).fill('succeeded'));
  await expect(authoring).toContainText('parse, classify, extract, render, plan');
  expect(receipt.authoring.curation.executed_model_draft).toBe(false);
  await expect(correction).toContainText('The model did not write it.');
  await expect(correction.getByRole('list', { name: 'Recorded corrections' }).locator('li')).toHaveText(receipt.authoring.curation.corrections);
  await expect(execution).toContainText(receipt.execution.status);
  expect(new Set(receipt.execution.children.map(child => child.predictions_sha256)).size).toBe(1);
  await expect(execution).toContainText('30,000 steps in each of 3 fresh containers without network access. All of them recorded the same positions.');
  await expect(execution.getByRole('link', { name: 'See each run in the receipt ↗' })).toHaveAttribute('href', 'results/adam-counterexample.json');
});

test('links to the task are pinned to the reviewed revision', async ({ page }) => {
  const section = await openPaper(page);
  await expect(section.getByRole('link', { name: 'Inspect the executable task ↗', exact: true })).toHaveAttribute('href', `${repository}/tree/${revision}/${receipt.reproduction.source_path}`);
  await expect(section.getByRole('link', { name: 'Read the source review ↗' })).toHaveAttribute('href', `${repository}/blob/${revision}/${folder}/SOURCE_REVIEW.md`);
  const links = await section.getByRole('link').evaluateAll(all => all.map(link => link.href));
  expect(links.filter(href => /\/(tree|blob)\//.test(href) && !href.includes(revision))).toEqual([]);
});

test('the replay gives setup, image comparison and both checks before the run', async ({ page }) => {
  const replay = await openReplay(page);
  await expect(replay.locator('ol h4')).toHaveText(['Install the reviewed revision', 'Stage an image and compare its ID', 'Check the task and the protocol', 'Choose the image and run', 'Keep the identity of your run']);
  const image = receipt.execution.image_id;
  const commands = [
    `git clone ${repository}.git\ncd Paper2Bench\ngit checkout ${revision}\npython3 -m venv .venv\n. .venv/bin/activate\npython -m pip install -e .`,
    "docker pull python:3.11-slim\ndocker image inspect --format '{{.Id}}' python:3.11-slim",
    `paper2bench validate --task ${folder}/task_manifest.json --executable`,
    `paper2bench validate-protocol --task ${folder}/task_manifest.json --protocol ${folder}/protocol.json`,
    receipt.reproduction.command + ' --execution-image python:3.11-slim',
    'paper2bench status --run RUN_ID --runs-dir runs/adam-reproduction',
  ];
  const blocks = await replay.locator('.paper-command').all();
  expect(blocks).toHaveLength(commands.length);
  for (const [i, block] of blocks.entries()) {
    const shown = await block.locator('code').textContent();
    expect(joined(shown)).toBe(commands[i]);
    const copy = block.getByRole('button');
    await copy.click();
    await expect(copy).toHaveText('✓ copied');
    await expect(block.locator('[aria-live="polite"]')).toHaveText('Copied to the clipboard.');
    expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(shown);
  }
  // The recorded image and protocol are on the page to compare with, and a different image is a new run.
  const recorded = replay.getByTestId('paper-recorded-image');
  await expect(recorded.locator('code')).toHaveText(image);
  await recorded.getByRole('button').click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(image);
  await expect(replay).toContainText(receipt.execution.protocol_sha256);
  await expect(replay).toContainText('Different ID: your run is a new finite replay with its own image ID. Report it as that, even if every number agrees.');
  await expect(replay).toContainText('If the recorded image is not available to you, use another staged image and call the run a new finite replay.');
  await expect(replay).toContainText('This is a local image ID, not a registry digest');
});

test('the execution image is an explicit choice that changes the command', async ({ page }) => {
  const replay = await openReplay(page);
  const choice = replay.getByRole('group', { name: 'Which image will this run use?' });
  const run = replay.locator('.paper-command').nth(4).locator('code');
  await expect(choice.getByRole('radio', { name: /^The image I staged/ })).toBeChecked();
  await choice.getByRole('radio', { name: /^The recorded image, by its ID/ }).check();
  expect(joined(await run.textContent())).toBe(`${receipt.reproduction.command} --execution-image ${receipt.execution.image_id}`);
  await choice.getByRole('radio', { name: /^The image I staged/ }).check();
  expect(joined(await run.textContent())).toBe(`${receipt.reproduction.command} --execution-image python:3.11-slim`);
});

// ---- The chart, the keyboard and the reading conditions ----

test('the chart stays readable on a 320 px screen', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  const section = await openPaper(page);
  const svg = section.locator('.paper-trace-chart');
  for (const tab of ['Position', 'Average regret']) {
    await section.getByRole('button', { name: tab, exact: true }).click();
    const chart = await svg.evaluate(element => {
      const box = element.getBoundingClientRect(), scale = box.width / element.viewBox.baseVal.width;
      return { left: box.left, right: box.right, screen: document.documentElement.clientWidth, overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        texts: [...element.querySelectorAll('text')].map(text => { const at = text.getBoundingClientRect(); return { text: text.textContent, size: parseFloat(getComputedStyle(text).fontSize) * scale, left: at.left, right: at.right, top: at.top, bottom: at.bottom }; }) };
    });
    expect(chart.overflow).toBeLessThanOrEqual(0);
    expect(chart.texts.length).toBeGreaterThan(12);
    for (const text of chart.texts) {
      expect(text.size, `${text.text} on screen`).toBeGreaterThanOrEqual(11);
      expect(text.left, `${text.text} is cut off`).toBeGreaterThanOrEqual(0);
      expect(text.right, `${text.text} is cut off`).toBeLessThanOrEqual(chart.screen);
    }
    for (const [i, a] of chart.texts.entries()) for (const b of chart.texts.slice(i + 1)) {
      const apart = a.right <= b.left || b.right <= a.left || a.bottom - 3 <= b.top || b.bottom - 3 <= a.top;
      expect(apart, `"${a.text}" and "${b.text}" overlap`).toBe(true);
    }
  }
});

test('the two lines differ by name, dash and mark, not only by colour', async ({ page }) => {
  const section = await openPaper(page);
  await expect(section.locator('.paper-trace-chart .paper-line-name')).toHaveText(['Adam', 'AMSGrad']);
  const dash = name => section.locator('.paper-trace.' + name).evaluate(line => getComputedStyle(line).strokeDasharray);
  expect(await dash('adam')).toBe('none');
  expect(await dash('amsgrad')).not.toBe('none');
  const count = receipt.checkpoints.length;
  await expect(section.locator('.paper-trace-chart circle.paper-point.adam')).toHaveCount(count);
  await expect(section.locator('.paper-trace-chart rect.paper-point.amsgrad')).toHaveCount(count);
  // The key beside each value repeats the same dash and mark.
  await expect(section.locator('.paper-key circle.adam, .paper-key rect.amsgrad')).toHaveCount(2);
});

test('the slider lies under its marks and values keep their place', async ({ page }) => {
  const section = await openPaper(page);
  const slider = section.getByRole('slider', { name: 'Recorded checkpoint' });
  const stops = await section.locator('.paper-stop').evaluateAll(all => all.map(stop => { const box = stop.getBoundingClientRect(); return box.left + box.width / 2; }));
  const track = await slider.boundingBox();
  expect(track.height, 'touch height').toBeGreaterThanOrEqual(44);
  stops.forEach((stop, i) => expect(Math.abs(track.x + 14 + (track.width - 28) * i / (stops.length - 1) - stop), `stop ${i}`).toBeLessThan(2));
  const places = [];
  await slider.focus();
  await slider.press('Home');
  for (let i = 0; i < stops.length; i += 1) {
    await expect(slider).toHaveValue(String(i));
    places.push(await section.locator('.paper-checkpoint-values .paper-key').evaluateAll(keys => keys.map(key => Math.round(key.getBoundingClientRect().left))));
    await slider.press('ArrowRight');
  }
  expect(new Set(places.map(String)).size, 'names and values do not move').toBe(1);
  // A tap on the chart picks the nearest recorded checkpoint.
  await section.locator('.paper-hit').click({ position: { x: 14, y: 90 } });
  await expect(slider).toHaveValue('0');
  // The recorded position is the one before the update of that step.
  expect(receipt.execution.parameters.recording).toBe('pre_update');
  await expect(section.locator('.paper-readout-step')).toHaveText('At step 3');
});

test('the whole case study works from the keyboard with visible focus', async ({ page }) => {
  const section = await openPaper(page);
  const regret = section.getByRole('button', { name: 'Average regret', exact: true });
  await section.getByRole('button', { name: 'Position', exact: true }).focus();
  await page.keyboard.press('Tab');
  await expect(regret).toBeFocused();
  await page.keyboard.press('Space');
  await expect(regret).toHaveAttribute('aria-pressed', 'true');
  await page.keyboard.press('Tab');
  const slider = section.getByRole('slider', { name: 'Recorded checkpoint' });
  await expect(slider).toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await expect(section.locator('.paper-readout-step')).toHaveText('Average over steps 1 to 3,000');
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  const table = section.getByRole('table', { name: 'Average regret at each recorded checkpoint' });
  await expect(table.getByRole('row')).toHaveCount(receipt.checkpoints.length + 1);
  await expect(table.getByRole('row').last()).toContainText('0.667180');
  await section.locator('.paper-replay > summary').focus();
  await page.keyboard.press('Enter');
  for (let i = 0; i < 12; i += 1) {
    await page.keyboard.press('Tab');
    const focus = await page.evaluate(() => { const at = document.activeElement, style = getComputedStyle(at); return { tag: at.tagName, outline: style.outlineStyle, width: parseFloat(style.outlineWidth), type: at.type }; });
    expect(focus.outline, `${focus.tag} shows its focus`).not.toBe('none');
    expect(focus.width).toBeGreaterThanOrEqual(2);
    if (focus.type === 'radio') break;
  }
  await page.keyboard.press('ArrowDown');
  await expect(section.getByRole('radio', { name: /^The recorded image, by its ID/ })).toBeChecked();
});

for (const mode of ['light', 'dark']) {
  test(`text in the case study is large enough and has contrast in the ${mode} theme`, async ({ page }) => {
    await page.addInitScript(value => localStorage.setItem('p2b-mode', value), mode);
    const section = await openPaper(page);
    await expect(page.locator('html')).toHaveAttribute('data-mode', mode);
    const report = await section.evaluate(root => {
      root.querySelectorAll('details').forEach(panel => { panel.open = true; });
      const context = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
      const paint = (color, over) => { context.fillStyle = `rgb(${over.join(',')})`; context.fillRect(0, 0, 1, 1); context.fillStyle = color; context.fillRect(0, 0, 1, 1); return [...context.getImageData(0, 0, 1, 1).data].slice(0, 3); };
      const behind = element => { const chain = []; for (let at = element; at; at = at.parentElement) chain.unshift(getComputedStyle(at).backgroundColor); return chain.reduce((base, color) => paint(color, base), [255, 255, 255]); };
      const light = rgb => rgb.map(v => v / 255).map(v => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
      const ratio = (color, back) => { const [a, b] = [light(paint(color, back)), light(back)].sort((x, y) => y - x); return (a + 0.05) / (b + 0.05); };
      const found = { texts: 0, faint: [], small: [], marks: [] };
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) {
        const element = walker.currentNode.parentElement, text = walker.currentNode.textContent.trim(), box = element.getBoundingClientRect();
        if (!text || !box.width || element.closest('title, desc')) continue;
        const style = getComputedStyle(element), size = parseFloat(style.fontSize), inChart = Boolean(element.closest('svg'));
        const need = size >= 24 || (size >= 18.66 && Number(style.fontWeight) >= 700) ? 3 : 4.5;
        const value = ratio(inChart ? style.fill : style.color, behind(element));
        found.texts += 1;
        if (value < need) found.faint.push(`${text.slice(0, 40)}: ${value.toFixed(2)}`);
        if (size < 12) found.small.push(`${text.slice(0, 40)}: ${size}px`);
      }
      for (const mark of root.querySelectorAll('.paper-trace')) found.marks.push(ratio(getComputedStyle(mark).stroke, behind(mark)));
      return found;
    });
    expect(report.texts).toBeGreaterThan(120);
    expect(report.faint, 'text below 4.5:1, or 3:1 when large').toEqual([]);
    expect(report.small, 'text below 12 px').toEqual([]);
    for (const value of report.marks) expect(value, 'chart lines need 3:1').toBeGreaterThanOrEqual(3);
  });
}
