const { createHash } = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test: base, expect } = require('@playwright/test');

const root = path.resolve(__dirname, '../..');
const sandbox = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(root, 'docs/checker-demo.js'), 'utf8'), sandbox);
const record = JSON.parse(JSON.stringify(sandbox.window.P2B_CHECKER_DEMO));
const planted = record.choices.filter(choice => choice.kind);
const missed = planted.filter(choice => choice.outcome === 'missed');
const words = { error: 'Error', warning: 'Warning', missed: 'Missed', clean: 'Nothing flagged' };
const artifacts = { plan: 'plan', instruction: 'task text', config: 'task settings' };
const plain = text => text.replace(/\s+/g, ' ').trim();

const test = base.extend({
  localOnly: [async ({ context, page, baseURL }, use) => {
    const origin = new URL(baseURL).origin;
    const problems = [];
    page.on('pageerror', error => problems.push(error.message));
    page.on('console', message => { if (message.type() === 'error' && !/ERR_|Failed to load resource/.test(message.text())) problems.push(message.text()); });
    await context.route('**/*', route => new URL(route.request().url()).origin === origin ? route.continue() : route.abort('blockedbyclient'));
    await use();
    expect(problems, 'No errors in the page').toEqual([]);
  }, { auto: true }],
});

async function open(page) {
  await page.goto('/#draft-check');
  const section = page.locator('#draft-check');
  await expect(section.getByRole('heading', { name: 'A draft, checked against its paper.' })).toBeVisible();
  return section;
}

const radio = (section, choice) => section.getByRole('radio', { name: `${choice.label} ${words[choice.outcome]}`, exact: true });

// The whole panel in one read, beside what the record says it must hold.
const shown = section => section.evaluate(element => {
  const text = selector => [...element.querySelectorAll(selector)].map(node => node.textContent.replace(/\s+/g, ' ').trim());
  return { picked: element.querySelector('input:checked').value, draft: text('.check-draft figcaption'), line: text('.check-line'), changed: text('.check-line mark'),
    correct: text('.check-correct'), paper: text('.check-paper figcaption'), quote: text('.check-paper blockquote'), compared: text('.check-paper mark'), source: text('.check-source'),
    severities: text('.check-findings .check-tag'), places: text('.check-findings .check-where'), messages: text('.check-findings p') };
});

function wanted({ id, kind, line, paper, findings }) {
  const quoted = findings.some(finding => finding.evidence.some(entry => entry.quote === paper.quote));
  return { picked: id, draft: [`The draft: ${artifacts[line.artifact]}, line ${line.number}`], line: [plain(line.text)], changed: line.marks.map(([start, end]) => line.text.slice(start, end)),
    correct: !kind ? [] : [line.correct ? 'In the correct plan' + plain(line.correct.text) : 'The correct plan has no such line.'],
    paper: [`The paper, invented for this test: page ${paper.page}`], quote: [plain(paper.quote)], compared: paper.marks.map(([start, end]) => plain(paper.quote.slice(start, end))),
    source: [!kind ? 'The check ties the line to this sentence.' : quoted ? 'The check quotes this sentence.' : 'Shown for comparison. The check quoted no sentence.'],
    severities: findings.map(finding => words[finding.severity]), places: findings.map(finding => `${artifacts[finding.artifact]}, ${finding.location}`), messages: findings.map(finding => plain(finding.message)) };
}

const expectChoice = (section, choice) => expect.poll(() => shown(section), choice.id).toEqual(wanted(choice));

test('the section says that it shows recorded output and that the paper is invented', async ({ page }) => {
  const section = await open(page);
  expect(record.synthetic).toBe(true);
  await expect(section.getByText('Recorded output, nothing runs here', { exact: true })).toBeVisible();
  await expect(section.getByRole('heading', { name: 'What the check said, as recorded' })).toBeVisible();
  await expect(section.locator('.check-paper figcaption')).toContainText('invented for this test');
});

test('every choice shows its line, its quote and the check’s own message from the record', async ({ page }) => {
  const section = await open(page);
  await expect(section.getByRole('radio')).toHaveCount(record.choices.length);
  expect(planted.length).toBeGreaterThanOrEqual(6);
  await expectChoice(section, planted[0]);
  for (const choice of record.choices) {
    await radio(section, choice).check();
    await expectChoice(section, choice);
  }
});

test('what an error and a warning mean follows the recorded severity', async ({ page }) => {
  const section = await open(page);
  const verdict = section.locator('.check-verdict');
  for (const choice of planted.filter(item => item.outcome !== 'missed')) {
    await radio(section, choice).check();
    const severities = choice.findings.map(finding => finding.severity);
    expect(choice.outcome).toBe(severities.includes('error') ? 'error' : 'warning');
    await expect(verdict.getByText('An error blocks the draft', { exact: false })).toHaveCount(choice.outcome === 'error' ? 1 : 0);
    await expect(verdict.getByText('Do not skip a warning', { exact: false })).toHaveCount(choice.outcome === 'warning' ? 1 : 0);
    const [named] = /REQ-\d+/.exec(choice.findings.map(finding => finding.message).join(' ')) || [];
    if (named) await expect(verdict).toContainText(`${named} is one of the ${record.requirements} requirements listed for this paper.`);
  }
});

test('the correct plan is shown with nothing flagged, and without a promise', async ({ page }) => {
  const section = await open(page);
  const correct = record.choices.find(choice => !choice.kind);
  await radio(section, correct).check();
  const verdict = section.locator('.check-verdict');
  await expect(verdict).toContainText('Nothing. No error and no warning.');
  await expect(verdict).toContainText(`tied ${correct.summary.statements_supported} numbers and names`);
  await expect(verdict).toContainText(`found ${correct.summary.critical_requirements_reflected} of the ${correct.summary.critical_requirements} critical requirements`);
  await expect(verdict).toContainText('That does not prove the wording right.');
  await expect(section.locator('.check-correct')).toHaveCount(0);
});

test('a missed mistake is labelled as missed and says why a person must read the draft', async ({ page }) => {
  const section = await open(page);
  expect(missed.length).toBeGreaterThan(0);
  for (const choice of missed) {
    await expect(section.locator('.check-choice.missed', { hasText: choice.label }).locator('small')).toHaveText('Missed');
    await radio(section, choice).check();
    const verdict = section.locator('.check-verdict');
    await expect(verdict.locator('.check-tag')).toHaveText(['Missed']);
    await expect(verdict).toContainText('The check missed this mistake.');
    await expect(verdict).toContainText('a person must still read the draft against the paper');
    await expect(verdict.locator('.check-findings')).toHaveCount(0);
    if (choice.covered_by) await expect(verdict).toContainText(`the draft also says “${choice.covered_by.text}”`);
  }
});

test('the arrow keys move through the drafts and the result is announced', async ({ page }) => {
  const section = await open(page);
  await expect(section.getByRole('group', { name: 'Pick a draft to see what the check said' })).toBeVisible();
  await radio(section, planted[0]).focus();
  for (const choice of record.choices.slice(2)) {
    await page.keyboard.press('ArrowDown');
    await expect(radio(section, choice)).toBeFocused();
    await expectChoice(section, choice);
  }
  await page.keyboard.press('ArrowDown');
  await expect(radio(section, record.choices[0])).toBeChecked();
  const row = section.locator('.check-choice').first();
  expect(await row.evaluate(element => getComputedStyle(element).outlineStyle)).toBe('solid');
  const verdict = section.locator('.check-verdict');
  await expect(verdict).toHaveAttribute('aria-live', 'polite');
  await expect(verdict).toHaveAttribute('aria-atomic', 'true');
  // One Tab leaves the list, because the drafts are one control.
  await page.keyboard.press('Tab');
  await expect(section.locator('.check-full summary')).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(section.locator('.check-full')).toHaveAttribute('open', '');
});

test('the whole paper and draft mark the same sentence and line', async ({ page }) => {
  const section = await open(page);
  await section.locator('.check-full summary').click();
  const paperText = plain(record.paper.pages.map(item => item.text).join(' '));
  for (const choice of record.choices) {
    await radio(section, choice).check();
    const shown = await section.locator('.check-page p:not(.check-folio), .check-page h5').allTextContents();
    expect(plain(shown.join(' '))).toBe(paperText);
    await expect(section.locator('.check-page mark')).toHaveText([plain(choice.paper.quote)]);
    const [first, second] = choice.line.artifact === 'plan' ? ['plan', 'instruction'] : ['instruction', 'plan'];
    const lines = text => text.replace(/\n+$/, '').split('\n');
    expect(await section.locator('.check-text').first().locator('li').allTextContents()).toEqual(lines(choice.draft[first]));
    expect(await section.locator('.check-text').last().locator('li').allTextContents()).toEqual(lines(choice.draft[second]));
    const marked = section.locator('.check-text li').filter({ has: page.locator('mark') });
    await expect(marked).toHaveCount(1);
    expect(await marked.evaluate(item => [...item.parentElement.children].indexOf(item) + 1)).toBe(choice.line.number);
  }
});

// Counted here from the round files alone, so that the page, the record and the evidence cannot drift apart.
const folder = path.join(root, 'docs/results/draft-checker');
const rounds = fs.readdirSync(folder).filter(name => /^round-.*\.json$/.test(name))
  .map(name => JSON.parse(fs.readFileSync(path.join(folder, name), 'utf8'))).sort((a, b) => a.round - b.round);

function counted(files) {
  const changed = new Set(['reversed_meaning', 'altered_method', 'altered_metric']);
  const mistakes = files.flatMap(file => file.planted), plans = files.flatMap(file => file.faithful);
  const kind = inWording => {
    const items = mistakes.filter(item => changed.has(item.type) === inWording);
    const count = outcome => items.filter(item => item.outcome === outcome).length;
    return { planted: items.length, error: count('error'), warning: count('warning'), missed: items.length - count('error') - count('warning') };
  };
  const group = chosen => ({ plans: chosen.length, blocked: chosen.filter(item => item.errors > 0).length, false_errors: chosen.reduce((total, item) => total + item.errors, 0), warned: chosen.filter(item => item.warnings > 0).length });
  return { rounds: files.map(file => file.round), papers: new Set(plans.map(item => item.case)).size, planted: mistakes.length, facts: kind(false), wording: kind(true),
    correct_plans: { plain: group(plans.filter(item => item.draft === 'faithful')), loose: group(plans.filter(item => item.draft !== 'faithful')) } };
}

function arranged(files) {
  const blind = files.filter(file => file.author === 'independent');
  const lead = blind.length ? blind.slice(-1) : files.slice(-3), others = files.filter(file => !lead.includes(file) && !blind.includes(file));
  const checker = createHash('sha256').update(Buffer.concat(['grounding.py', 'source_facts.py'].map(name => fs.readFileSync(path.join(root, 'paper2bench', name))))).digest('hex');
  return { independent: blind.length > 0, current: blind.length > 0 && lead[0].checker_sha256 === checker, lead: counted(lead),
    earlier: blind.slice(0, -1).reverse().map(file => counted([file])), others: others.length ? counted(others) : null };
}

async function expectMeasured(section, { independent, current, lead, earlier, others }) {
  const measured = section.locator('.check-measured'), note = measured.locator('.check-note');
  const intro = measured.locator('p').first();
  await expect(intro).toContainText(`${lead.papers} invented papers`);
  await expect(intro).toContainText(`with ${lead.planted} planted mistakes`);
  for (const round of lead.rounds) await expect(intro).toContainText(new RegExp(`rounds? .*\\b${round}\\b`));
  for (const kind of ['facts', 'wording']) {
    const row = measured.locator(`tr[data-kind="${kind}"]`), numbers = lead[kind];
    await expect(row.locator('th strong')).toHaveText(String(numbers.planted));
    await expect(row.locator('td')).toHaveText([numbers.error, numbers.warning, numbers.missed].map(String));
  }
  for (const wording of ['plain', 'loose']) {
    const row = measured.locator(`tr[data-kind="${wording}"]`), numbers = lead.correct_plans[wording];
    await expect(row.locator('th strong')).toHaveText(String(numbers.plans));
    await expect(row.locator('td')).toHaveText([`${numbers.blocked} of ${numbers.plans}`, String(numbers.false_errors)]);
  }
  await expect(measured.getByRole('columnheader')).toHaveText(['Planted mistakes', 'Error', 'Warning', 'Missed', 'Correct plans', 'Blocked', 'False errors']);
  const total = outcome => lead.facts[outcome] + lead.wording[outcome];
  if (independent) await expect(intro).toContainText(`written without access to the check. It flagged ${total('error') + total('warning')} of the ${lead.planted} mistakes and missed the other ${total('missed')}.`);
  else await expect(intro).toContainText('The papers were written together with the check');
  expect((await intro.textContent()).includes('That is the version you get.')).toBe(current);
  expect((await note.textContent()).includes('the present version has not been tried on new papers')).toBe(!current);
  for (const part of earlier) {
    const { plain, loose } = part.correct_plans;
    await expect(note).toContainText(`an earlier version missed ${part.facts.missed + part.wording.missed} of ${part.planted} mistakes and wrongly blocked ${plain.blocked + loose.blocked} of ${plain.plans + loose.plans} correct plans.`);
  }
  await expect(note).toContainText('Drafts from a real model have not been measured.');
  if (!others) return;
  await expect(note).toContainText(`the check missed ${others.facts.missed} of ${others.facts.planted} wrong or missing facts and ${others.wording.missed} of ${others.wording.planted} changes of words.`);
  await expect(note).toContainText(`In those rounds it wrongly blocked ${others.correct_plans.plain.blocked} of ${others.correct_plans.plain.plans} plainly worded plans and ${others.correct_plans.loose.blocked} of ${others.correct_plans.loose.plans} loosely worded ones.`);
  const share = (part, kind) => part[kind].missed / part[kind].planted;
  const better = ['facts', 'wording'].every(kind => share(others, kind) < share(lead, kind));
  expect((await note.textContent()).includes('looked better')).toBe(independent && better);
  if (independent) await expect(note).toContainText('Those papers were written together with the check');
}

test('the measured numbers on the page are those of the recorded rounds', async ({ page }) => {
  const section = await open(page), parts = arranged(rounds);
  await expectMeasured(section, parts);
  if (!parts.independent) return;
  const { facts, wording, correct_plans: { plain, loose } } = parts.lead;
  await expect(section.locator('.check-measured')).toContainText(`${plain.warned + loose.warned} of the ${plain.plans + loose.plans} correct plans drew warnings too.`);
  await expect(section.locator('.check-measured')).toContainText(`${facts.warning + wording.warning} drew only a warning and ${facts.error + wording.error} an error. So read every warning.`);
});

// Both ways of leading the section, whichever round files exist. The relabelled round is made up for this test.
for (const [name, files] of [
  ['without an independent round', rounds.map(file => ({ ...file, author: undefined }))],
  ['led by an independent round', rounds.map((file, index) => ({ ...file, author: index === rounds.length - 1 ? 'independent' : undefined }))],
  ['led by an independent round that was no harder', rounds.map((file, index) => ({ ...file, author: index === 2 ? 'independent' : undefined }))],
]) {
  test(`the measured numbers ${name}`, async ({ page }) => {
    const parts = arranged(files), { lead, others } = parts;
    const fewer = others && ['facts', 'wording'].every(kind => others[kind].missed / others[kind].planted < lead[kind].missed / lead[kind].planted);
    const changed = { ...record, measured: { independent: parts.independent, current: parts.current, ...lead, earlier: parts.earlier, others: others && { ...others, missed_fewer: fewer } } };
    await page.addInitScript(value => Object.defineProperty(window, 'P2B_CHECKER_DEMO', { get: () => value, set: () => {} }), changed);
    await expectMeasured(await open(page), parts);
  });
}

test('the commands can be copied', async ({ page }) => {
  const section = await open(page);
  const commands = ['paper2bench check-draft --task ./output/tasks/my_task --html check.html -o check.json', 'python scripts/build_checker_demo.py --check'];
  for (const [index, command] of commands.entries()) {
    const block = section.locator('.check-measured .code-block').nth(index);
    await expect(block).toContainText(command);
    await block.getByRole('button').click();
    await expect(block.getByRole('button')).toHaveText('✓ copied');
    expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(command);
  }
});

test('picking and reading drafts sends no request', async ({ page }) => {
  const section = await open(page);
  await page.waitForLoadState('load');
  const requests = [];
  page.on('request', request => requests.push(request.url()));
  page.on('websocket', socket => requests.push(socket.url()));
  await section.locator('.check-full summary').click();
  for (const choice of record.choices) await radio(section, choice).check();
  await page.waitForTimeout(250);
  expect(requests).toEqual([]);
});

test('nothing scrolls sideways and no text is too small, in either theme', async ({ page }) => {
  const section = await open(page);
  await section.locator('.check-full summary').click();
  for (const [index, width] of [320, 390, 640, 768, 1024, 1280].entries()) {
    await page.setViewportSize({ width, height: 900 });
    await page.evaluate(mode => document.documentElement.setAttribute('data-mode', mode), index % 2 ? 'dark' : 'light');
    const found = await section.evaluate(async element => {
      const small = [], wide = [], edge = document.documentElement.clientWidth;
      for (const input of element.querySelectorAll('input')) {
        input.click();
        await new Promise(resolve => requestAnimationFrame(resolve));
        for (const node of element.querySelectorAll('*')) {
          const text = [...node.childNodes].some(child => child.nodeType === 3 && child.textContent.trim());
          if (!text || !node.getClientRects().length || node.closest('.check-hidden')) continue;
          const size = parseFloat(getComputedStyle(node).fontSize), box = node.getBoundingClientRect();
          const body = node.matches('.section-lede, .check-verdict > p, .check-findings p, .check-choice > span, .check-measured p:not(.check-note)');
          if (size < (body ? 16 : 12)) small.push(`${input.value}: ${node.textContent.slice(0, 40)}`);
          if (box.right > edge + 1 || box.left < -1) wide.push(`${input.value}: ${node.textContent.slice(0, 40)}`);
        }
        if (document.documentElement.scrollWidth > edge) wide.push(`${input.value}: the page`);
      }
      return { picked: element.querySelector('input:checked').value, small, wide };
    });
    expect(found, `at ${width}px`).toEqual({ picked: missed[missed.length - 1].id, small: [], wide: [] });
  }
});
