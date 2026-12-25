// Comparison of the agent's brief and the evaluator's reference file.
// Both texts are the recorded files (see data.js). The reference file repeats
// the brief word for word and then adds a plan, so the repeated lines are
// folded and the reader starts at what was added.
//
// Wide screens show the two files side by side. Narrow screens show one at a
// time, with a switch, and only the beginning until the reader asks for more.

const isDiffSection = (line) => /^##\s/.test(line);

function DiffLine({ text, number, added }) {
  const spaces = text.length - text.trimStart().length;
  // Wrapped text lines up under its own first word instead of the margin.
  const hang = spaces + (/^\s*(?:[-*]|\d+\.)\s/.test(text) || spaces ? 2 : 0);
  const kind = isDiffSection(text) ? 'heading' : /^\d+\.\s/.test(text) ? 'task' : '';
  return (
    <div className={`diff-line ${added ? 'added' : ''} ${added ? kind : ''}`} data-section={added && kind === 'heading' ? text.replace(/^##\s+/, '') : undefined}>
      <span className="ln">{number}</span>
      <span className="gutter">{added ? '+' : ' '}</span>
      <span className="text" style={{ paddingLeft: `${Math.min(hang, 6)}ch`, textIndent: `-${Math.min(hang, 6)}ch` }}>{text || ' '}</span>
    </div>
  );
}

function FullDiff({ paper: paperProp }) {
  const paper = paperProp || (window.P2B_DATA && window.P2B_DATA.current);
  const { sharedLines, addedLines, sharedBytes, totalBytes, addedSections } = paper.diff;
  const brief = paper.instructionReal.split('\n');
  const added = ['', '---', '', ...paper.instructionGtAddendum.split('\n')];
  const files = `examples/${paper.id}/`;
  const [view, setView] = React.useState('added'); // which file a narrow screen shows
  const [showShared, setShowShared] = React.useState(false);
  const [showAll, setShowAll] = React.useState(false);
  const [target, setTarget] = React.useState(null);
  const addedRef = React.useRef(null);

  const goToSection = (name) => { setView('added'); setShowAll(true); setTarget({ name }); };
  // Runs once the lines are on the page. On a wide screen only the column
  // moves; on a narrow one the column has no scrolling of its own.
  React.useEffect(() => {
    if (!target) return;
    const body = addedRef.current;
    const line = [...body.querySelectorAll('[data-section]')].find(el => el.dataset.section === target.name);
    if (!line) return;
    if (body.scrollHeight > body.clientHeight + 1) body.scrollTo({ top: line.offsetTop - body.offsetTop });
    else line.scrollIntoView({ block: 'start' });
  }, [target]);

  const kb = (n) => (n / 1024).toFixed(1) + ' KB';
  const more = (total, what) => (
    <button type="button" className="diff-more" aria-expanded={showAll} onClick={() => setShowAll(!showAll)}>
      {showAll ? 'Show less' : `Show all ${total} ${what}`}
    </button>
  );

  return (
    <div className="compare">
      <div className="diff-summary">
        <p><strong>instruction_gt.txt</strong> repeats all {sharedLines} lines of the brief, then adds {addedLines} lines that only the evaluator sees. Every added line starts with <span className="diff-plus">+</span> and has a tinted background.</p>
        <div className="diff-sections" role="group" aria-label="Go to an added section">
          <span className="label">Added</span>
          {addedSections.map(name => <button type="button" key={name} onClick={() => goToSection(name)}>{name}</button>)}
        </div>
      </div>
      <div className="diff-switch" role="group" aria-label="Choose which text to read">
        <button type="button" aria-pressed={view === 'added'} onClick={() => setView('added')}>What the plan adds<span>+ {addedLines} lines</span></button>
        <button type="button" aria-pressed={view === 'brief'} onClick={() => setView('brief')}>The agent's brief<span>{sharedLines} lines</span></button>
      </div>
      <div className={`diff ${showAll ? 'all' : ''}`} data-view={view}>
        <section className="diff-col brief" aria-label="instruction.txt, the agent's brief">
          <div className="diff-col-head">
            <a className="filename" href={files + 'instruction.txt'}>instruction.txt</a>
            <span className="label">agent sees · {kb(sharedBytes)} · {sharedLines} lines</span>
          </div>
          <div className="diff-body" tabIndex={0} role="group" aria-label="Lines of instruction.txt">
            {brief.map((line, i) => <DiffLine key={i} text={line} number={i + 1} />)}
          </div>
          {more(sharedLines, 'lines')}
        </section>
        <section className="diff-col gt" aria-label="instruction_gt.txt, the evaluator's reference file">
          <div className="diff-col-head gt">
            <a className="filename" href={files + 'instruction_gt.txt'}>instruction_gt.txt</a>
            <span className="label accent">evaluator sees · {kb(totalBytes)} · {sharedLines + addedLines} lines</span>
          </div>
          <div className="diff-body" ref={addedRef} tabIndex={0} role="group" aria-label="Lines of instruction_gt.txt">
            <button type="button" className="diff-fold" aria-expanded={showShared} onClick={() => setShowShared(!showShared)}>
              <span>Lines 1–{sharedLines} are the same as instruction.txt</span><span className="diff-fold-act">{showShared ? 'Hide' : 'Show'}</span>
            </button>
            {showShared && brief.map((line, i) => <DiffLine key={i} text={line} number={i + 1} />)}
            {added.map((line, i) => <DiffLine key={`a${i}`} text={line} number={sharedLines + i + 1} added />)}
          </div>
          {more(addedLines, 'added lines')}
        </section>
      </div>
    </div>
  );
}

window.FullDiff = FullDiff;
