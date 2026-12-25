// The draft check on one invented paper. Everything here is read from the record in checker-demo.js:
// the page runs no check. Outcomes, messages, quotes and counts are never written in this file.

const CHECKER_OUTCOMES = { clean: 'Nothing flagged', error: 'Error', warning: 'Warning', missed: 'Missed' };
const CHECKER_GROUPS = [[null, 'No mistake'], ['facts', 'One wrong or missing fact'], ['wording', 'One change of words']];
const CHECKER_ARTIFACTS = { plan: 'plan', instruction: 'task text', config: 'task settings' };
const CHECKER_TEXTS = { plan: 'The plan, for whoever reviews the task', instruction: 'The task text, for the agent that is tested' };

function CheckerDemo() {
  const demo = window.P2B_CHECKER_DEMO;
  return demo && demo.schema_version === 1 ? <CheckerDemoContent demo={demo} /> : null;
}

function checkerPlace(artifact, location) {
  return CHECKER_ARTIFACTS[artifact] + ', ' + location;
}

function CheckerMarked({ text, marks, start = 0, end = text.length }) {
  const parts = [];
  let at = start;
  for (const [from, to] of marks) {
    const left = Math.max(from, at), right = Math.min(to, end);
    if (left > right || (left === right && from !== to)) continue;
    parts.push(text.slice(at, left), <mark key={left} className={from === to ? 'gap' : undefined}>{text.slice(left, right)}</mark>);
    at = right;
  }
  parts.push(text.slice(at, end));
  return <React.Fragment>{parts}</React.Fragment>;
}

// The marked words again, for a reader who cannot see the marks. An empty range is a place where words are missing.
function CheckerMarkedWords({ label, text, marks }) {
  const words = marks.filter(([from, to]) => to > from).map(([from, to]) => '“' + text.slice(from, to).replace(/\s+/g, ' ') + '”');
  return <p className="check-hidden">{words.length ? label + ': ' + words.join(' and ') : 'Words are missing from this line.'}</p>;
}

// One line of the draft without its indentation. Marks count from the start of the whole line.
function CheckerLine({ line }) {
  return <CheckerMarked text={line.text} marks={line.marks} start={line.text.length - line.text.trimStart().length} />;
}

function CheckerDemoContent({ demo }) {
  const [chosen, setChosen] = React.useState(() => demo.choices.find(choice => choice.kind).id);
  const choice = demo.choices.find(item => item.id === chosen);
  const { line, paper } = choice;
  const quoted = choice.findings.some(finding => finding.evidence.some(entry => entry.page === paper.page && entry.start === paper.start && entry.end === paper.end));
  return (
    <section className="section container" id="draft-check" aria-labelledby="draft-check-title">
      <div className="section-head reveal"><span className="label accent">Checking a draft</span><span className="rule" /><span className="label">Recorded output, nothing runs here</span></div>
      <h2 className="section-title reveal" id="draft-check-title">A draft, checked <span className="italic-accent">against its paper.</span></h2>
      <p className="section-lede reveal">A language model writes the first draft of a task from a paper, and that draft can be subtly wrong. <code>paper2bench check-draft</code> compares the two without a model. It ties numbers, names and conditions to exact quotes and flags what does not fit.</p>
      <div className="check-demo reveal">
        <fieldset className="check-choices">
          <legend>Pick a draft to see what the check said</legend>
          {CHECKER_GROUPS.map(([kind, title]) => (
            <div key={title} role="group" aria-labelledby={'check-group-' + (kind || 'none')}>
              <span className="check-group" id={'check-group-' + (kind || 'none')}>{title}</span>
              {demo.choices.filter(item => item.kind === kind).map(item => (
                <label key={item.id} className={'check-choice ' + item.outcome}>
                  <input type="radio" name="draft-check" value={item.id} checked={item.id === chosen} onChange={() => setChosen(item.id)} />
                  <span>{item.label}</span>
                  <small>{CHECKER_OUTCOMES[item.outcome]}</small>
                </label>
              ))}
            </div>
          ))}
        </fieldset>
        <div className="check-panel">
          <div className={'check-pair ' + (choice.kind ? 'planted' : 'fits')} key={choice.id}>
            <figure className="check-draft">
              <figcaption>The draft: {checkerPlace(line.artifact, 'line ' + line.number)}</figcaption>
              <p className="check-line"><CheckerLine line={line} /></p>
              <CheckerMarkedWords label={choice.kind ? 'Changed' : 'Tied to the paper'} text={line.text} marks={line.marks} />
              {choice.kind && (line.correct
                ? <p className="check-correct"><span>In the correct plan</span><CheckerLine line={line.correct} /></p>
                : <p className="check-correct"><span>The correct plan has no such line.</span></p>)}
            </figure>
            <figure className="check-paper">
              <figcaption>The paper, invented for this test: page {paper.page}</figcaption>
              <blockquote><CheckerMarked text={paper.quote} marks={paper.marks} /></blockquote>
              <CheckerMarkedWords label="Compare with" text={paper.quote} marks={paper.marks} />
              <p className="check-source">{!choice.kind ? 'The check ties the line to this sentence.' : quoted ? 'The check quotes this sentence.' : 'Shown for comparison. The check quoted no sentence.'}</p>
            </figure>
          </div>
          <CheckerVerdict choice={choice} requirements={demo.requirements} />
          <details className="check-full">
            <summary>Read the whole paper and this draft</summary>
            <div className="check-texts">
              <div className="check-page">
                <h4>The whole paper</h4>
                {demo.paper.pages.map(page => <CheckerPage key={page.page} page={page} title={demo.paper.title} sentence={paper} />)}
              </div>
              <div>
                {(line.artifact === 'plan' ? ['plan', 'instruction'] : ['instruction', 'plan']).map(artifact => <React.Fragment key={artifact}>
                  <h4>{CHECKER_TEXTS[artifact]}</h4>
                  <CheckerText text={choice.draft[artifact]} changed={line.artifact === artifact ? line : null} planted={choice.kind} />
                </React.Fragment>)}
              </div>
            </div>
          </details>
        </div>
      </div>
      <CheckerMeasured measured={demo.measured} />
    </section>
  );
}

function CheckerVerdict({ choice, requirements }) {
  const { findings, summary, covered_by: covered, outcome } = choice;
  const named = findings.map(finding => /REQ-\d+/.exec(finding.message)).filter(Boolean).map(([name]) => name)[0];
  return (
    <div className="check-verdict" aria-live="polite" aria-atomic="true">
      <h3>What the check said, as recorded</h3>
      {findings.length > 0 && <ul className="check-findings">{findings.map(finding => (
        <li key={finding.id} className={finding.severity}>
          <span className="check-tag">{CHECKER_OUTCOMES[finding.severity]}</span><span className="check-where">{checkerPlace(finding.artifact, finding.location)}</span>
          <p>{finding.message}</p>
        </li>
      ))}</ul>}
      {outcome === 'error' && <p>An error blocks the draft until it is fixed.</p>}
      {outcome === 'warning' && <p>Do not skip a warning: the mistake here is real. A warning does not block the draft, because this kind of finding has been wrong too often or is too little tested. A person has to compare the draft with the paper.</p>}
      {named && <p className="check-named">{named} is one of the {requirements} requirements listed for this paper.</p>}
      {outcome === 'clean' && <React.Fragment>
        <p className="check-silent">Nothing. No error and no warning.</p>
        <p>The check tied {summary.statements_supported} numbers and names in this draft to sentences of the paper, and found {summary.critical_requirements_reflected} of the {summary.critical_requirements} critical requirements in it.</p>
        <p>That does not prove the wording right. The last draft in the list shows why.</p>
      </React.Fragment>}
      {outcome === 'missed' && <React.Fragment>
        <p className="check-silent"><span className="check-tag missed">{CHECKER_OUTCOMES.missed}</span>Nothing. The check missed this mistake.</p>
        {covered && <p>It took the paper’s rule as covered, because the draft also says “{covered.text}” in its {covered.artifact === 'config' ? CHECKER_ARTIFACTS.config : checkerPlace(covered.artifact, covered.location)}.</p>}
        <p>This report is as empty as the one for the correct plan. <strong>So an empty report does not mean that the wording is right: a person must still read the draft against the paper.</strong></p>
      </React.Fragment>}
    </div>
  );
}

// The text keeps the paper's line breaks. Headings stand alone and the other lines join into paragraphs.
function CheckerPage({ page, title, sentence }) {
  const blocks = [];
  let at = 0, open = false;
  for (const line of page.text.split('\n')) {
    const heading = /^(?:\d+ )?[A-Z][A-Z ]+$/.test(line);
    const end = at + line.length;
    if (!line.trim()) open = false;
    else if (open && !heading) blocks[blocks.length - 1].end = end;
    else blocks.push({ start: at, end, heading: heading || line === title, title: line === title });
    if (line.trim()) open = !heading;
    at = end + 1;
  }
  return (
    <React.Fragment>
      {blocks.map(({ start, end, heading, title: isTitle }) => {
        const text = <CheckerMarked text={page.text} marks={sentence.page === page.page ? [[sentence.start, sentence.end]] : []} start={start} end={end} />;
        return heading ? <h5 key={start} className={isTitle ? 'title' : undefined}>{text}</h5> : <p key={start}>{text}</p>;
      })}
      <p className="check-folio">Page {page.page}</p>
    </React.Fragment>
  );
}

function CheckerText({ text, changed, planted }) {
  return (
    <ol className="check-text">
      {text.replace(/\n+$/, '').split('\n').map((line, index) => {
        const marked = changed && changed.number === index + 1;
        return <li key={index} className={marked ? (planted ? 'planted' : 'fits') : undefined}>{marked ? <CheckerMarked text={line} marks={changed.marks} /> : line}</li>;
      })}
    </ol>
  );
}

function CheckerMeasured({ measured }) {
  const { others, earlier, current } = measured;
  const { plain, loose } = measured.correct_plans;
  const { facts, wording } = measured;
  const errors = facts.error + wording.error, warnings = facts.warning + wording.warning;
  const rows = [
    ['facts', 'wrong or missing facts: numbers, names, references, leaked results, missing steps'],
    ['wording', 'changes of words: a reversed meaning, another method, another metric'],
  ];
  return (
    <div className="check-measured reveal">
      <div>
        <h3>How far to trust it</h3>
        <p>The check was tuned on the paper above, so those examples show how it works, not how often it is right. {measured.independent
          ? `The best estimate comes from ${checkerRounds(measured.rounds)} of testing: ${measured.papers} invented papers with ${measured.planted} planted mistakes, written without access to the check. It flagged ${errors + warnings} of the ${measured.planted} mistakes and missed the other ${facts.missed + wording.missed}.${current ? ' That is the version you get.' : ''}`
          : `These counts come from ${checkerRounds(measured.rounds)}: ${measured.papers} invented papers it had never seen, with ${measured.planted} planted mistakes. The papers were written together with the check, so expect worse on other papers.`}</p>
        <table>
          <caption>What the check did with each planted mistake</caption>
          <thead><tr><th scope="col">Planted mistakes</th><th scope="col">Error</th><th scope="col">Warning</th><th scope="col">Missed</th></tr></thead>
          <tbody>{rows.map(([kind, words]) => <tr key={kind} data-kind={kind}><th scope="row"><strong>{measured[kind].planted}</strong> {words}</th><td>{measured[kind].error}</td><td>{measured[kind].warning}</td><td>{measured[kind].missed}</td></tr>)}</tbody>
        </table>
        <table className="check-blocked">
          <caption>Correct plans it wrongly blocked, each with at least one false error</caption>
          <thead><tr><th scope="col">Correct plans</th><th scope="col">Blocked</th><th scope="col">False errors</th></tr></thead>
          <tbody>{[['plain', plain, 'worded plainly'], ['loose', loose, 'worded loosely']].map(([wording, plans, words]) => <tr key={wording} data-kind={wording}><th scope="row"><strong>{plans.plans}</strong> {words}</th><td>{plans.blocked} of {plans.plans}</td><td>{plans.false_errors}</td></tr>)}</tbody>
        </table>
        {measured.independent && <p>{warnings > errors && `Of the mistakes it caught, ${warnings} drew only a warning and ${errors} an error. So read every warning. `}{plain.warned + loose.warned} of the {plain.plans + loose.plans} correct plans drew warnings too. A warning is a reason to compare the draft with the paper, not proof of a mistake.</p>}
        <p className="check-note">{(earlier || []).map(part => <CheckerEarlierRound key={part.rounds[0]} part={part} />)}{others && <CheckerOtherRounds others={others} independent={measured.independent} />} {current ? 'Every other round scored the check as it stood then.' : 'Each round scored the check as it stood then. It has changed since, and the present version has not been tried on new papers.'} Drafts from a real model have not been measured. <a className="text-link" href={window.P2B_RELEASE.repository + '/blob/main/examples/draft-checker/README.md'} target="_blank" rel="noreferrer">How this was measured ↗</a></p>
      </div>
      <div>
        <h3>Check a draft of your own</h3>
        <p>Run this after <code>paper2bench run</code> with <code>--ground</code> has written a draft, and again after you edit it.</p>
        <Copyable cmd="paper2bench check-draft --task ./output/tasks/my_task --html check.html -o check.json" />
        <p>Or repeat the checks shown above in a copy of the repository. No model is needed.</p>
        <Copyable cmd="python scripts/build_checker_demo.py --check" />
      </div>
    </div>
  );
}

// Whether these rounds looked better is counted by the script, never assumed here.
function CheckerOtherRounds({ others, independent }) {
  const { facts, wording, rounds, missed_fewer: better, correct_plans: { plain, loose } } = others;
  const counts = `${facts.missed} of ${facts.planted} wrong or missing facts and ${wording.missed} of ${wording.planted} changes of words`;
  const label = checkerRounds(rounds);
  return <React.Fragment>
    {independent && better ? `${label[0].toUpperCase() + label.slice(1)} looked better: the check missed ${counts}. ` : `In ${label} the check missed ${counts}. `}
    {independent && `Those papers were written together with the check${better ? ', so they were too kind' : ''}. `}
    In those rounds it wrongly blocked {plain.blocked} of {plain.plans} plainly worded plans and {loose.blocked} of {loose.plans} loosely worded ones.
  </React.Fragment>;
}

// An older version of the check on other papers that were written without access to it.
function CheckerEarlierRound({ part }) {
  const { facts, wording, correct_plans: { plain, loose } } = part;
  return <React.Fragment>In {checkerRounds(part.rounds)}, on {part.papers} other papers written without access to the check, an earlier version missed {facts.missed + wording.missed} of {part.planted} mistakes and wrongly blocked {plain.blocked + loose.blocked} of {plain.plans + loose.plans} correct plans. </React.Fragment>;
}

function checkerRounds(numbers) {
  const last = numbers[numbers.length - 1];
  if (numbers.length === 1) return 'round ' + last;
  if (numbers.length > 3 && last - numbers[0] === numbers.length - 1) return `rounds ${numbers[0]} to ${last}`;
  return 'rounds ' + numbers.slice(0, -1).join(', ') + ' and ' + last;
}

window.CheckerDemo = CheckerDemo;
