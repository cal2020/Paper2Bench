// The recorded case study of one real paper: finding, scope, chart, stages, replay steps and limits.

// The revision at which the task folder was reviewed. Links to the task use it, so that later commits cannot change what they show.
const PAPER_REVIEWED_REVISION = '6e832942c4113953c355356372c66e9d65895a9f';
const PAPER_RECEIPT = 'results/adam-counterexample.json';
const PAPER_STAGED_IMAGE = 'python:3.11-slim';
const PAPER_CHECKS = [
  'paper2bench validate --task examples/papers/adam-counterexample/task_manifest.json --executable',
  'paper2bench validate-protocol --task examples/papers/adam-counterexample/task_manifest.json --protocol examples/papers/adam-counterexample/protocol.json',
];
const PAPER_STATUS = 'paper2bench status --run RUN_ID --runs-dir runs/adam-reproduction';

function paperNumber(value, precision = 6) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return value == null ? 'Not recorded' : String(value);
  const digits = Number.isInteger(precision) ? Math.max(0, Math.min(12, precision)) : 6;
  return value.toLocaleString('en-US', { maximumFractionDigits: digits });
}

// Always the same number of decimals, so that values do not move when the checkpoint changes.
function paperFixed(value, digits = 6) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return 'Not recorded';
  return value.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }).replace('-', '−');
}

function RealPaperStudy() {
  const study = window.P2B_REAL_PAPER;
  if (!study || study.schema_version !== 1 || !study.paper?.title) return null;
  return <RealPaperStudyContent study={study} />;
}

function RealPaperStudyContent({ study }) {
  const checkpoints = React.useMemo(() => (Array.isArray(study.checkpoints) ? study.checkpoints : [])
    .filter(point => Number.isInteger(point.step) && point.step >= 0)
    .sort((a, b) => a.step - b.step), [study]);
  const paper = study.paper;
  const authoring = study.authoring || {};
  const execution = study.execution || {};
  const last = checkpoints[checkpoints.length - 1];
  const sourceHref = typeof paper.url === 'string' && /^https:\/\//.test(paper.url) ? paper.url : undefined;
  const sourcePath = study.reproduction?.source_path;
  const folder = typeof sourcePath === 'string' && /^[a-zA-Z0-9_/-]+$/.test(sourcePath) && !sourcePath.split('/').includes('..') ? sourcePath : null;
  const pinned = kind => folder ? window.P2B_RELEASE.repository + '/' + kind + '/' + PAPER_REVIEWED_REVISION + '/' + folder : undefined;
  const metrics = Array.isArray(study.metrics) ? study.metrics : [];
  return (
    <section className="section container real-paper" id="real-paper" aria-labelledby="real-paper-title">
      <div className="section-head reveal"><span className="label accent">Recorded research case study</span><span className="rule" /><span className="label">A published paper · an explicit scope</span></div>
      <h2 className="section-title reveal" id="real-paper-title">A real paper, <span className="italic-accent">through the pipeline.</span></h2>

      <div className="paper-intro reveal">
        <div>
          {last && <p className="paper-finding">After {paperNumber(last.step, 0)} steps on one small test problem, Adam was still at the worst answer and AMSGrad was almost at the best: {paperNumber(last.adam_average_regret, 3)} average extra loss per step against {paperNumber(last.amsgrad_average_regret, 3)}.</p>}
          <p className="paper-plain">Adam and AMSGrad are two rules that adjust a number, step by step, to make a loss smaller. The paper builds a problem on purpose where Adam goes wrong, and this run checks that one problem. Extra loss is the loss above that of the best fixed answer. The receipt calls it average regret.</p>
        </div>
        <aside className="paper-scope-box" aria-label="Limits of this finding">
          <span className="label accent">What this run establishes</span>
          <p>{study.scope || 'A finite, paper-grounded computational experiment.'}</p>
          <p className="paper-finite-warning">Finite-horizon evidence, not a proof of asymptotic convergence or a full-paper reproduction.</p>
          <p>It does not show which optimizer is better for training real models.</p>
        </aside>
      </div>
      <div className="paper-source reveal">
        <h3>{sourceHref ? <a href={sourceHref} target="_blank" rel="noreferrer">{paper.title} ↗</a> : paper.title}</h3>
        <p className="paper-citation">{(Array.isArray(paper.authors) ? paper.authors : []).join(', ')}{paper.venue ? ' · ' + paper.venue : ''}{paper.year ? ' ' + paper.year : ''}</p>
        <p className="paper-question">{study.question}</p>
      </div>

      <PaperScopes authoring={authoring} execution={execution} />

      <div className="paper-metrics reveal" aria-label="Recorded trusted metrics" role="group">
        {metrics.map((item, i) => <div key={item.label + '-' + i} data-testid={'paper-metric-' + i}><span>{item.label}</span><strong>{paperNumber(item.value, item.precision)}</strong>{item.unit && <small>{item.unit}</small>}</div>)}
      </div>
      <RecordedPaperChart checkpoints={checkpoints} />

      <PaperStages study={study} reviewHref={folder && pinned('blob') + '/SOURCE_REVIEW.md'} />
      <div className="paper-evidence-bar reveal">
        <a className="primary-button" href={PAPER_RECEIPT} download>Download recorded run JSON ↓</a>
        {study.reproduction?.raw_predictions_path && <a className="text-link" href={study.reproduction.raw_predictions_path} download>Download full trajectories ↓</a>}
        {folder && <a className="text-link" href={pinned('tree')} target="_blank" rel="noreferrer">Inspect the executable task ↗</a>}
      </div>
      {folder && <p className="paper-pin-note reveal">The task link opens the reviewed revision <code>{PAPER_REVIEWED_REVISION.slice(0, 12)}</code>, not the moving <code>main</code> branch.</p>}

      <div className="paper-assurance reveal">
        <h3>The limits of this run.</h3>
        <ul>{(Array.isArray(study.limitations) ? study.limitations : []).map((limit, i) => <li key={i}>{limit}</li>)}{study.assurance?.scientific_scope && <li>{study.assurance.scientific_scope}</li>}</ul>
        <details><summary>Read how the receipt describes the review</summary>
          <p>{authoring.review || 'Model-generated authoring artifacts are drafts. The executed method and protocol require a separate source and implementation review.'}</p>
          <p>{study.assurance?.method_fidelity || 'No independent human expert certification is asserted.'}</p>
        </details>
      </div>

      {study.reproduction?.command && folder && <PaperReplay command={study.reproduction.command} execution={execution} />}
      <PaperIdentities study={study} />
    </section>
  );
}

// A reader could take this section for a result of the original project's benchmark. What ran and what did not stand side by side.
function PaperScopes({ authoring, execution }) {
  const runs = Array.isArray(execution.children) ? execution.children.length : 0;
  return (
    <div className="paper-scopes reveal" role="group" aria-labelledby="paper-scopes-title">
      <h3 id="paper-scopes-title">What was run here, and what was not.</h3>
      <div className="paper-scope-pair">
        <div data-testid="paper-scope-upstream">
          <span className="paper-evidence-label is-absent">Not run</span>
          <h4>The benchmark suite of the original project</h4>
          <p>Paper2Bench extends an earlier project with its own benchmark suite. That suite was not run here, and nothing on this page is a result from it.</p>
          <a className="text-link" href={window.P2B_RELEASE.upstream} target="_blank" rel="noreferrer">See the original project ↗</a>
        </div>
        <div data-testid="paper-scope-case-study">
          <span className="paper-evidence-label is-recorded">Recorded evidence</span>
          <h4>One experiment from this paper’s Appendix A</h4>
          <p>{paperNumber(authoring.model_calls, 0)} local model calls wrote the draft. After an automated review, a run of {paperNumber(execution.steps, 0)} steps was repeated {runs} times, each in a fresh container.</p>
          <a className="text-link" href={PAPER_RECEIPT} target="_blank" rel="noreferrer">Open the receipt ↗</a>
        </div>
      </div>
    </div>
  );
}

function PaperStages({ study, reviewHref }) {
  const authoring = study.authoring || {};
  const execution = study.execution || {};
  const stages = Array.isArray(authoring.stages) ? authoring.stages : [];
  const finished = stages.length === 5 && stages.every(stage => stage.status === 'succeeded');
  const corrections = Array.isArray(authoring.curation?.corrections) ? authoring.curation.corrections : [];
  const children = Array.isArray(execution.children) ? execution.children : [];
  const identical = children.length > 1 && children.every(child => child.predictions_sha256 && child.predictions_sha256 === children[0].predictions_sha256);
  return (
    <div className="paper-stages reveal">
      <h3>Three separate stages. The model wrote only the draft.</h3>
      <ol className="paper-pipeline" aria-label="Recorded paper pipeline">
        <li>
          <span className="label accent">Stage 1</span><h4>Authoring</h4>
          <span className="paper-step-state">{authoring.status || 'See receipt'}</span>
          <p>A local model, <code>{authoring.model || 'named in the receipt'}</code>, read the paper and wrote a draft task in {paperNumber(authoring.model_calls, 0)} calls.</p>
          {stages.length > 0 && <p>{finished ? 'Its five steps are recorded as succeeded: ' : 'Its steps: '}{stages.map(stage => stage.label.toLowerCase() + (finished ? '' : ' (' + stage.status + ')')).join(', ')}. Render fills in a template and needs no model call.</p>}
        </li>
        <li>
          <span className="label accent">Stage 2</span><h4>Correction</h4>
          <span className="paper-step-state">{authoring.curation?.executed_model_draft === false ? 'Draft replaced before the run' : 'See receipt'}</span>
          <p>An automated source review compared the draft with the paper. It required these corrections:</p>
          <ul className="paper-corrections" aria-label="Recorded corrections">{corrections.map(item => <li key={item}>{item}</li>)}</ul>
          <p>A separate implementation, reviewed against the paper, took the place of the draft. The model did not write it.</p>
          {reviewHref && <a className="text-link" href={reviewHref} target="_blank" rel="noreferrer">Read the source review ↗</a>}
        </li>
        <li>
          <span className="label accent">Stage 3</span><h4>Isolated execution</h4>
          <span className="paper-step-state">{execution.status || 'See receipt'}</span>
          <p>The reviewed program ran {paperNumber(execution.steps, 0)} steps in each of {children.length} fresh containers{execution.network === 'none' ? ' without network access' : ''}.{identical ? ' All of them recorded the same positions.' : ''}</p>
          <p>The scores were then recomputed outside the container, from those positions.</p>
          <a className="text-link" href={PAPER_RECEIPT} target="_blank" rel="noreferrer">See each run in the receipt ↗</a>
        </li>
      </ol>
    </div>
  );
}

// Round axis values that cover the recorded range.
function paperTicks(low, high, count = 4) {
  const rough = Math.max(1e-9, high - low) / count;
  const power = Math.pow(10, Math.floor(Math.log10(rough)));
  const step = [1, 2, 5, 10].map(n => n * power).find(n => n >= rough * 0.999);
  const first = Math.floor(low / step + 1e-9), end = Math.ceil(high / step - 1e-9);
  return Array.from({ length: end - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(12)));
}

const PAPER_VIEWS = {
  position: {
    tab: 'Position', title: 'positions', keys: ['adam_position', 'amsgrad_position'], floor: -1, ceiling: 1,
    top: 'Worst answer', bottom: 'Best answer',
    text: 'Each optimizer moves one number, x, between −1 and 1. On this problem, holding x at −1 gives the lowest loss over time and holding it at 1 the highest. Adam stays next to 1. AMSGrad moves to −1.',
  },
  regret: {
    tab: 'Average regret', title: 'average regret', keys: ['adam_average_regret', 'amsgrad_average_regret'], floor: 0, ceiling: 0,
    top: 'More extra loss', bottom: 'No extra loss',
    text: 'Regret is the extra loss compared with holding the best fixed answer, −1, from the start. Average regret is that extra loss per step. Adam levels off near 0.667. AMSGrad is lower at every checkpoint than at the one before, and ends at 0.052.',
  },
};

function PaperMark({ series, x, y, size }) {
  return series ? <rect x={x - size} y={y - size} width={size * 2} height={size * 2} className="paper-point amsgrad" /> : <circle cx={x} cy={y} r={size} className="paper-point adam" />;
}

function PaperKey({ series }) {
  return <svg className="paper-key" width="34" height="14" viewBox="0 0 34 14" aria-hidden="true"><path d="M1,7 L33,7" className={'paper-line ' + (series ? 'amsgrad' : 'adam')} /><PaperMark series={series} x={17} y={7} size={4} /></svg>;
}

// Drawn at one unit per CSS pixel: a narrow screen gets a narrower plot, never smaller text.
function RecordedPaperChart({ checkpoints }) {
  const [metric, setMetric] = React.useState('position');
  const [chosen, setChosen] = React.useState(Math.max(0, checkpoints.length - 1));
  // A guess that fits the screen. A wider first drawing would widen the page just when the browser looks for the
  // section in the address, and a phone would then stop well short of it.
  const [width, setWidth] = React.useState(() => Math.max(200, Math.min(640, document.documentElement.clientWidth - 70)));
  const frame = React.useRef(null);
  const plottable = name => checkpoints.length > 1 && checkpoints.every(point => PAPER_VIEWS[name].keys.every(key => Number.isFinite(point[key])));
  const drawn = plottable(metric);
  React.useLayoutEffect(() => {
    const element = frame.current;
    if (!element) return undefined;
    const measure = () => setWidth(Math.max(200, Math.floor(element.clientWidth)));
    measure();
    window.addEventListener('resize', measure);
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(measure) : null;
    if (observer) observer.observe(element);
    return () => { window.removeEventListener('resize', measure); if (observer) observer.disconnect(); };
  }, [drawn]);
  const view = PAPER_VIEWS[metric];
  const index = Math.min(chosen, checkpoints.length - 1);
  const selected = checkpoints[index];
  const heading = (
    <div className="paper-chart-heading">
      <div><span className="label accent">Inspect the recorded checkpoints</span><h3>Two optimizers, one prescribed sequence.</h3></div>
      <div className="paper-chart-tabs" role="group" aria-label="Recorded trace metric">
        {Object.keys(PAPER_VIEWS).map(name => <button key={name} type="button" onClick={() => setMetric(name)} aria-pressed={metric === name} disabled={!plottable(name)}>{PAPER_VIEWS[name].tab}</button>)}
      </div>
    </div>
  );
  if (!drawn) return <div className="paper-chart-card reveal">{heading}<p className="paper-chart-empty">No numeric trace was published for this run.</p></div>;

  const names = ['Adam', 'AMSGrad'];
  const narrow = width < 520;
  const box = { left: 42, right: narrow ? 24 : 92, top: 34, height: narrow ? 210 : 270 };
  const plotWidth = width - box.left - box.right;
  const bottom = box.top + box.height;
  const axis = bottom + 30;
  const height = axis + 62;
  const values = checkpoints.flatMap(point => view.keys.map(key => point[key]));
  const ticks = paperTicks(Math.min(view.floor, ...values), Math.max(view.ceiling, ...values));
  const low = ticks[0], high = ticks[ticks.length - 1];
  const scale = step => Math.log10(checkpoints[0].step > 0 ? step : step + 1);
  const start = scale(checkpoints[0].step), span = Math.max(1e-12, scale(checkpoints[checkpoints.length - 1].step) - start);
  const x = step => box.left + (scale(step) - start) / span * plotWidth;
  const y = value => box.top + (high - value) / (high - low) * box.height;
  const end = checkpoints[checkpoints.length - 1];
  const nearest = event => {
    const at = event.clientX - event.currentTarget.ownerSVGElement.getBoundingClientRect().left;
    setChosen(checkpoints.reduce((best, point, i) => Math.abs(x(point.step) - at) < Math.abs(x(checkpoints[best].step) - at) ? i : best, 0));
  };
  return (
    <div className="paper-chart-card reveal">
      {heading}
      <p className="paper-chart-text">{view.text}</p>
      <div className="paper-checkpoint-values" aria-live="polite" aria-atomic="true">
        <span className="paper-readout-step">{metric === 'position' ? 'At step ' : 'Average over steps 1 to '}<strong>{paperNumber(selected.step, 0)}</strong></span>
        {names.map((name, i) => <span key={name}><PaperKey series={i} />{name} <strong>{paperFixed(selected[view.keys[i]])}</strong></span>)}
      </div>
      <figure className="paper-figure" ref={frame}>
        <svg className="paper-trace-chart" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby="paper-chart-title paper-chart-description">
          <title id="paper-chart-title">{'Recorded Adam and AMSGrad ' + view.title}</title>
          <desc id="paper-chart-description">{view.text} The horizontal axis is logarithmic. The table under the chart and the receipt hold the values.</desc>
          {ticks.map(value => <g key={value}><line x1={box.left} x2={box.left + plotWidth} y1={y(value)} y2={y(value)} className="paper-grid-line" /><text x={box.left - 9} y={y(value) + 4} textAnchor="end">{paperNumber(value, 3).replace('-', '−')}</text></g>)}
          <text x={box.left} y={box.top - 14} className="paper-note">{view.top}</text>
          <text x={box.left} y={bottom - 9} className="paper-note">{view.bottom}</text>
          <line x1={x(selected.step)} x2={x(selected.step)} y1={box.top} y2={axis} className="paper-selected-line" />
          {[1, 0].map(i => <path key={names[i]} d={checkpoints.map((point, n) => `${n ? 'L' : 'M'}${x(point.step).toFixed(1)},${y(point[view.keys[i]]).toFixed(1)}`).join(' ')} className={'paper-trace paper-line ' + (i ? 'amsgrad' : 'adam')} />)}
          {[1, 0].map(i => checkpoints.map((point, n) => <PaperMark key={names[i] + n} series={i} x={x(point.step)} y={y(point[view.keys[i]])} size={n === index ? 7 : 5} />))}
          {names.map((name, i) => <text key={name} className="paper-line-name" textAnchor={narrow ? 'end' : 'start'}
            x={x(end.step) + (narrow ? -14 : 16)} y={y(end[view.keys[i]]) + (narrow ? (i ? 0 : 24) : 5)}>{name}</text>)}
          <line x1={box.left} x2={box.left + plotWidth} y1={axis} y2={axis} className="paper-axis-line" />
          {checkpoints.map(point => <g key={point.step}><circle cx={x(point.step)} cy={axis} r="4" className="paper-stop" /><text x={x(point.step)} y={axis + 34} textAnchor="middle">{paperNumber(point.step, 0)}</text></g>)}
          <text x={box.left + plotWidth / 2} y={axis + 55} textAnchor="middle">Steps · each mark is ten times the last</text>
          <rect x={box.left - 12} y={box.top} width={plotWidth + 24} height={box.height} className="paper-hit" onPointerDown={nearest} onPointerMove={event => { if (event.buttons) nearest(event); }} />
        </svg>
        <input id="paper-checkpoint" className="paper-slider" type="range" min="0" max={checkpoints.length - 1} step="1" value={index} onChange={event => setChosen(Number(event.target.value))}
          aria-label="Recorded checkpoint" aria-valuetext={'Iteration ' + selected.step} style={{ left: box.left - 14, top: axis - 22, width: plotWidth + 28 }} />
      </figure>
      <p className="paper-chart-caption">Drag the slider or tap the chart to read one of the {checkpoints.length} recorded checkpoints. The lines only join them; the plot does not rerun the experiment. Values shown here are rounded. The receipt has them in full.</p>
      <details className="paper-table"><summary>Show the {checkpoints.length} checkpoints as a table</summary>
        <table><caption>{view.tab} at each recorded checkpoint</caption>
          <thead><tr><th scope="col">Steps</th>{names.map(name => <th scope="col" key={name}>{name}</th>)}</tr></thead>
          <tbody>{checkpoints.map(point => <tr key={point.step}><th scope="row">{paperNumber(point.step, 0)}</th>{view.keys.map(key => <td key={key}>{paperFixed(point[key])}</td>)}</tr>)}</tbody>
        </table>
      </details>
    </div>
  );
}

// Splits a digest into groups of eight, so that it wraps at even places. The text itself has no breaks.
function PaperDigest({ value }) {
  const [, prefix = '', hex] = /^(sha256:)?([0-9a-f]{16,})$/.exec(value) || [];
  if (!hex) return <code className="paper-digest">{value}</code>;
  return <code className="paper-digest">{prefix && <span className="paper-digest-kind">{prefix}</span>}{hex.match(/.{1,8}/g).map((part, i) => <span key={i}>{part}</span>)}</code>;
}

function PaperCopy({ text, label }) {
  const [state, setState] = React.useState('');
  const timer = React.useRef(0);
  React.useEffect(() => () => clearTimeout(timer.current), []);
  const copy = async event => {
    const source = event.currentTarget.parentElement.querySelector('code');
    let next = 'copied';
    try { await navigator.clipboard.writeText(text); }
    catch {
      next = 'selected';
      if (source) window.getSelection().selectAllChildren(source);
      try { if (document.execCommand('copy')) next = 'copied'; } catch {}
    }
    setState(next);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setState(''), 2500);
  };
  return <React.Fragment>
    <button type="button" className={'copy-btn' + (state === 'copied' ? ' copied' : '')} onClick={copy} aria-label={state ? undefined : 'Copy ' + label}>{state === 'copied' ? '✓ copied' : state === 'selected' ? 'selected, now copy it' : 'copy'}</button>
    <span className="paper-copy-said" aria-live="polite">{state === 'copied' ? 'Copied to the clipboard.' : state === 'selected' ? 'Your browser could not copy this. The text is selected.' : ''}</span>
  </React.Fragment>;
}

function PaperCommand({ text, label }) {
  return <div className="paper-command"><pre><code>{text}</code></pre><PaperCopy text={text} label={label} /></div>;
}

// Puts each option on its own line. The shell reads the same command.
function paperLines(command) {
  return command.replace(/ --/g, ' \\\n  --');
}

function PaperReplay({ command, execution }) {
  const [recorded, setRecorded] = React.useState(false);
  const image = recorded ? execution.image_id : PAPER_STAGED_IMAGE;
  const setup = ['git clone ' + window.P2B_RELEASE.repository + '.git', 'cd Paper2Bench', 'git checkout ' + PAPER_REVIEWED_REVISION,
    'python3 -m venv .venv', '. .venv/bin/activate', 'python -m pip install -e .'].join('\n');
  return (
    <details className="paper-replay reveal"><summary><h3>Run it again on your computer</h3></summary>
      <p>You need Git, Python 3.10 or newer and a local Docker engine that is running. The run uses no model and needs no API key.</p>
      <ol>
        <li><h4>Install the reviewed revision</h4>
          <p>Every later command starts from the repository root, the folder this leaves you in.</p>
          <PaperCommand text={setup} label="the setup commands" />
        </li>
        <li><h4>Stage an image and compare its ID</h4>
          <p>The program never downloads an image. Docker must have it first. The second command prints the ID of your local copy.</p>
          <PaperCommand text={'docker pull ' + PAPER_STAGED_IMAGE + '\n' + "docker image inspect --format '{{.Id}}' " + PAPER_STAGED_IMAGE} label="the image commands" />
          {execution.image_id && <div className="paper-recorded-image" data-testid="paper-recorded-image"><span>Recorded image ID</span><PaperDigest value={execution.image_id} /><PaperCopy text={execution.image_id} label="the recorded image ID" /></div>}
          <p><strong>Same ID:</strong> you have the recorded image. <strong>Different ID:</strong> your run is a new finite replay with its own image ID. Report it as that, even if every number agrees.</p>
          <p className="paper-small">This is a local image ID, not a registry digest, so <code>docker pull</code> cannot fetch an image by it. If the recorded image is not available to you, use another staged image and call the run a new finite replay.</p>
        </li>
        <li><h4>Check the task and the protocol</h4>
          <p>Neither check needs Docker or a model.</p>
          <PaperCommand text={paperLines(PAPER_CHECKS[0])} label="the task check" />
          <PaperCommand text={paperLines(PAPER_CHECKS[1])} label="the protocol check" />
          {execution.protocol_sha256 && <p className="paper-expected">The second check prints <code>protocol_sha256</code>. The recorded run used <PaperDigest value={execution.protocol_sha256} /></p>}
        </li>
        <li><h4>Choose the image and run</h4>
          <fieldset><legend>Which image will this run use?</legend>
            <label><input type="radio" name="paper-image" checked={!recorded} onChange={() => setRecorded(false)} /><span>The image I staged<small>{PAPER_STAGED_IMAGE}. A new finite replay, unless its ID matched.</small></span></label>
            <label><input type="radio" name="paper-image" checked={recorded} disabled={!execution.image_id} onChange={() => setRecorded(true)} /><span>The recorded image, by its ID<small>Works only if Docker already has that image.</small></span></label>
          </fieldset>
          <PaperCommand key={image} text={paperLines(command + ' --execution-image ' + image)} label="the run command" />
          <p className="paper-small">The command in the receipt names no image. The program then takes one from a runtime profile or falls back to <code>{PAPER_STAGED_IMAGE}</code>, a tag that can move. Naming the image makes the choice yours.</p>
        </li>
        <li><h4>Keep the identity of your run</h4>
          <p>The report prints a <code>run_id</code>. This command shows the image ID that the run used, as <code>image</code>.</p>
          <PaperCommand text={paperLines(PAPER_STATUS)} label="the status command" />
        </li>
      </ol>
    </details>
  );
}

function PaperIdentities({ study }) {
  const authoring = study.authoring || {};
  const execution = study.execution || {};
  const identities = [
    ['Paper PDF', study.paper.pdf_sha256], ['Task', execution.task_sha256],
    ['Submission', execution.submission_sha256], ['Protocol', execution.protocol_sha256],
    ['Container image', execution.image_id], ['Model', authoring.model_digest],
  ].filter(([, value]) => value);
  const recordedAt = study.recorded_at && new Date(study.recorded_at);
  return (
    <details className="paper-run-details reveal"><summary><h3>Inspect source, runtime, and run identities</h3></summary>
      <dl>{identities.map(([label, value]) => <div key={label}><dt>{label}</dt><dd><PaperDigest value={value} /></dd></div>)}</dl>
      {recordedAt && !Number.isNaN(recordedAt.getTime()) && <p>The model draft was finished on <time dateTime={study.recorded_at}>{recordedAt.toLocaleString('en-GB', { dateStyle: 'long', timeStyle: 'short', timeZone: 'UTC' })} UTC</time>. The receipt records no clock time for the runs that followed.</p>}
      <p>{authoring.model_calls != null ? paperNumber(authoring.model_calls, 0) + ' recorded model calls. ' : ''}{authoring.input_tokens != null ? paperNumber(authoring.input_tokens, 0) + ' input tokens. ' : ''}{authoring.output_tokens != null ? paperNumber(authoring.output_tokens, 0) + ' output tokens. ' : ''}{execution.cleanup_confirmed === true ? 'Worker cleanup confirmed.' : 'Worker cleanup: see receipt.'}</p>
      {Array.isArray(execution.seed_schedule) && <p>Prescribed seeds: {execution.seed_schedule.join(', ')}. A deterministic sequence is not a set of independent population samples.</p>}
      {execution.parameters && <React.Fragment><h4>Fixed settings of the run</h4><pre>{JSON.stringify(execution.parameters, null, 2)}</pre></React.Fragment>}
      {study.reproduction?.command && <React.Fragment><h4>Command recorded in the receipt</h4><pre>{paperLines(study.reproduction.command)}</pre></React.Fragment>}
    </details>
  );
}

window.RealPaperStudy = RealPaperStudy;
